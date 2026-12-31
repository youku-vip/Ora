"""Ulysses sequence/head exchange for the Qwen3.5 hybrid decoder (Transformers 5.14)."""

from types import MethodType

import torch
import torch.distributed as dist
import torch.nn.functional as F


class Exchange(torch.autograd.Function):
    """Equal-size all-to-all is its own adjoint."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        y = torch.empty_like(x.contiguous())
        dist.all_to_all_single(y, x.contiguous(), group=group)
        return y

    @staticmethod
    def backward(ctx, grad):
        return Exchange.apply(grad, ctx.group), None


def exchange(x, group, inverse=False):
    # [batch, time, heads, channels] -> [batch, time*P, heads/P, channels]
    p = dist.get_world_size(group)
    src, dst = (1, 2) if inverse else (2, 1)
    parts = torch.stack(x.chunk(p, dim=src))
    return torch.cat(Exchange.apply(parts, group).unbind(), dim=dst)


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        parts = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
        dist.all_gather(parts, x.contiguous(), group=group)
        return torch.cat(parts, 1)

    @staticmethod
    def backward(ctx, grad):
        # Each peer evaluates the same loss. Sum replicas here to compensate
        # for the world-wide DDP/FSDP gradient mean on sharded decoder work.
        parts = grad.chunk(dist.get_world_size(ctx.group), 1)
        local = torch.empty_like(parts[0])
        dist.reduce_scatter(local, [part.contiguous() for part in parts], group=ctx.group)
        return local, None


def full(self, hidden_states, position_embeddings, **kwargs):
    from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

    x = hidden_states
    shape = (*x.shape[:2], -1, self.head_dim)
    q, gate = self.q_proj(x).view(*shape[:-1], 2 * self.head_dim).chunk(2, -1)
    k = self.k_norm(self.k_proj(x).view(shape))
    v = self.v_proj(x).view(shape)
    q, k = apply_rotary_pos_emb(self.q_norm(q).transpose(1, 2), k.transpose(1, 2), *position_embeddings)
    # Expand GQA locally so SP degree may exceed the number of KV heads.
    k = k.transpose(1, 2).repeat_interleave(self.num_key_value_groups, 2)
    v = v.repeat_interleave(self.num_key_value_groups, 2)
    qkv = exchange(torch.cat((q.transpose(1, 2), k, v), -1), self.sp_group)
    q, k, v = qkv.transpose(1, 2).chunk(3, -1)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling)
    y = exchange(y.transpose(1, 2), self.sp_group, inverse=True)
    return self.o_proj((y * gate.sigmoid()).flatten(2)), None


def linear(self, hidden_states, **kwargs):
    # Send complete key heads, their associated value heads and decay
    # parameters together. Convolution and recurrence see the entire history.
    x = hidden_states
    group = self.sp_group
    rank, p = dist.get_rank(group), dist.get_world_size(group)
    nk = self.num_k_heads
    ratio = self.num_v_heads // nk
    dk, dv = self.head_k_dim, self.head_v_dim
    sizes = (self.key_dim, self.key_dim, self.value_dim)
    pieces = self.in_proj_qkv(x).split(sizes, -1) + (self.in_proj_a(x), self.in_proj_b(x))
    packed = torch.cat([t.unflatten(-1, (nk, -1)) for t in pieces], -1)
    q, k, v, a, b = exchange(packed, group).split((dk, dk, ratio * dv, ratio, ratio), -1)
    mixed = torch.cat([t.flatten(2) for t in (q, k, v)], -1).transpose(1, 2)
    weight = torch.cat([t.chunk(p, 0)[rank] for t in self.conv1d.weight.split(sizes, 0)])
    mixed = F.silu(F.conv1d(mixed, weight, padding=weight.size(-1) - 1, groups=weight.size(0))[:, :, : mixed.size(2)])
    q, k, v = mixed.transpose(1, 2).split([n // p for n in sizes], -1)
    q, k = [t.unflatten(-1, (-1, dk)).repeat_interleave(ratio, 2) for t in (q, k)]
    g = -self.A_log.chunk(p)[rank].float().exp() * F.softplus(a.flatten(2).float() + self.dt_bias.chunk(p)[rank])
    y, _ = self.chunk_gated_delta_rule(
        q,
        k,
        v.unflatten(-1, (-1, dv)),
        g=g,
        beta=b.flatten(2).sigmoid(),
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=None,
    )
    y = exchange(y, group, inverse=True)
    z = self.in_proj_z(x)
    return self.out_proj(self.norm(y.reshape(-1, dv), z.reshape(-1, dv)).view_as(z))


def install(model, group):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    text = next(m for m in model.modules() if isinstance(m, Qwen3_5TextModel))
    p, rank = dist.get_world_size(group), dist.get_rank(group)
    for layer in text.layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            attn = layer.linear_attn
            if attn.num_k_heads % p or attn.conv1d.bias is not None:
                raise ValueError("SP requires divisible linear key heads and bias-free convolution")
            attn.forward = MethodType(linear, attn)
        else:
            if text.config.num_attention_heads % p or attn.attention_dropout:
                raise ValueError("SP requires divisible query heads and zero attention dropout")
            attn.forward = MethodType(full, attn)
        attn.sp_group = group

    def split(module, args, kw):
        x = kw["inputs_embeds"]
        n = x.shape[1]
        mask = kw.get("attention_mask")
        if x.size(0) != 1 or kw.get("past_key_values") is not None or kw.get("use_cache"):
            raise ValueError("SP requires one uncached sequence per forward")
        if mask is not None and (mask.ndim != 2 or (mask[:, 1:] > mask[:, :-1]).any()):
            raise ValueError("SP requires contiguous right padding")
        pos = kw.get("position_ids")
        if pos is None:
            pos = torch.arange(n, device=x.device).unsqueeze(0)
        pad = -n % p
        kw["position_ids"] = F.pad(pos, (0, pad)).chunk(p, -1)[rank].contiguous()
        width = (n + pad) // p
        local = x[:, rank * width : (rank + 1) * width]
        kw["inputs_embeds"] = F.pad(local, (0, 0, 0, width - local.size(1)))
        # Right padding cannot affect earlier causal positions.
        kw["attention_mask"] = {"full_attention": None, "linear_attention": None, "length": n}
        kw["use_cache"] = False
        return args, kw

    def restore(module, args, kw, out):
        out.last_hidden_state = Gather.apply(out.last_hidden_state, group)[:, : kw["attention_mask"]["length"]]
        return out

    text.register_forward_pre_hook(split, with_kwargs=True)
    text.register_forward_hook(restore, with_kwargs=True)


def setup(trainer, size):
    world = trainer.accelerator.num_processes
    for start in range(0, world, size):
        group = dist.new_group(list(range(start, start + size)))
        if start <= trainer.accelerator.process_index < start + size:
            trainer.sp_group = group
    install(trainer.model, trainer.sp_group)
    if getattr(trainer, "ref_model", None) is not None:
        install(trainer.ref_model, trainer.sp_group)


@torch.no_grad()
def rollout(trainer, prompt_ids, images, multimodal_fields):
    """One distinct prompt per SP group. Decode candidates serially without a full KV cache."""
    if len(prompt_ids) != trainer.num_generations or any(ids != prompt_ids[0] for ids in prompt_ids):
        raise ValueError("Expected one complete repeated GRPO prompt")
    device = trainer.accelerator.device
    fields = dict(multimodal_fields)
    if "image_grid_thw" in fields:
        grid = torch.as_tensor(fields["image_grid_thw"][: len(images[0])])
        fields["image_grid_thw"] = grid
        fields["pixel_values"] = fields["pixel_values"][: int(grid.prod(-1).sum())]
    fields = {k: torch.as_tensor(v, device=device) for k, v in fields.items()}
    types = fields.pop("mm_token_type_ids", None)
    results = []
    window = trainer.episode_window
    group = trainer.sp_group
    for prompt in prompt_ids:
        ids = torch.tensor([prompt], device=device)
        generated = []
        if window is not None:
            window.step = 0
        try:
            for i in range(trainer.max_completion_length):
                if types is not None:
                    fields["mm_token_type_ids"] = F.pad(types[:1], (0, i))
                scores = (
                    trainer.model_wrapped(
                        input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1, **fields
                    )
                    .logits[:, -1]
                    .float()
                )
                token = torch.multinomial((scores / trainer.temperature).softmax(-1), 1)
                dist.broadcast(token, group=group, group_src=0)
                ids = torch.cat([ids, token], 1)
                if not generated or generated[-1] != trainer.eos_token_id:
                    generated.append(token.item())
                # FSDP forward collectives must run equally often in all groups.
                active = token.new_tensor(int(generated[-1] != trainer.eos_token_id))
                dist.all_reduce(active)
                if not active.item():
                    break
        finally:
            if window is not None:
                window.step = None
        results.append(generated)
    return results, None, {}
