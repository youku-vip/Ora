"""Compare a real hybrid decoder and its distributed sequence shards on CPU."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from ora.training.sequence import install, rollout

pytestmark = pytest.mark.cpu


@pytest.mark.parametrize("checkpoint", [False, True])
def test_hybrid_sequence_gradients(checkpoint):
    pg = pytest.importorskip("torch.testing._internal.distributed.multi_threaded_pg")
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

    config = Qwen3_5TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"],
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "mrope_section": [2, 1, 1],
            "partial_rotary_factor": 0.5,
        },
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(12)
    model = Qwen3_5TextModel(config)
    replicas = [deepcopy(model) for _ in range(2)]
    if checkpoint:
        for replica in replicas:
            replica.gradient_checkpointing_enable({"use_reentrant": False})
    tokens = torch.arange(17).view(1, -1)
    pos = torch.arange(17).view(1, 1, -1).expand(3, 1, -1).clone()
    pos[1, :, 9:] -= 3

    def run(m):
        y = m(inputs_embeds=m.embed_tokens(tokens), position_ids=pos, use_cache=False).last_hidden_state
        y[:, -3:, 1].sum().backward()
        return y.detach()

    baseline = run(model)
    store = dist.HashStore()
    samples = [None, None]

    def worker(rank):
        try:
            dist.init_process_group("threaded", rank=rank, world_size=2, store=store)
            install(replicas[rank], dist.group.WORLD)
            m = replicas[rank]
            result = run(m)

            def policy(input_ids, **kw):
                assert kw["pixel_values"].size(0) == 4
                assert kw["mm_token_type_ids"].shape == input_ids.shape
                hidden = m(inputs_embeds=m.embed_tokens(input_ids), use_cache=False).last_hidden_state
                return SimpleNamespace(logits=hidden[:, -1:])

            trainer = SimpleNamespace(
                sp_group=dist.group.WORLD,
                episode_window=None,
                accelerator=SimpleNamespace(device="cpu"),
                model_wrapped=policy,
                num_generations=2,
                temperature=1.0,
                eos_token_id=63,
                max_completion_length=2,
            )
            fields = {
                "mm_token_type_ids": [[0] * 17] * 2,
                "image_grid_thw": [[1, 2, 2]] * 2,
                "pixel_values": torch.ones(8, 3),
            }
            samples[rank] = rollout(trainer, tokens.tolist() * 2, [[1], [1]], fields)[0]
            return result
        except Exception as exc:
            pg.ProcessLocalGroup.exception_handle(exc)
            raise
        finally:
            dist.destroy_process_group()

    torch._C._distributed_c10d._set_thread_isolation_mode(True)
    pg._install_threaded_pg()
    try:
        with ThreadPoolExecutor(2) as pool:
            for y in pool.map(worker, range(2)):
                torch.testing.assert_close(y, baseline, atol=1e-5, rtol=1e-4)
    finally:
        pg._uninstall_threaded_pg()
        torch._C._distributed_c10d._set_thread_isolation_mode(False)
    assert samples[0] == samples[1]
    assert list(map(len, samples[0])) == [2, 2]
    for ref, a, b in zip(model.parameters(), replicas[0].parameters(), replicas[1].parameters(), strict=True):
        torch.testing.assert_close((a.grad + b.grad) / 2, ref.grad, atol=2e-5, rtol=2e-4)
