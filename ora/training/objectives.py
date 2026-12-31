"""Ora-specific vocabulary and reward adapters for TRL GRPOTrainer."""

from difflib import SequenceMatcher
from math import isfinite

import torch
from trl import GRPOTrainer

from ora.models.qwen3_vl_action.action_content import ROBOT_TASK_DONE_TOKEN

from .episodes import DIRECT_PREFIX
from .weighted import MetricLogging


class OraGRPOTrainer(MetricLogging, GRPOTrainer):
    episode_window = None

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.batch_stats is not None:
            self.batch_stats.record(inputs)
        return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)

    def _prepare_inputs(self, inputs):
        if not hasattr(self, "sp_group"):
            return super()._prepare_inputs(inputs)
        # TRL shuffles the generation buffer with CPU randperm. All peers
        # must score the same candidate, even after rank-specific seeding.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.args.seed + self._step)
            return super()._prepare_inputs(inputs)

    def _generate_single_turn(self, *args, **kwargs):
        if hasattr(self, "sp_group"):
            from .sequence import rollout

            return rollout(self, *args, **kwargs)
        if self.episode_window is None:
            return super()._generate_single_turn(*args, **kwargs)
        self.episode_window.step = 0
        try:
            return super()._generate_single_turn(*args, **kwargs)
        finally:
            self.episode_window.step = None

    def _tokenize_prompts(self, prompts):
        result = super()._tokenize_prompts(prompts)
        if any(len(ids) + self.max_completion_length > self.ora_max_length for ids in result[0]):
            raise ValueError("GRPO prompt plus completion exceeds --max-length")
        return result


class PolicyWindow:
    """Apply the same mask to generation, policy and reference LM head outputs."""

    def __init__(self, encoder, action):
        self.start = encoder.offset if action else 0
        self.stop = encoder.offset + encoder.size if action else encoder.offset or len(encoder.tokenizer)
        self.blocked = (
            []
            if action
            else [encoder.tokenizer.convert_tokens_to_ids(token) for token in ("<|image_pad|>", "<|video_pad|>")]
        )

    def __call__(self, module, inputs, scores):
        # A finite sentinel keeps TRL's entropy calculation free of 0 * -inf.
        scores[..., : self.start] = -1e4
        scores[..., self.stop :] = -1e4
        if self.blocked:
            scores[..., self.blocked] = -1e4
        return scores


def default_reward(row, prediction):
    """Legacy token-only helper for custom rewards. The trainer uses WeightedReward."""
    if "steps" in row:
        step = row["steps"][-1]
        fields = [key for key in ("reasoning", "answer", "actions", "done") if step.get(key)]
        if not fields or set(fields) != set(prediction):
            return 0.0
        if step.get("done"):
            return float(bool(prediction["done"]))
        scores = [
            default_reward(step if key == "actions" else {"answer": step[key]}, prediction[key]) for key in fields
        ]
        return sum(scores) / len(scores)
    if isinstance(prediction, list):
        return sum(a == b for a, b in zip(row["actions"], prediction, strict=True)) / len(prediction)
    return SequenceMatcher(None, row["answer"].strip().casefold(), prediction.strip().casefold()).ratio()


def reward_adapter(encoder, rows, reward_fn):
    def ora_reward(completion_ids, row_index, **kwargs):
        scores = []
        for i, ids in zip(row_index, completion_ids, strict=True):
            row = rows.reward_row(i) if hasattr(rows, "reward_row") else rows[i]
            if "steps" in row:
                prediction = decode_turn(encoder, ids, direct=not row["steps"][-1].get("enable_thinking", True))
            elif row.get("actions") is not None:
                prediction = [token - encoder.offset for token in ids]
                encoder.validate_actions(prediction)
            else:
                prediction = encoder.tokenizer.decode(ids, skip_special_tokens=True)
            score = float(reward_fn(row, prediction))
            if not isfinite(score):
                raise ValueError(f"Non-finite GRPO reward for row {i}")
            scores.append(score)
        return scores

    return ora_reward


class EpisodeWindow:
    """Constrain the next token from the sampled prefix, never from the demonstration's target."""

    def __init__(self, encoder):
        tok = encoder.tokenizer
        self.encoder = encoder
        self.think = tok.convert_tokens_to_ids("<think>")
        self.close = tok.convert_tokens_to_ids("</think>")
        self.separator = tok.encode("\n\n", add_special_tokens=False)
        self.done = tok.convert_tokens_to_ids(ROBOT_TASK_DONE_TOKEN)
        self.direct_prefix = tok.encode(DIRECT_PREFIX, add_special_tokens=False)
        self.end = encoder.eos
        self.step = None
        self.masks = None
        if None in (self.done, self.think, self.close):
            raise ValueError("Missing Ora turn markers")

    def direct_rows(self, prompt):
        size = len(self.direct_prefix)
        if not size or prompt.shape[1] < size:
            return torch.zeros_like(prompt[:, :1], dtype=torch.bool)
        return (prompt[:, -size:] == prompt.new_tensor(self.direct_prefix)).all(1, keepdim=True)

    def support(self, tokens):
        """Mask for the next token in autonomous turns. Text never enters an action slot."""
        offset = self.encoder.offset
        actions = ((tokens >= offset) & (tokens < offset + self.encoder.size)).long().cumsum(1)
        # 0 routes, 1 continues actions, 2 reasons, 3 terminates,
        # 4 answers or ends the text turn, 5+ emits template spacing.
        closed = (tokens == self.close).long().cumsum(1)
        age = closed.cumsum(1) - 1
        kind = torch.where(age < 0, 2, 4)
        if self.separator:
            kind = torch.where((age >= 0) & (age < len(self.separator)), 5 + age, kind)
        kind = torch.where(actions > 0, torch.where(actions < self.encoder.slots, 1, 3), kind)
        return torch.where(tokens[:, :1] == self.done, 3, kind)

    def masks_for(self, scores):
        if self.masks is None or self.masks.device != scores.device:
            masked = torch.ones(5 + len(self.separator), scores.size(-1), device=scores.device, dtype=torch.bool)
            offset = self.encoder.offset
            masked[:2, offset : offset + self.encoder.size] = False
            masked[0, [self.think, self.done]] = False
            masked[2, :offset] = False
            for token in ("<|image_pad|>", "<|video_pad|>", "<|im_start|>", "<think>"):
                masked[2, self.encoder.tokenizer.convert_tokens_to_ids(token)] = True
            masked[2, self.done] = True
            masked[2, self.end] = True
            masked[4] = masked[2]
            masked[4, self.close] = True
            masked[4, self.end] = False
            masked[3, self.end] = False
            for index, token in enumerate(self.separator):
                masked[5 + index, token] = False
            self.masks = masked
        return self.masks

    def __call__(self, module, args, kwargs, output):
        ids = kwargs.get("input_ids")
        if ids is None:
            ids = args[0]
        scores = output.logits
        if self.step is not None:
            # Cached generation may only supply the last token. Ignore all prompt history.
            if self.step == 0:
                self.direct = self.direct_rows(ids)
                self.prefix = ids[:, :0]
                kind = torch.zeros_like(ids[:, -1:])
            else:
                self.prefix = torch.cat((self.prefix, ids[:, -1:]), dim=1)
                kind = self.support(self.prefix)[:, -1:]
            kind = torch.where(self.direct, 4, kind)
            self.step += 1
            selected = scores[:, -1:]
        else:
            n = kwargs.get("logits_to_keep", 0) - 1
            if n < 1 or scores.size(1) != n + 1:
                raise ValueError("Expected TRL completion-only logits for episode scoring")
            # Never use the token being scored to choose its own mask.
            kind = torch.nn.functional.pad(self.support(ids[:, -n:-1]), (1, 0))
            kind = torch.where(self.direct_rows(ids[:, :-n]), 4, kind)
            selected = scores[:, :-1]
        selected.masked_fill_(self.masks_for(scores)[kind], -1e4)


def decode_turn(encoder, ids, *, direct=False):
    """Strip TRL's synthetic action/done delimiter and decode a single routed turn."""
    if len(ids) < 2 or ids[-1] != encoder.eos:
        return {}
    ids = list(ids[:-1])
    tok = encoder.tokenizer
    done = tok.convert_tokens_to_ids(ROBOT_TASK_DONE_TOKEN)
    if not direct and ids == [done]:
        return {"done": True}
    if done in ids or encoder.eos in ids:
        return {}
    codes = [i - encoder.offset for i in ids]
    if any(0 <= code < encoder.size for code in codes):
        if direct or len(codes) != encoder.slots or not all(0 <= code < encoder.size for code in codes):
            return {}
        return {"actions": codes}
    think = tok.convert_tokens_to_ids("<think>")
    close = tok.convert_tokens_to_ids("</think>")
    result = {}
    if direct:
        if think in ids or close in ids:
            return {}
    else:
        if ids[0] != think or ids.count(think) != 1 or ids.count(close) != 1:
            return {}
        split = ids.index(close)
        reasoning = tok.decode(ids[1:split], skip_special_tokens=False).strip()
        if reasoning:
            result["reasoning"] = reasoning
        ids = ids[split + 1 :]
        separator = tok.encode("\n\n", add_special_tokens=False)
        if ids[: len(separator)] != separator:
            return {}
        ids = ids[len(separator) :]
    answer = tok.decode(ids, skip_special_tokens=False).strip()
    if answer:
        result["answer"] = answer
    return result
