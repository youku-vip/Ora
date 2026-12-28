"""Ora-specific vocabulary and reward adapters for TRL GRPOTrainer."""

from difflib import SequenceMatcher
from math import isfinite

import torch
from trl import GRPOTrainer

from ora.models.qwen3_vl_action.action_content import ROBOT_TASK_DONE_TOKEN


class OraGRPOTrainer(GRPOTrainer):
    episode_window = None

    def _generate_single_turn(self, *args, **kwargs):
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
    if "steps" in row:
        step = row["steps"][-1]
        if step.get("done"):
            return float(prediction.get("done", False))
        if bool(step.get("reasoning")) != bool(prediction.get("reasoning")):
            return 0.0
        output = "actions" if "actions" in step else "answer"
        if not prediction.get(output):
            return 0.0
        result = default_reward(step, prediction[output])
        if not step.get("reasoning"):
            return result
        reasoning = default_reward({"answer": step["reasoning"]}, prediction["reasoning"])
        return (reasoning + result) / 2
    if isinstance(prediction, list):
        return sum(a == b for a, b in zip(row["actions"], prediction, strict=True)) / len(prediction)
    return SequenceMatcher(None, row["answer"].strip().casefold(), prediction.strip().casefold()).ratio()


def reward_adapter(encoder, rows, reward_fn):
    def ora_reward(completion_ids, row_index, **kwargs):
        scores = []
        for i, ids in zip(row_index, completion_ids, strict=True):
            row = rows.reward_row(i) if hasattr(rows, "reward_row") else rows[i]
            if "steps" in row:
                prediction = decode_turn(encoder, ids)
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
        self.end = encoder.eos
        self.step = None
        self.masks = None
        if None in (self.done, self.think, self.close):
            raise ValueError("Missing Ora turn markers")

    def support(self, tokens):
        """For each sampled token, select the mask for the following token."""
        offset = self.encoder.offset
        actions = ((tokens >= offset) & (tokens < offset + self.encoder.size)).long().cumsum(1)
        # 0 starts a turn, 1 continues actions, 2 reasons, 3 terminates,
        # 4 chooses reply or actions, 5 continues a reply, 6+ emits template spacing.
        closed = (tokens == self.close).long().cumsum(1)
        age = closed.cumsum(1) - 1
        kind = torch.where(age < 0, 2, torch.where(age == len(self.separator), 4, 5))
        if self.separator:
            kind = torch.where((age >= 0) & (age < len(self.separator)), 6 + age, kind)
        kind = torch.where(actions > 0, torch.where(actions < self.encoder.slots, 1, 3), kind)
        return torch.where(tokens[:, :1] == self.done, 3, kind)

    def masks_for(self, scores):
        if self.masks is None or self.masks.device != scores.device:
            masked = torch.ones(6 + len(self.separator), scores.size(-1), device=scores.device, dtype=torch.bool)
            offset = self.encoder.offset
            masked[:2, offset : offset + self.encoder.size] = False
            masked[0, [self.think, self.done]] = False
            masked[2, :offset] = False
            for token in ("<|image_pad|>", "<|video_pad|>", "<|im_start|>", "<think>"):
                masked[2, self.encoder.tokenizer.convert_tokens_to_ids(token)] = True
            masked[5] = masked[2]
            masked[5, self.close] = True
            masked[4] = masked[5]
            masked[4, offset : offset + self.encoder.size] = False
            masked[4, self.end] = True
            masked[2, self.end] = True
            masked[3, self.end] = False
            for index, token in enumerate(self.separator):
                masked[6 + index, token] = False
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
                self.prefix = ids[:, :0]
                kind = torch.zeros_like(ids[:, -1:])
            else:
                self.prefix = torch.cat((self.prefix, ids[:, -1:]), dim=1)
                kind = self.support(self.prefix)[:, -1:]
            self.step += 1
            selected = scores[:, -1:]
        else:
            n = kwargs.get("logits_to_keep", 0) - 1
            if n < 1 or scores.size(1) != n + 1:
                raise ValueError("Expected TRL completion-only logits for episode scoring")
            # Never use the token being scored to choose its own mask.
            kind = torch.nn.functional.pad(self.support(ids[:, -n:-1]), (1, 0))
            selected = scores[:, :-1]
        selected.masked_fill_(self.masks_for(scores)[kind], -1e4)


def decode_turn(encoder, ids):
    """Decode a complete decision, rejecting truncated reasoning and partial action blocks."""
    if len(ids) < 2 or ids[-1] != encoder.eos:
        return {}
    ids = list(ids[:-1])
    tok = encoder.tokenizer
    if ids == [tok.convert_tokens_to_ids(ROBOT_TASK_DONE_TOKEN)]:
        return {"done": True}
    result = {}
    if ids[0] == tok.convert_tokens_to_ids("<think>"):
        close = tok.convert_tokens_to_ids("</think>")
        if close not in ids:
            return {}
        split = ids.index(close)
        result["reasoning"] = tok.decode(ids[1:split], skip_special_tokens=False).strip()
        ids = ids[split + 1 :]
        separator = tok.encode("\n\n", add_special_tokens=False)
        if ids[: len(separator)] == separator:
            ids = ids[len(separator) :]
        if not result["reasoning"] or not ids:
            return {}
    codes = [i - encoder.offset for i in ids]
    if any(0 <= code < encoder.size for code in codes):
        if len(codes) != encoder.slots or not all(0 <= code < encoder.size for code in codes):
            return {}
        return {**result, "actions": codes}
    answer = tok.decode(ids, skip_special_tokens=False).strip()
    return {**result, "answer": answer} if result and answer else {}
