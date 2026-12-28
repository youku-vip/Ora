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
        if "actions" in step:
            if "actions" not in prediction:
                return 0.0
            return default_reward(step, prediction["actions"])
        if "reasoning" not in prediction:
            return 0.0
        scores = [default_reward({"answer": step["reasoning"]}, prediction["reasoning"])]
        if step.get("answer"):
            scores.append(default_reward(step, prediction["answer"]))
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
        self.done = tok.convert_tokens_to_ids(ROBOT_TASK_DONE_TOKEN)
        self.end = encoder.eos
        self.step = None
        self.masks = None
        if self.done is None or self.think is None:
            raise ValueError("Missing Ora turn markers")

    def support(self, first, positions):
        """0 routes the turn, 1 continues actions, 2 generates text, 3 closes a fixed turn."""
        action = (first >= self.encoder.offset) & (first < self.encoder.offset + self.encoder.size)
        kind = torch.where(action, torch.where(positions < self.encoder.slots, 1, 3), 2)
        return torch.where(positions == 0, 0, torch.where(first == self.done, 3, kind))

    def masks_for(self, scores):
        if self.masks is None or self.masks.device != scores.device:
            masked = torch.ones(4, scores.size(-1), device=scores.device, dtype=torch.bool)
            offset = self.encoder.offset
            masked[:2, offset : offset + self.encoder.size] = False
            masked[0, [self.think, self.done]] = False
            masked[2, :offset] = False
            for token in ("<|image_pad|>", "<|video_pad|>", "<|im_start|>", "<think>"):
                masked[2, self.encoder.tokenizer.convert_tokens_to_ids(token)] = True
            masked[3, self.end] = False
            self.masks = masked
        return self.masks

    def __call__(self, module, args, kwargs, output):
        ids = kwargs.get("input_ids")
        if ids is None:
            ids = args[0]
        scores = output.logits
        if self.step is not None:
            # Only the first sampled token is needed even when the KV cache
            # supplies a single input ID for each subsequent generation call.
            if self.step <= 1:
                self.first = ids[:, -1:]
            kind = self.support(self.first, torch.tensor(self.step, device=ids.device))
            self.step += 1
            selected = scores[:, -1:]
        else:
            # TRL asks for the completion length + 1 logits, then discards the last.
            n = kwargs.get("logits_to_keep", 0) - 1
            if n < 1 or scores.size(1) != n + 1:
                raise ValueError("Expected TRL completion-only logits for episode scoring")
            kind = self.support(ids[:, -n:][:, :1], torch.arange(n, device=ids.device))
            selected = scores[:, :-1]
        selected.masked_fill_(self.masks_for(scores)[kind], -1e4)


def decode_turn(encoder, ids):
    if ids and ids[-1] == encoder.eos:
        ids = ids[:-1]
    if not ids:
        return {}
    tok = encoder.tokenizer
    if ids[0] == tok.convert_tokens_to_ids(ROBOT_TASK_DONE_TOKEN):
        return {"done": True}
    if encoder.offset <= ids[0] < encoder.offset + encoder.size:
        codes = [i - encoder.offset for i in ids]
        encoder.validate_actions(codes)
        return {"actions": codes}
    text = tok.decode(ids, skip_special_tokens=False)
    reasoning, separator, answer = text.removeprefix("<think>").partition("</think>")
    if not separator:
        return {}
    return {"reasoning": reasoning.strip(), "answer": answer.strip()}
