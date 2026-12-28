"""Ora-specific vocabulary and reward adapters for TRL GRPOTrainer."""

from difflib import SequenceMatcher
from math import isfinite

from trl import GRPOTrainer


class OraGRPOTrainer(GRPOTrainer):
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
    if isinstance(prediction, list):
        return sum(a == b for a, b in zip(row["actions"], prediction, strict=True)) / len(prediction)
    return SequenceMatcher(None, row["answer"].strip().casefold(), prediction.strip().casefold()).ratio()


def reward_adapter(encoder, rows, reward_fn):
    def ora_reward(completion_ids, row_index, **kwargs):
        scores = []
        for i, ids in zip(row_index, completion_ids, strict=True):
            row = rows[i]
            if row.get("actions") is not None:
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
