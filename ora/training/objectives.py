"""Completion-only SFT and single-update, on-policy GRPO."""

import torch
from transformers import GenerationConfig

from .data import append_tokens


class PolicyWindow:
    """Use the same vocabulary constraints during rollout and recomputation."""

    def __init__(self, encoder, action):
        self.start = encoder.offset if action else 0
        self.stop = encoder.offset + encoder.size if action else encoder.offset or len(encoder.tokenizer)
        self.blocked = (
            []
            if action
            else [encoder.tokenizer.convert_tokens_to_ids(token) for token in ("<|image_pad|>", "<|video_pad|>")]
        )

    def __call__(self, input_ids, scores):
        scores[..., : self.start] = -torch.inf
        scores[..., self.stop :] = -torch.inf
        if self.blocked:
            scores[..., self.blocked] = -torch.inf
        return scores


def log_probs(model, prompt, completion, window=None):
    # Position just before each target predicts that token. Avoid materializing prompt logits.
    logits = (
        model(**append_tokens(prompt, completion), use_cache=False, logits_to_keep=completion.size(1) + 1)
        .logits[:, :-1]
        .float()
    )
    if window is not None:
        logits = window(None, logits)
    return -torch.nn.functional.cross_entropy(logits.transpose(1, 2), completion, reduction="none")


def advantages(rewards):
    if not torch.isfinite(rewards).all():
        raise ValueError("Non-finite GRPO reward")
    return (rewards - rewards.mean()) / (rewards.std(unbiased=False) + 1e-4)


def default_reward(row, prediction):
    if isinstance(prediction, list):
        return sum(a == b for a, b in zip(row["actions"], prediction, strict=True)) / len(prediction)
    from difflib import SequenceMatcher

    return SequenceMatcher(None, row["answer"].strip().casefold(), prediction.strip().casefold()).ratio()


@torch.no_grad()
def rollout(policy, encoder, prompt, row, args, reward_fn):
    action = row.get("actions") is not None
    window = PolicyWindow(encoder, action)
    config = GenerationConfig(
        do_sample=True,
        top_k=0,
        top_p=1.0,
        temperature=1.0,
        use_cache=True,
        max_new_tokens=encoder.slots if action else args.max_new_tokens,
        eos_token_id=encoder.eos,
        pad_token_id=encoder.eos,
    )
    completions, rewards = [], []
    policy.eval()
    try:
        for _ in range(args.group_size):
            ids = policy.generate(**prompt, generation_config=config, logits_processor=[window])
            completion = ids[:, prompt["input_ids"].size(1) :].contiguous()
            if action:
                prediction = (completion[0] - encoder.offset).tolist()
            else:
                prediction = encoder.tokenizer.decode(completion[0], skip_special_tokens=True)
            rewards.append(float(reward_fn(row, prediction)))
            completions.append(completion)
    finally:
        policy.train()
    return completions, torch.tensor(rewards, device=ids.device), window


def grpo_loss(model, policy, prompt, completion, window, advantage, beta):
    if beta:
        with torch.no_grad(), policy.disable_adapter():
            reference = log_probs(policy, prompt, completion, window)
    current = log_probs(model, prompt, completion, window)
    # One optimizer update per group. The behavior policy is still the current
    # policy, so the ratio is 1 in value and clipping is inactive at this step.
    ratio = (current - current.detach()).exp()
    loss = -ratio * advantage
    if beta:
        delta = reference - current
        loss = loss + beta * (delta.exp() - delta - 1)
    return loss.mean()
