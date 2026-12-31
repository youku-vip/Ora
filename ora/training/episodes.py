"""Ordered Ora demonstrations. One observation and one policy decision per step."""

from pathlib import Path

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ora.models.qwen3_vl_action.action_content import ROBOT_TASK_DONE_TOKEN, action_token_str

from .config import TurnSource, infer_source
from .media import EmbeddedFrame, VideoFrame, load_images

DIRECT_PREFIX = "<think>\n\n</think>\n\n"


class Step(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)

    frame_index: int | None = Field(default=None, ge=0)
    images: dict[str, str | VideoFrame | EmbeddedFrame] = Field(default_factory=dict)
    state_bins: list[int] | None = None
    observation: str = ""
    instruction: str = ""
    source: TurnSource | None = None
    reasoning: str | None = None
    answer: str = ""
    enable_thinking: bool = True
    replay_action: bool = False
    actions: list[int] | None = None
    done: bool = False
    loss: bool = True

    @model_validator(mode="after")
    def check_step(self):
        # The chat template adds one canonical pair. Normalize annotated spans
        # before Episode checks for embedded or unmatched control tokens.
        if self.reasoning and self.reasoning.startswith("<think>"):
            for end in ("</think>", "<think>"):
                if self.reasoning.endswith(end):
                    self.reasoning = self.reasoning[len("<think>") : -len(end)].strip()
                    break
        if self.reasoning == "":
            if not self.answer:
                raise ValueError("Empty reasoning")
            self.reasoning = None
        if self.source is None:
            self.source = infer_source(self.instruction)
        if self.replay_action and (
            not (self.answer or self.reasoning) or self.actions is None or not self.enable_thinking
        ):
            raise ValueError("replay_action requires text and a matching action")
        if not self.enable_thinking and (not self.answer or self.reasoning):
            raise ValueError("Direct replies require answer without reasoning")
        if self.done:
            if self.reasoning or self.answer or self.actions is not None:
                raise ValueError("done must stand alone")
        elif self.actions is not None:
            if self.answer and not self.replay_action:
                raise ValueError("Use replay_action=true to separate a public answer from a same-capture action")
        elif not self.answer and not self.reasoning:
            raise ValueError("Expected reasoning, answer, actions or done")
        if self.actions is not None and not self.actions:
            raise ValueError("Empty action block")
        if self.state_bins is not None and (
            len(self.state_bins) != 20 or any(not 0 <= i < 256 for i in self.state_bins)
        ):
            raise ValueError("state_bins requires 20 integers in [0, 256)")
        if any(not key or not path for key, path in self.images.items()):
            raise ValueError("Each camera needs a name and path")
        if not (self.images or self.state_bins or self.observation or self.instruction):
            raise ValueError("A step needs a camera, state, observation or instruction")
        return self


class Episode(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", str_strip_whitespace=True)
    task: str = Field(min_length=1)
    episode_id: str | None = None
    steps: list[Step] = Field(min_length=1)

    @model_validator(mode="after")
    def check_episode(self):
        if any(step.done for step in self.steps[:-1]):
            raise ValueError("done must be the last step")
        if not any(step.loss for step in self.steps):
            raise ValueError("No supervised decisions in this episode")
        text = [self.task]
        for step in self.steps:
            text.extend([*step.images, step.observation, step.instruction, step.reasoning or "", step.answer])
        if any(marker in value for value in text for marker in ("<|", "<think>", "</think>")):
            raise ValueError("Supply plain text without control tokens")
        # Lockstep simulation replays the capture after a language turn.
        # Normalize source records once so SFT and GRPO see identical turns.
        turns = []
        for step in self.steps:
            if (step.reasoning or step.replay_action) and step.actions is not None:
                turns.append(step.model_copy(update={"actions": None, "replay_action": False}))
                if not (step.images or step.state_bins or step.observation):
                    raise ValueError("Action replay requires a robot observation")
                step = step.model_copy(
                    update={
                        "reasoning": None,
                        "answer": "",
                        "instruction": "",
                        "source": "autonomous",
                        "replay_action": False,
                    }
                )
            turns.append(step)
        self.steps = turns
        return self


def messages(row, root: Path, *, predict=None):
    """Render through the current observation. Never open a future frame."""
    turns, images = [], []
    for index, step in enumerate(row["steps"]):
        content = []
        for name, path in step.get("images", {}).items():
            content.extend([{"type": "text", "text": f"{name}: "}, {"type": "image"}])
            images.append(path)
        if step.get("state_bins") is not None:
            bins = " ".join(f"{i:03d}" for i in step["state_bins"])
            content.append({"type": "text", "text": f"State: {bins};"})
        text = [step.get("observation"), row["task"] if index == 0 else None, step.get("instruction")]
        content.append({"type": "text", "text": "\n".join(filter(None, text))})
        turns.append({"role": "user", "content": content})
        if index == predict:
            if not step.get("enable_thinking", True):
                turns[-1]["enable_thinking"] = False
            break
        if step.get("done"):
            reply = {"is_action_turn": True, "content": ROBOT_TASK_DONE_TOKEN}
        elif step.get("actions"):
            reply = {"is_action_turn": True, "content": "".join(action_token_str(i) for i in step["actions"])}
        else:
            reply = {"reasoning_content": step.get("reasoning", ""), "content": step.get("answer", "")}
        turns.append({"role": "assistant", **reply})
    return turns, load_images(Path(row["_media_root"]) if "_media_root" in row else root, images)


def validate_codes(row, encoder):
    if not encoder.slots:
        raise ValueError("Episode training requires an Ora action checkpoint")
    for step in row["steps"]:
        if step.get("actions") is not None:
            encoder.validate_actions(step["actions"])


def episode_batch(row, encoder, max_length):
    """One causal sequence, supervising each enabled assistant span once."""
    validate_codes(row, encoder)
    turns, images = messages(row, encoder.root)
    tok = encoder.tokenizer
    rendered = tok.apply_chat_template(
        turns,
        chat_template=encoder.processor.chat_template,
        tokenize=False,
        enable_thinking=True,
        add_generation_prompt=False,
    )
    batch = dict(encoder.processor(text=rendered, images=images or None, return_tensors="pt"))
    ids = batch["input_ids"][0]
    if len(ids) > max_length:
        raise ValueError(
            f"Episode {row.get('episode_id', '')} needs {len(ids)} tokens, exceeds --max-length {max_length}"
        )
    start = tok.convert_tokens_to_ids("<|im_start|>")
    starts = (ids == start).nonzero().flatten().tolist()
    ends = (ids == encoder.eos).nonzero().flatten().tolist()
    if len(starts) != len(turns) or len(ends) != len(turns):
        raise ValueError("Episode framing does not match the Ora template")
    header = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    labels = torch.full_like(ids, -100)
    # 0 ignored, 1 reasoning, 2 answer, 3 action, 4 done.
    groups = torch.zeros_like(ids)
    for step, left, right in zip(row["steps"], starts[1::2], ends[1::2], strict=True):
        begin = left + len(header)
        if ids[left:begin].tolist() != header or begin >= right:
            raise ValueError("Invalid assistant header or empty decision")
        # Streaming appends the action and done delimiters itself. Text learns its stop token.
        if not step.get("enable_thinking", True):
            prefix = tok.encode(DIRECT_PREFIX, add_special_tokens=False)
            if ids[begin : begin + len(prefix)].tolist() != prefix:
                raise ValueError("Invalid direct reply prefix")
            begin += len(prefix)
        stop = right + int(bool(step.get("reasoning") or step.get("answer")))
        if step.get("loss", True):
            labels[begin:stop] = ids[begin:stop]
            if step.get("actions"):
                groups[begin:stop] = 3
            elif step.get("done"):
                groups[begin:stop] = 4
            elif not step.get("answer"):
                groups[begin:stop] = 1
            else:
                groups[begin:stop] = 2
                if step.get("reasoning"):
                    close = tok.convert_tokens_to_ids("</think>")
                    split = ids[begin:stop].tolist().index(close) + 1
                    groups[begin : begin + split] = 1
    batch["loss_groups"] = groups.unsqueeze(0)
    batch["labels"] = labels.unsqueeze(0)
    return batch
