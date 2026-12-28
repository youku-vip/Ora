"""Single-example Ora batches. Keep vision patches out of the supervised span."""

import json
from pathlib import Path

import torch
from PIL import Image

from ora.models.qwen3_vl_action.action_content import tokenizer_action_vocab_layout

TEMPLATE = (Path(__file__).parents[1] / "models/qwen3_5/chat_templates/qwen3_5.jinja").read_text()


def read_rows(path):
    rows = []
    with path.open() as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            answer = row.get("answer")
            actions = row.get("actions")
            if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError(f"{path}:{n}: expected a prompt")
            if (answer is None) == (actions is None):
                raise ValueError(f"{path}:{n}: supply either answer or actions")
            if answer is not None and (not isinstance(answer, str) or not answer.strip()):
                raise ValueError(f"{path}:{n}: empty answer")
            if not isinstance(row.get("images", []), list):
                raise ValueError(f"{path}:{n}: images must be a list")
            rows.append(row)
    if not rows:
        raise ValueError("Empty training set")
    return rows


class Encoder:
    def __init__(self, processor, model_dir, image_root):
        self.processor = processor
        self.root = image_root
        self.tokenizer = processor.tokenizer
        self.eos = self.tokenizer.eos_token_id
        self.offset = self.size = self.slots = 0
        config = json.loads((model_dir / "config.json").read_text())
        metadata = config.get("ora_action_config") or config.get("one_model_action_config")
        if metadata:
            sidecar = json.loads((model_dir / metadata["path"]).read_text())
            layout = sidecar["token_layout"]
            self.offset, self.size = tokenizer_action_vocab_layout(
                self.tokenizer, layout["action_token_count"], tuple(layout.get("control_tokens", []))
            )
            self.slots = sidecar["action_tokenizer"]["expected_n_tokens"]
            if self.offset != layout["action_token_offset"] or self.offset + self.size > len(self.tokenizer):
                raise ValueError("Tokenizer does not match Ora action layout")

    def encode(self, row, device):
        images = []
        for name in row.get("images", []):
            with Image.open(self.root / name) as image:
                images.append(image.convert("RGB"))
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": row["prompt"]}]
        action = row.get("actions") is not None
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            chat_template=TEMPLATE,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
            is_action_generation=action,
        )
        inputs = self.processor(text=prompt, images=images or None, return_tensors="pt").to(device)
        if action:
            codes = row["actions"]
            if (
                not self.slots
                or not isinstance(codes, list)
                or len(codes) != self.slots
                or any(type(i) is not int or not 0 <= i < self.size for i in codes)
            ):
                raise ValueError(f"Expected {self.slots} local action codes in [0, {self.size})")
            ids = [self.offset + i for i in codes]
        else:
            ids = self.tokenizer.encode(row["answer"].strip(), add_special_tokens=False)
        return inputs, torch.tensor([ids + [self.eos]], device=device)


def append_tokens(prompt, completion):
    batch = dict(prompt)
    batch["input_ids"] = torch.cat([prompt["input_ids"], completion], dim=1)
    for key, value in (("attention_mask", 1), ("mm_token_type_ids", 0)):
        if key in prompt:
            batch[key] = torch.nn.functional.pad(prompt[key], (0, completion.size(1)), value=value)
    return batch
