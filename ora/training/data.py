"""Single-example Ora batches. Keep vision patches out of the supervised span."""

import json
from pathlib import Path

import torch
from PIL import Image

from ora.models.qwen3_vl_action.action_content import tokenizer_action_vocab_layout

from .actions import prepare_actions
from .directories import directory_records
from .episodes import DIRECT_PREFIX, Episode, episode_batch, messages, validate_codes

TEMPLATE = (Path(__file__).parents[1] / "models/qwen3_5/chat_templates/qwen3_5.jinja").read_text()


# Per-chat direct replies prefill the empty think block. Leave the historical
# reasoning of other turns intact even in a mixed batch.
TEMPLATE += (
    "{%- if add_generation_prompt and is_action_generation and messages[-1].enable_thinking is false %}"
    + DIRECT_PREFIX
    + "{% endif %}"
)


def _records(path, model_dir, native_options):
    if (path / "meta/info.json").is_file():
        from .lerobot import native_records

        yield from native_records(path, model_dir, **native_options)
    elif path.is_dir():
        yield from directory_records(path, model_dir)
    else:
        with path.open(encoding="utf-8") as stream:
            yield from ((n, json.loads(line)) for n, line in enumerate(stream, 1) if line.strip())


def read_rows(path, model_dir=None, action_input="auto", **native_options):
    rows = []
    records = _records(path, model_dir, native_options)
    for n, row in prepare_actions(records, model_dir, action_input):
        if "steps" in row:
            try:
                rows.append(Episode.model_validate(row).model_dump(exclude_none=True))
            except ValueError as exc:
                raise ValueError(f"{path}:{n}: {exc}") from exc
            continue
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
    if len({"steps" in row for row in rows}) > 1:
        raise ValueError("Use separate files for episodes and legacy single-turn rows")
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

    def images(self, row):
        images = []
        for name in row.get("images", []):
            with Image.open(self.root / name) as image:
                images.append(image.convert("RGB"))
        return images

    def encode(self, row, device):
        images = self.images(row)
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
            self.validate_actions(codes)
            ids = [self.offset + i for i in codes]
        else:
            ids = self.tokenizer.encode(row["answer"].strip(), add_special_tokens=False) + [self.eos]
        return inputs, torch.tensor([ids], device=device)

    def validate_actions(self, codes):
        if (
            not self.slots
            or not isinstance(codes, list)
            or len(codes) != self.slots
            or any(type(i) is not int or not 0 <= i < self.size for i in codes)
        ):
            raise ValueError(f"Expected {self.slots} local action codes in [0, {self.size})")


def append_tokens(prompt, completion):
    batch = dict(prompt)
    batch["input_ids"] = torch.cat([prompt["input_ids"], completion], dim=1)
    for key, value in (("attention_mask", 1), ("mm_token_type_ids", 0)):
        if key in prompt:
            batch[key] = torch.nn.functional.pad(prompt[key], (0, completion.size(1)), value=value)
    return batch


class SupervisedCollator:
    def __init__(self, encoder, max_length):
        self.encoder = encoder
        self.max_length = max_length

    def _example(self, row):
        if "steps" in row:
            return episode_batch(row, self.encoder, self.max_length)
        prompt, target = self.encoder.encode(row, "cpu")
        batch = append_tokens(prompt, target)
        if batch["input_ids"].size(1) > self.max_length:
            raise ValueError("Example exceeds --max-length including completion")
        batch["labels"] = torch.nn.functional.pad(target, (prompt["input_ids"].size(1), 0), value=-100)
        batch["loss_groups"] = batch["labels"].ne(-100).long() * (3 if row.get("actions") is not None else 2)
        return batch

    def __call__(self, rows):
        examples = [self._example(row) for row in rows]
        if len(examples) == 1:
            return examples[0]
        # Right pad only sequence fields. Qwen expects flattened patches and
        # one grid per image in the same order as the placeholders.
        width = max(item["input_ids"].size(1) for item in examples)
        pad_values = {
            "input_ids": self.encoder.tokenizer.pad_token_id,
            "labels": -100,
            "loss_groups": 0,
            "attention_mask": 0,
            "mm_token_type_ids": 0,
        }
        result = {}
        for key, fill in pad_values.items():
            fields = [item.get(key, torch.zeros_like(item["input_ids"])) for item in examples]
            result[key] = torch.cat([torch.nn.functional.pad(x, (0, width - x.size(1)), value=fill) for x in fields])
        for key in ("pixel_values", "image_grid_thw"):
            if tensors := [item[key] for item in examples if key in item]:
                result[key] = torch.cat(tensors)
        return result


class Prompts(torch.utils.data.Dataset):
    """Decode camera images lazily, retaining row indices for custom rewards."""

    def __init__(self, rows, encoder):
        self.rows = rows
        self.encoder = encoder
        self.episodes = "steps" in rows[0]
        self.targets = []
        if self.episodes:
            self.action = False
            for i, row in enumerate(rows):
                validate_codes(row, encoder)
                self.targets.extend((i, j) for j, step in enumerate(row["steps"]) if step.get("loss", True))
            return
        self.action = rows[0].get("actions") is not None
        for row in rows:
            if (row.get("actions") is not None) != self.action:
                raise ValueError("Use separate GRPO runs for action and language rewards")
            if self.action:
                encoder.validate_actions(row["actions"])

    def __len__(self):
        return len(self.targets) if self.episodes else len(self.rows)

    def reward_row(self, index):
        if not self.episodes:
            return self.rows[index]
        i, j = self.targets[index]
        row = self.rows[i]
        return {**row, "steps": row["steps"][: j + 1], "step_index": j}

    def __getitem__(self, index):
        if self.episodes:
            i, j = self.targets[index]
            turns, images = messages(self.rows[i], self.encoder.root, predict=j)
            return {"prompt": turns, "images": images, "row_index": index}
        row = self.rows[index]
        return {
            "prompt": [{"role": "user", "content": row["prompt"]}],
            "images": self.encoder.images(row),
            "row_index": index,
        }
