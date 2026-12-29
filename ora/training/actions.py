"""Convert observation-anchored physical action chunks to Ora policy targets."""

import json
from itertools import batched

import numpy as np

from ora.data.robots import XDOF_EEF_ROT6D_CHUNK_EMBODIMENT_ID
from ora.models.base_adapter import FMVLAAdapter
from ora.models.tokenizers.fsq import file_sha256
from ora.models.tokenizers.fsq_action import FSQActionTokenizer, FSQActionTokenizerCfg


def load_statistics(root):
    config = json.loads((root / "config.json").read_text())
    meta = config.get("ora_action_config") or config.get("one_model_action_config")
    if not meta:
        raise ValueError("Expected an Ora checkpoint")
    sidecar = json.loads((root / meta["path"]).read_text())
    spec = sidecar["norm_stats"]
    path = root / spec["path"]
    if file_sha256(path) != spec["sha256"]:
        raise ValueError("Normalization statistics do not match the checkpoint")
    return sidecar, json.loads(path.read_text())[XDOF_EEF_ROT6D_CHUNK_EMBODIMENT_ID]


def load_action_codec(root):
    sidecar, statistics = load_statistics(root)
    settings = sidecar["action_tokenizer"]
    cfg = FSQActionTokenizerCfg.model_validate(settings)
    resolved = cfg.resolve_artifacts(root, settings)
    codec = FSQActionTokenizer(FSQActionTokenizerCfg.model_validate(resolved))
    stats = statistics["action"]
    norm = sidecar["action_norm_type"]
    codec.validate_norm_stats(stats, norm)
    return codec, norm, stats


def raw_chunks(records, action_input):
    for line, row in records:
        if not isinstance(row, dict) or not isinstance(row.get("steps", []), list):
            raise ValueError(f"Line {line}: expected an object and an optional steps list")
        for j, step in enumerate(row.get("steps", [row]), 1):
            where = f"Line {line}, step {j}"
            if not isinstance(step, dict):
                raise ValueError(f"{where}: expected an object")
            if "raw_actions" not in step:
                if action_input == "raw" and step.get("actions") is not None:
                    raise ValueError(f"{where}: expected raw_actions")
                continue
            if "actions" in step or action_input == "codes":
                raise ValueError(f"{where}: raw_actions conflicts with actions or codes mode")
            values = step.pop("raw_actions")
            if (
                not isinstance(values, list)
                or len(values) != 5
                or any(
                    not isinstance(frame, list) or len(frame) != 20 or any(type(v) not in (int, float) for v in frame)
                    for frame in values
                )
            ):
                raise ValueError(f"{where}: raw_actions must be a 5x20 numeric array")
            with np.errstate(over="ignore"):
                chunk = np.asarray(values, dtype=np.float32)
            if not np.isfinite(chunk).all():
                raise ValueError(f"{where}: expected finite raw_actions")
            grip = chunk[:, [9, 19]]
            if (grip < 0).any() or (grip > 1).any():
                raise ValueError(f"{where}: gripper values must be in [0, 1]")
            yield step, chunk


def prepare_actions(records, model_dir, action_input):
    """Encode once at load time, bounding temporary storage and skipping FSQ for code-only data."""
    codec = None
    for rows in batched(records, 128):
        for batch in batched(raw_chunks(rows, action_input), 128):
            if codec is None:
                if model_dir is None:
                    raise ValueError("Provide a model directory to encode raw_actions")
                codec, norm, stats = load_action_codec(model_dir)
            chunks = np.stack([values for _, values in batch])
            normalized = FMVLAAdapter._normalize(chunks, norm, stats)
            for (step, _), codes in zip(batch, codec.encode_batch(normalized), strict=True):
                step["actions"] = codes
        yield from rows
