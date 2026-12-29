"""Read Ora's editable episode directories, joining decisions to observations by local frame index."""

import json
import re
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ora.data.robots import XDOF_EEF_ROT6D_CHUNK_EMBODIMENT_ID, get_robot_config
from ora.models.base_adapter import FMVLAAdapter
from ora.models.tokenizers.state import BinningStateTokenizer, BinningStateTokenizerCfg

from .actions import load_statistics

CAMERAS = ("head", "left_wrist", "right_wrist")
CAMERA_NAMES = get_robot_config(XDOF_EEF_ROT6D_CHUNK_EMBODIMENT_ID).camera_names


class Frame(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    frame_index: int = Field(ge=0)
    timestamp: float | None = Field(default=None, ge=0)
    state: list[float] | None = Field(default=None, alias="observation.state", min_length=20, max_length=20)
    state_bins: list[int] | None = None
    observation: str = ""


def _records(path, episode_index):
    last = -1
    with path.open(encoding="utf-8") as stream:
        for line, text in enumerate(stream, 1):
            if not text.strip():
                continue
            try:
                record = json.loads(text)
                if not isinstance(record, dict):
                    raise ValueError("Expected a JSON object")
                episode = record.pop("episode_index", episode_index)
                if type(episode) is not int or episode != episode_index:
                    raise ValueError("episode_index does not match directory")
                index = record.get("frame_index")
                if type(index) is not int or index <= last:
                    raise ValueError("frame_index must be nonnegative and strictly increasing")
                last = index
            except ValueError as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
            yield index, record


def _frames(folder, episode):
    frames = {}
    previous = None
    for index, data in _records(folder / "frames.jsonl", episode):
        try:
            frame = Frame.model_validate(data)
            if frame.state is not None and frame.state_bins is not None:
                raise ValueError("Choose observation.state or state_bins")
            if frame.timestamp is not None:
                if previous is not None and frame.timestamp <= previous:
                    raise ValueError("Timestamps must increase within each episode")
                previous = frame.timestamp
            frames[index] = frame
        except ValueError as exc:
            raise ValueError(f"{folder}/frames.jsonl frame {index}: {exc}") from exc
    return frames


def _state_encoder(model_dir):
    if model_dir is None:
        raise ValueError("observation.state requires an Ora checkpoint for normalization")
    config, stats = load_statistics(model_dir)
    tokenizer = BinningStateTokenizer(BinningStateTokenizerCfg.model_validate(config["state_tokenizer"]))

    def encode(state):
        values = np.array(state, dtype=np.float32)
        if not np.isfinite(values).all() or any(not 0 <= values[i] <= 1 for i in (9, 19)):
            raise ValueError("Expected finite 20D state with gripper closure in [0, 1]")
        norm = FMVLAAdapter._normalize(values, config["state_norm_type"], stats["state"])
        return [int(v) for v in tokenizer.encode(norm).split()]

    return encode


def directory_records(root: Path, model_dir):
    if (root / "meta/info.json").exists():
        raise ValueError("Export native LeRobot v3 data first with python -m ora.training.export_lerobot")
    folders = [root] if (root / "frames.jsonl").is_file() else sorted(p for p in root.glob("episode_*") if p.is_dir())
    if not folders:
        raise ValueError(f"{root}: expected episode_NNNNNN directories")
    encode_state = None
    for folder in folders:
        match = re.fullmatch(r"episode_(\d{6,})", folder.name)
        if not match:
            raise ValueError(f"{folder}: expected episode_NNNNNN")
        episode = int(match[1])
        frames = _frames(folder, episode)
        steps = []
        task = None
        for index, decision in _records(folder / "trajectory.jsonl", episode):
            if index not in frames:
                raise ValueError(f"{folder}: no observation for frame {index}")
            frame = frames[index]
            if not steps:
                task = decision.pop("task", None)
            decision.pop("frame_index")
            if decision.keys() - {"instruction", "reasoning", "answer", "actions", "raw_actions", "done", "loss"}:
                raise ValueError(
                    f"{folder}: unexpected trajectory fields at frame {index}. Put task on the first row only"
                )
            images = {}
            for camera, name in zip(CAMERAS, CAMERA_NAMES, strict=True):
                path = folder / camera / f"{index:06d}.jpg"
                if not path.is_file():
                    raise FileNotFoundError(path)
                images[name] = str(path.relative_to(root))
            state = frame.state_bins
            if frame.state is not None:
                if encode_state is None:
                    encode_state = _state_encoder(model_dir)
                state = encode_state(frame.state)
            steps.append(dict(images=images, observation=frame.observation, state_bins=state, **decision))
        yield folder.name, dict(episode_id=folder.name, task=task, steps=steps)
