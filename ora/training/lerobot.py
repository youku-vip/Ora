"""Native local LeRobot v3 Parquet/MP4 reader with frame-aligned Ora annotations."""

import json
from functools import lru_cache
from random import Random
from typing import get_args

from .config import ReplaySettings, TurnSource, infer_source
from .directories import ANNOTATION_FIELDS, CAMERA_NAMES, CAMERAS, _records, _state_encoder
from .export_lerobot import ACTION_OFFSETS, recording_fps, relative_chunk

DEFAULT_KEYS = tuple(f"observation.images.{name}" for name in CAMERAS)
LABELS = ANNOTATION_FIELDS | {"text_only"}


def _path(root, template, meta, prefix, key=None):
    relative = template.format(
        chunk_index=meta[f"{prefix}/chunk_index"], file_index=meta[f"{prefix}/file_index"], video_key=key
    )
    path = (root / relative).resolve(strict=True)
    return str(path.relative_to(root.resolve()))


def _sources(root, info, meta, keys, shard):
    for name, key in zip(CAMERA_NAMES, keys, strict=True):
        dtype = info["features"][key]["dtype"]
        if dtype == "video":
            prefix = f"videos/{key}"
            path = _path(root, info["video_path"], meta, prefix, key)
            yield name, (path, meta[f"{prefix}/from_timestamp"], meta[f"{prefix}/to_timestamp"])
        elif dtype == "image":
            yield name, (shard, key)
        else:
            raise ValueError(f"Unsupported camera type for {key}: {dtype}")


def _images(sources, timestamp, offset, fps):
    images = {}
    for camera, source in sources.items():
        if len(source) == 2:
            path, column = source
            images[camera] = dict(path=path, column=column, row=offset)
        else:
            path, start, end = source
            seconds = start + timestamp
            if not start <= seconds < end:
                raise ValueError(f"{path}: timestamp {seconds} outside episode")
            images[camera] = dict(path=path, seconds=seconds, fps=fps)
    return images


def _needs_native_action(step, settings, mode):
    """Decide before sampling. Explicit text-only records never need a future window."""
    source = step.setdefault("source", infer_source(step.get("instruction", "")))
    if source not in get_args(TurnSource):
        raise ValueError(f"Invalid source: {source!r}")
    text = bool(step.get("reasoning") or step.get("answer"))
    paired = "actions" in step or "raw_actions" in step
    text_only = step.pop("text_only", False)
    if type(text_only) is not bool or (text_only and (not text or paired)):
        raise ValueError("text_only requires text without an action")
    if "replay_action" in step and type(step["replay_action"]) is not bool:
        raise ValueError("replay_action must be a boolean")
    eligible = text and not text_only and step.get("enable_thinking", True) and not step.get("done")
    replay = step.get("replay_action", eligible and (paired or mode != "sidecar") and settings.should_replay(source))
    if replay and not eligible:
        raise ValueError("replay_action requires a thinking-enabled text turn without text_only or done")
    if text and paired and not replay:
        raise ValueError("Explicit action conflicts with text-only policy. Set replay_action=true or remove the action")
    step["replay_action"] = replay
    return not paired and not step.get("done") and (not text or replay)


def sampling_offset(strategy, seed, episode, epoch, stride):
    """Independent of process order, worker rank and previous RNG calls."""
    if strategy == "fixed" or stride == 1:
        return 0
    if strategy == "random":
        return Random(f"{seed}:{episode}:{epoch}:random").randrange(stride)
    if strategy != "cycle":
        raise ValueError(f"Unknown sampling strategy: {strategy}")
    cycle, position = divmod(epoch, stride)
    offsets = list(range(stride))
    rng = Random(f"{seed}:{episode}:{cycle}:cycle")
    if cycle == 0:
        # Keep the first pass compatible with existing one-epoch runs.
        offsets[1:] = rng.sample(offsets[1:], stride - 1)
    else:
        rng.shuffle(offsets)
    return offsets[position]


def _align_labels(frames, labels, shift, action_stop, stride, settings, mode):
    """Move whole events, including dialogue and completion, without changing their order."""
    if not shift:
        return labels
    size = len(frames)
    aligned = {}
    following = size
    # Work backwards so adjacent annotations can move together.
    for i in reversed(labels):
        label = labels[i]
        target = i + shift
        if label.get("done") and target >= size:
            # Last available observation on this epoch's grid. Never move
            # completion ahead of a previous annotation or across a task change.
            target = size - 1 - (size - 1 - shift) % stride
            if any(target <= j < i for j in labels):
                target = i
        movable = any(label.get(k) for k in ("reasoning", "answer", "instruction", "done"))
        if (
            movable
            and "actions" not in label
            and "raw_actions" not in label
            and 0 <= target < following
            and (target < action_stop or not _needs_native_action(label.copy(), settings, mode))
            and all(
                frames[j]["task_index"] == frames[i]["task_index"] for j in range(min(i, target), max(i, target) + 1)
            )
        ):
            aligned[target] = dict(label, frame_index=target)
            following = target
        else:
            aligned[i] = label
            following = i
    return dict(reversed(aligned.items()))


def _regular_count(events, delta, stride, action_stop):
    stop = min([action_stop] + [i for i, label in events.items() if label.get("done")])
    return len(range(delta, stop, stride)) - sum(i < stop and i % stride == delta for i in events)


def _decisions(frames, labels, mode, stride, settings, tasks, shift=0):
    """Include every annotated frame even when it is off the regular action grid."""
    size = len(frames)
    if any(index >= size for index in labels):
        raise ValueError("trajectory frame_index is outside the episode")
    previous = tasks[frames[0]["task_index"]]
    for index, frame in enumerate(frames):
        if index not in labels and (mode == "sidecar" or index % stride != shift):
            continue
        step = labels.get(index, {"frame_index": index}).copy()
        if extra := step.keys() - LABELS:
            raise ValueError(f"Unexpected annotation fields at frame {index}: {sorted(extra)}")
        current = tasks[frame["task_index"]]
        if current != previous and "instruction" not in step:
            step["instruction"] = current
            step.setdefault("source", "task_prompt")
        if _needs_native_action(step, settings, mode):
            if mode == "absolute-eef":
                if index + ACTION_OFFSETS[-1] >= size:
                    if index in labels:
                        raise ValueError(
                            f"Frame {index} has no complete action window. Supply an explicit target "
                            "or set replay_action=false for text without a following action."
                        )
                    continue
                goals = [frames[index + offset]["action"] for offset in ACTION_OFFSETS]
                step["raw_actions"] = relative_chunk(frame["observation.state"], goals)
            elif mode == "raw":
                step["raw_actions"] = frame["action"]
            elif mode == "codes":
                step["actions"] = frame["action"]
            else:
                raise ValueError(f"Missing output at sidecar frame {index}")
        previous = current
        yield index, step
        if step.get("done"):
            if any(i > index for i in labels):
                raise ValueError("Annotations after done are not allowed")
            break


def native_records(
    root,
    model_dir,
    *,
    trajectory_root=None,
    action_format="auto",
    stride=None,
    camera_keys=None,
    sampling_strategy="cycle",
    sampling_seed=42,
    epoch=0,
    prompt_padding=None,
    **replay_options,
):
    import pyarrow.parquet as pq

    settings = ReplaySettings(**replay_options)
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0":
        raise ValueError("Expected a local LeRobot v3.0 Parquet dataset")
    features = info["features"]
    keys = camera_keys or DEFAULT_KEYS
    if len(keys) != 3 or len(set(keys)) != 3 or not set(keys) <= features.keys():
        raise ValueError("Set lerobot_camera_keys to three camera columns in head, left wrist, right wrist order")
    shape = tuple(features.get("action", {}).get("shape", []))
    layouts = {(20,): "absolute-eef", (5, 20): "raw", (5,): "codes"}
    if action_format == "auto":
        action_format = layouts.get(shape, "sidecar")
    if action_format != "sidecar" and action_format != layouts.get(shape):
        raise ValueError(f"Action shape {shape} does not match {action_format}")
    fps = recording_fps(info)
    if stride is None:
        stride = 5 if action_format == "absolute-eef" else 1
    if stride < 1:
        raise ValueError("lerobot_stride must be positive")
    tasks = {}
    for task in pq.read_table(root / "meta/tasks.parquet").to_pylist():
        tasks[task["task_index"]] = task.get("task", task.get("__index_level_0__"))
    encode = _state_encoder(model_dir)

    @lru_cache(maxsize=1)
    def read_shard(path):
        columns = ["episode_index", "frame_index", "index", "timestamp", "task_index", "observation.state"]
        if action_format != "sidecar":
            columns.append("action")
        return pq.read_table(root / path, columns=columns, memory_map=True)

    seen = set()
    for file in sorted((root / "meta/episodes").rglob("*.parquet")):
        parquet = pq.ParquetFile(file)
        columns = [name for name in parquet.schema_arrow.names if not name.startswith("stats/")]
        for meta in parquet.read(columns=columns).to_pylist():
            ep = meta["episode_index"]
            if ep in seen:
                raise ValueError(f"Duplicate episode {ep}")
            seen.add(ep)
            name = f"episode_{ep:06d}"
            sidecar = (trajectory_root or root) / name / "trajectory.jsonl"
            labels = dict(_records(sidecar, ep))
            path = _path(root, info["data_path"], meta, "data")
            shard = read_shard(path)
            start, end = meta["dataset_from_index"], meta["dataset_to_index"]
            offset = start - shard["index"][0].as_py()
            if offset < 0 or end <= start or end - start != meta["length"] or offset + end - start > len(shard):
                raise ValueError(f"{name}: invalid Parquet episode bounds")
            frames = shard.slice(offset, end - start).to_pylist()
            for i, frame in enumerate(frames):
                if (frame["episode_index"], frame["frame_index"], frame["index"]) != (ep, i, start + i):
                    raise ValueError(f"{name}: mismatched Parquet indexes at frame {i}")
            sources = dict(_sources(root, info, meta, keys, path))
            steps = []
            task = tasks[frames[0]["task_index"]]
            try:
                shift = 0
                if action_format != "sidecar" and stride > 1 and sampling_strategy != "fixed":
                    if any(i >= len(frames) for i in labels):
                        raise ValueError("trajectory frame_index is outside the episode")
                    stop = len(frames) - (ACTION_OFFSETS[-1] if action_format == "absolute-eef" else 0)
                    shift = sampling_offset(sampling_strategy, sampling_seed, ep, epoch, stride)
                    if shift >= stop and not labels:
                        shift = 0
                    events = _align_labels(frames, labels, shift, stop, stride, settings, action_format)
                    if prompt_padding is not None:
                        # A moving done also changes the number of regular prompts before it.
                        maximum = max(
                            _regular_count(
                                _align_labels(frames, labels, d, stop, stride, settings, action_format),
                                d,
                                stride,
                                stop,
                            )
                            for d in range(min(stride, max(1, stop)))
                        )
                        prompt_padding.append(maximum - _regular_count(events, shift, stride, stop))
                    labels = events
                for i, step in _decisions(frames, labels, action_format, stride, settings, tasks, shift):
                    frame = frames[i]
                    state = frame["observation.state"]
                    if len(state) != 20:
                        raise ValueError("Expected 20D absolute EEF observation.state")
                    step["state_bins"] = encode(state)
                    step["images"] = _images(sources, frame["timestamp"], offset + i, fps)
                    steps.append(step)
            except ValueError as exc:
                raise ValueError(f"{sidecar}: {exc}") from exc
            yield name, dict(task=task, episode_id=name, steps=steps)
    if len(seen) != info["total_episodes"]:
        raise ValueError("LeRobot episode metadata is incomplete")
