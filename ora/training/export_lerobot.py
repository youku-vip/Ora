"""Export local LeRobotDataset v3 observations and Ora action targets for editing."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ora.utils.math_utils import rot6d_to_rotmat, rotmat_to_rot6d

CAMERAS = ("head", "left_wrist", "right_wrist")


# Native control ticks, independent of recording frequency and observation stride.
ACTION_OFFSETS = range(5, 10)


def recording_fps(info):
    fps = info.get("fps")
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError("meta/info.json fps must be a finite positive number")
    return fps


def relative_chunk(state, targets):
    """Convert five absolute bimanual goals to the single measured frame at t."""
    anchor = np.asarray(state, dtype=np.float64).reshape(2, 10)
    goals = np.asarray(targets, dtype=np.float64).reshape(5, 2, 10)
    delta = goals.copy()
    delta[..., :3] -= anchor[:, :3]
    with np.errstate(invalid="raise", divide="raise"):
        measured = rot6d_to_rotmat(anchor[:, 3:9])
        desired = rot6d_to_rotmat(goals[..., 3:9])
        delta[..., 3:9] = rotmat_to_rot6d(desired @ measured.swapaxes(-1, -2))
    return delta.reshape(5, 20).tolist()


def export_episode(dataset, folder, episode, keys, action_format, stride):
    bounds = dataset.meta.episodes[episode]
    start, end = bounds["dataset_from_index"], bounds["dataset_to_index"]
    # Drop incomplete future windows before decoding images. Never copy padding into labels.
    stop = end - ACTION_OFFSETS[-1] if action_format == "absolute-eef" else end
    if stop <= start:
        raise ValueError(f"Episode {episode} is too short for a complete target")
    folder.mkdir()
    for camera in CAMERAS:
        (folder / camera).mkdir()
    previous_task = None
    with (
        (folder / "frames.jsonl").open("w", encoding="utf-8") as frames,
        (folder / "trajectory.jsonl").open("w", encoding="utf-8") as trajectory,
    ):
        for index in range(start, stop, stride):
            item = dataset[index]
            frame = int(item["frame_index"])
            if int(item["episode_index"]) != episode or frame != index - start:
                raise ValueError(f"Unexpected LeRobot frame at dataset index {index}")
            state = item["observation.state"].tolist()
            if tuple(item["observation.state"].shape) != (20,):
                raise ValueError("Expected 20D absolute bimanual EEF Rot6D observation.state")
            obs = {
                "episode_index": episode,
                "frame_index": frame,
                "timestamp": float(item["timestamp"]),
                "observation.state": state,
            }
            decision = {"frame_index": frame}
            if item["task"] != previous_task:
                decision["task" if previous_task is None else "instruction"] = item["task"]
                previous_task = item["task"]
            action = item["action"]
            # Optional per-frame text annotations belong to this observation only.
            for field in ("reasoning", "answer"):
                text = item.get(field)
                if text is not None and not isinstance(text, str):
                    raise ValueError(f"Expected a string in {field} at dataset index {index}")
                if text and text.strip():
                    decision[field] = text.strip()
            if "answer" in decision:
                if item.get("enable_thinking") is False:
                    decision["enable_thinking"] = False
            elif action_format == "absolute-eef":
                if item["action_is_pad"].any() or tuple(action.shape) != (5, 20):
                    raise ValueError("Expected five unpadded 20D absolute EEF goals")
                decision["raw_actions"] = relative_chunk(state, action.tolist())
            elif action_format == "raw":
                if tuple(action.shape) != (5, 20):
                    raise ValueError("Expected observation-relative 5x20 action chunks")
                decision["raw_actions"] = action.tolist()
            else:
                codes = action.tolist()
                if tuple(action.shape) != (5,) or any(type(i) is not int or not 0 <= i < 4096 for i in codes):
                    raise ValueError("Expected five local integer action codes")
                decision["actions"] = codes
            for name, key in zip(CAMERAS, keys, strict=True):
                rgb = item[key].permute(1, 2, 0).numpy()
                pixels = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
                Image.fromarray(pixels).save(folder / name / f"{frame:06d}.jpg", quality=95)
            for file, record in ((frames, obs), (trajectory, decision)):
                file.write(json.dumps(record, allow_nan=False, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--action-format", choices=["absolute-eef", "raw", "codes"], required=True)
    parser.add_argument("--camera-keys", nargs=3, default=[f"observation.images.{name}" for name in CAMERAS])
    parser.add_argument("--stride", type=int, help="Frame spacing (default 5 for absolute-eef, otherwise 1)")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    info = json.loads((args.root / "meta/info.json").read_text())
    if info.get("codebase_version") != "v3.0":
        parser.error("Expected a local LeRobot v3.0 dataset")
    if len(set(args.camera_keys)) != 3 or not set(args.camera_keys) <= info["features"].keys():
        parser.error("Supply three distinct --camera-keys in head, left wrist, right wrist order")
    absolute = args.action_format == "absolute-eef"
    try:
        fps = recording_fps(info)
    except ValueError as exc:
        parser.error(str(exc))
    stride = args.stride if args.stride is not None else (5 if absolute else 1)
    if stride < 1:
        parser.error("--stride must be positive")

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    offsets = {"action": [i / fps for i in ACTION_OFFSETS]} if absolute else None
    dataset = LeRobotDataset(
        repo_id=f"local/{args.root.resolve().name}", root=args.root, delta_timestamps=offsets, video_backend="pyav"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        target = Path(temp) / "dataset"
        target.mkdir()
        for ep in range(dataset.num_episodes):
            export_episode(dataset, target / f"episode_{ep:06d}", ep, args.camera_keys, args.action_format, stride)
        target.rename(args.output)
    print(f"Exported {dataset.num_episodes} episodes to {args.output}")


if __name__ == "__main__":
    main()
