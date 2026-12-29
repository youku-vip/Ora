"""Directory alignment, camera order and LeRobot v3 conversion without downloading weights."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from ora.training.data import read_rows
from ora.training.directories import CAMERA_NAMES, CAMERAS
from ora.training.episodes import messages
from ora.training.export_lerobot import export_episode, relative_chunk

pytestmark = pytest.mark.cpu
EXAMPLE = Path(__file__).resolve().parents[2] / "examples/training/dataset"
POSE = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0] * 2


def write(folder, name, rows):
    (folder / name).write_text("".join(json.dumps(row) + "\n" for row in rows))


def episode(root, number):
    folder = root / f"episode_{number:06d}"
    folder.mkdir()
    for i, camera in enumerate(CAMERAS):
        (folder / camera).mkdir()
        for frame in (0, 2):
            Image.new("RGB", (8, 8), (i * 20 + frame,) * 3).save(folder / camera / f"{frame:06d}.jpg")
    write(folder, "frames.jsonl", [{"frame_index": i, "observation": f"frame {i}"} for i in range(3)])
    write(
        folder,
        "trajectory.jsonl",
        [
            {"frame_index": 0, "task": f"Task {number}", "reasoning": "Reach", "actions": [1] * 5, "loss": False},
            {"frame_index": 2, "instruction": "Stop", "reasoning": "Stopped", "answer": "OK"},
        ],
    )
    return folder


def test_directory_join_and_history(tmp_path):
    second = episode(tmp_path, 2)
    episode(tmp_path, 1)
    rows = read_rows(tmp_path)
    assert [row["task"] for row in rows] == ["Task 1", "Task 2"]
    assert [s["observation"] for s in rows[1]["steps"]] == ["frame 0", "frame 0", "frame 2"]
    assert list(rows[1]["steps"][0]["images"]) == list(CAMERA_NAMES)
    prompt, images = messages(rows[1], tmp_path, predict=2)
    assert "Task 1" not in str(prompt) and "Stopped" not in str(prompt)
    assert prompt[1]["reasoning_content"] == "Reach"
    assert prompt[3]["content"] == "<|action_1|>" * 5
    assert [im.getpixel((0, 0))[0] for im in images] == [0, 20, 40, 0, 20, 40, 2, 22, 42]
    assert messages(read_rows(second)[0], second, predict=2)[0] == prompt


def test_bundled_directory():
    (row,) = read_rows(EXAMPLE)
    assert row["steps"][-1]["done"]
    prompt, images = messages(row, EXAMPLE, predict=2)
    assert len(images) == 9
    assert prompt[3]["content"].startswith("<|action_3|>")
    assert row["steps"][2]["answer"] not in str(prompt)


@pytest.mark.parametrize(
    "file,records,match",
    [
        ("frames.jsonl", [{"frame_index": 0}, {"frame_index": 0}], "strictly increasing"),
        ("frames.jsonl", [{"frame_index": 0, "timestamp": 1}, {"frame_index": 2, "timestamp": 0}], "Timestamps"),
        ("frames.jsonl", [{"frame_index": 0, "episode_index": 2}], "episode_index"),
        ("frames.jsonl", [{"frame_index": 0, "observation.state": POSE, "state_bins": [0] * 20}], "Choose"),
        ("trajectory.jsonl", [{"frame_index": 3}], "no observation"),
        ("trajectory.jsonl", [{"frame_index": 2}, {"frame_index": 0}], "strictly increasing"),
        ("trajectory.jsonl", [{"frame_index": 0, "observation": "future"}], "unexpected trajectory"),
    ],
)
def test_bad_alignment(tmp_path, file, records, match):
    write(episode(tmp_path, 1), file, records)
    with pytest.raises(ValueError, match=match):
        read_rows(tmp_path)


def test_missing_camera(tmp_path):
    folder = episode(tmp_path, 1)
    (folder / "right_wrist/000002.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="right_wrist"):
        read_rows(tmp_path)


def test_absolute_goals_share_one_measured_anchor():
    anchor = POSE.copy()
    anchor[0] = 0.3
    anchor[3:9] = [0, 1, 0, -1, 0, 0]
    goals = np.array([POSE] * 5, dtype=float)
    goals[:, 0] = np.arange(5) + 0.3
    goals[:, 19] = np.linspace(0, 1, 5)
    result = np.asarray(relative_chunk(anchor, goals))
    np.testing.assert_allclose(result[:, 0], np.arange(5))
    np.testing.assert_allclose(result[0, 3:9], [0, -1, 0, 1, 0, 0])
    np.testing.assert_allclose(result[:, 19], goals[:, 19])


@pytest.mark.parametrize("fmt", ["absolute-eef", "codes", "raw"])
def test_export_episode_boundaries(tmp_path, fmt, monkeypatch):
    class Dataset:
        meta = SimpleNamespace(episodes=[{}, dict(dataset_from_index=20, dataset_to_index=36)])

        def __getitem__(self, index):
            keys = {camera: torch.zeros(3, 8, 8) for camera in CAMERAS}
            return {
                **keys,
                "episode_index": 1,
                "frame_index": index - 20,
                "timestamp": (index - 20) / 30,
                "observation.state": torch.tensor(POSE),
                "task": "lift" if index == 20 else "place",
                "action": torch.arange(5) if fmt == "codes" else torch.tensor([POSE] * 5),
                "action_is_pad": torch.tensor([index + 9 >= 36]),
            }

    folder = tmp_path / "episode_000001"
    export_episode(Dataset(), folder, 1, CAMERAS, fmt, 5)
    decisions = list(map(json.loads, (folder / "trajectory.jsonl").read_text().splitlines()))
    assert [d["frame_index"] for d in decisions] == ([0, 5] if fmt == "absolute-eef" else [0, 5, 10, 15])
    assert decisions[0]["task"] == "lift" and decisions[1]["instruction"] == "place"
    if fmt == "codes":
        stats = {"state": {"q01": [0] * 20, "q99": [1] * 20}}
        settings = {"state_norm_type": "quantile", "state_tokenizer": {"num_bins": 256, "zero_pad_bin_indices": True}}
        monkeypatch.setattr("ora.training.directories.load_statistics", lambda root: (settings, stats))
        first = read_rows(tmp_path, tmp_path, "codes")[0]["steps"][0]
        assert first["actions"] == list(range(5))
        assert first["state_bins"] == [255 * v for v in POSE]
    else:
        assert decisions[0]["raw_actions"] == [POSE] * 5


def test_export_preserves_reasoning_and_reply(tmp_path):
    class Dataset:
        meta = SimpleNamespace(episodes=[dict(dataset_from_index=0, dataset_to_index=2)])

        def __getitem__(self, index):
            return {
                **{camera: torch.zeros(3, 8, 8) for camera in CAMERAS},
                "episode_index": 0,
                "frame_index": index,
                "timestamp": index / 6,
                "observation.state": torch.tensor(POSE),
                "task": "close",
                "action": torch.arange(5),
                "reasoning": "ready" if index == 0 else "closed",
                "answer": "" if index == 0 else "Done.",
            }

    folder = tmp_path / "episode_000000"
    export_episode(Dataset(), folder, 0, CAMERAS, "codes", 1)
    first, second = map(json.loads, (folder / "trajectory.jsonl").read_text().splitlines())
    assert first == {"frame_index": 0, "task": "close", "reasoning": "ready", "actions": [0, 1, 2, 3, 4]}
    assert second == {"frame_index": 1, "reasoning": "closed", "answer": "Done."}
