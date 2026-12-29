"""Native LeRobot v3 data and sparse Ora annotations, without the LeRobot runtime."""

import json
import shutil
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ora.training import actions, lerobot
from ora.training.config import parse_args
from ora.training.data import read_rows
from ora.training.episodes import messages
from ora.training.media import load_images

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytestmark = pytest.mark.cpu
ROOT = Path(__file__).resolve().parents[2] / "examples/training/lerobot_v3"


@pytest.fixture(autouse=True)
def fake_checkpoint(monkeypatch):
    monkeypatch.setattr(lerobot, "_state_encoder", lambda root: lambda state: [int(100 * v) for v in state])

    class Codec:
        def encode_batch(self, values):
            return np.rint(100 * values[:, :, 19]).astype(int).tolist()

    stats = dict(q01=[-1.0] * 20, q99=[1.0] * 20, offset=[0.0] * 20, gripper_mask=[0] * 9 + [1] + [0] * 9 + [1])
    monkeypatch.setattr(actions, "load_action_codec", lambda root: (Codec(), "quantile_regularize", stats))


def write_labels(root, labels):
    for i in range(2):
        folder = root / f"episode_{i:06d}"
        folder.mkdir(exist_ok=True)
        (folder / "trajectory.jsonl").write_text("".join(json.dumps(row) + "\n" for row in labels))


def test_shared_video_and_parquet():
    pytest.importorskip("av")
    rows = read_rows(ROOT, ROOT, "raw")
    assert len(rows) == 2
    for ep, row in enumerate(rows):
        hand = ["right", "left"][ep]
        assert row["task"] == f"Close the {hand} gripper and confirm."
        steps = row["steps"]
        indexes = [0, 0, 5, 5, 10, 15] if ep else [0, 0, 5, 10, 15]
        assert [s["frame_index"] for s in steps] == indexes
        assert steps[1]["actions"] == ([10, 30, 50, 80, 100] if not ep else [0] * 5)
        assert steps[-3]["actions"] == [100 if not ep else 0] * 5
        assert steps[-2]["state_bins"][19 - 10 * ep] == 100
        assert steps[-2]["answer"] == f"The {hand} gripper is closed."
        assert "actions" not in steps[-2] and steps[-1]["done"]
        turns, images = messages(row, ROOT, predict=len(steps) - 2)
        assert len(turns) == 2 * len(steps) - 3 and len(images) == 3 * (len(steps) - 1)
        assert turns[1]["reasoning_content"] == f"Only the {hand} gripper should close."
        assert turns[1]["content"] == ("" if ep else "I will close the right gripper.")
        assert turns[3]["is_action_turn"] and not steps[1]["answer"]
        if ep:
            assert turns[5]["reasoning_content"] == ""
            assert turns[5]["content"] == "I will keep closing the left gripper."
            assert turns[7]["is_action_turn"] and not steps[3]["answer"]
        assert row["task"] not in str(turns[2])
        assert turns[-1].get("enable_thinking", True) == (not ep)
        assert steps[-2]["answer"] not in str(turns)
        for i, image in enumerate(images):
            rgb = np.asarray(image).mean(axis=(0, 1))
            assert rgb.argmax() == i % 3
            assert rgb.mean() == pytest.approx(30 + ep * 85 + indexes[i // 3] * 3 + 65 / 3, abs=3)


def test_sample_uses_only_parquet_actions(tmp_path):
    root = tmp_path / "native"
    shutil.copytree(ROOT, root)
    for path in root.glob("episode_*/trajectory.jsonl"):
        for line in path.read_text().splitlines():
            assert {"actions", "raw_actions"}.isdisjoint(json.loads(line))

    # Change only the native targets, leaving measured poses and annotations intact.
    path = root / "data/chunk-000/file-000.parquet"
    data = pq.read_table(path)
    targets = data["action"].to_pylist()
    for i in range(len(targets)):
        targets[i][19] = i / 100
    field = data.schema.field("action")
    pq.write_table(
        data.set_column(data.schema.get_field_index("action"), field, pa.array(targets, type=field.type)), path
    )

    rows = read_rows(root, ROOT, "raw", action_format="absolute-eef", stride=5)
    for ep, row in enumerate(rows):
        first, second = [s for s in row["steps"] if "actions" in s]
        reply, done = row["steps"][-2:]
        start = ep * 16
        assert first["actions"] == list(range(start + 5, start + 10))
        assert second["actions"] == list(range(start + 10, start + 15))
        assert "actions" not in reply and "actions" not in done


def test_sparse_labels_override_native_actions(tmp_path):
    labels = [
        dict(frame_index=2, reasoning="<think>Close.<think>", actions=[4] * 5),
        dict(frame_index=5, instruction="Status?", reasoning="<think>OK.</think>", answer="Closing."),
        dict(frame_index=7, done=True),
    ]
    write_labels(tmp_path, labels)
    row = read_rows(ROOT, ROOT, trajectory_root=tmp_path, stride=5)[0]
    assert [s["frame_index"] for s in row["steps"]] == [0, 2, 2, 5, 7]
    assert row["steps"][1]["reasoning"] == "Close."
    assert row["steps"][2]["actions"] == [4] * 5
    assert "actions" not in row["steps"][3]
    row = read_rows(ROOT, ROOT, "codes", trajectory_root=tmp_path, action_format="sidecar")[0]
    assert [s["frame_index"] for s in row["steps"]] == [2, 2, 5, 7]


@pytest.mark.parametrize(
    "labels, error",
    [
        ([dict(frame_index=0, answer="OK", replay_action=True, enable_thinking=False)], "replay_action"),
        ([dict(frame_index=0, reasoning="Check", answer="OK", replay_action=True, text_only=True)], "replay_action"),
        ([dict(frame_index=7, answer="Moving", replay_action=True)], "complete action window"),
        ([dict(frame_index=1), dict(frame_index=1)], "strictly increasing"),
        ([dict(frame_index=0, episode_index=1)], "episode_index"),
        ([dict(frame_index=16)], "outside"),
        ([dict(frame_index=7, reasoning="Hold.")], "complete action window"),
        ([dict(frame_index=0, done=True), dict(frame_index=1)], "after done"),
        ([dict(frame_index=0, reasoning="<think>Hold.")], "control tokens"),
        ([dict(frame_index=0, reasoning="<think><think>X</think></think>")], "control tokens"),
    ],
)
def test_invalid_annotation(tmp_path, labels, error):
    write_labels(tmp_path, labels)
    with pytest.raises(ValueError, match=error):
        read_rows(ROOT, ROOT, trajectory_root=tmp_path)


def test_embedded_images_and_row_groups(tmp_path):
    frames = []
    for index in (20, 40, 60):
        stream = BytesIO()
        Image.new("RGB", (4, 4), (index, 0, 0)).save(stream, format="PNG")
        frames.append({"bytes": stream.getvalue(), "path": None})
    pq.write_table(pa.table({"camera": frames}), tmp_path / "data.parquet", row_group_size=2)
    images = load_images(tmp_path, [dict(path="data.parquet", column="camera", row=i) for i in (2, 0, 1)])
    assert [im.getpixel((0, 0))[0] for im in images] == [60, 20, 40]


@pytest.mark.parametrize("mode", ["sft", "grpo"])
def test_native_settings(mode, tmp_path):
    config = tmp_path / "train.json"
    config.write_text(
        json.dumps(
            dict(
                mode=mode,
                model="model",
                output="out",
                data=str(ROOT),
                lerobot_action_format="sidecar",
                lerobot_stride=5,
                replay_policy="never",
                replay_autonomous_text=False,
                replay_user_reply=True,
                trajectory_root="annotations",
                lerobot_camera_keys=["a", "b", "c"],
            )
        )
    )
    args = parse_args(["--config", str(config), "--lerobot-stride", "3"])
    assert args.replay_policy == "never" and not args.replay_autonomous_text and args.replay_user_reply
    override = parse_args(["--config", str(config), "--replay-policy", "auto", "--no-replay-user-reply"])
    assert override.replay_policy == "auto" and not override.replay_user_reply
    assert args.lerobot_action_format == "sidecar" and args.lerobot_stride == 3
    assert args.trajectory_root == Path("annotations") and args.lerobot_camera_keys == ("a", "b", "c")
    with pytest.raises(ValueError, match="camera"):
        read_rows(ROOT, ROOT, camera_keys=args.lerobot_camera_keys)
    with pytest.raises(ValueError, match="shape"):
        read_rows(ROOT, ROOT, action_format="codes")


@pytest.mark.parametrize("layout", ["codes", "raw"])
def test_prechunked_parquet(tmp_path, layout):
    root = tmp_path / "data"
    shutil.copytree(ROOT, root)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["features"]["action"].update(
        shape=[5] if layout == "codes" else [5, 20], dtype="int64" if layout == "codes" else "float32"
    )
    info_path.write_text(json.dumps(info))
    data_path = root / "data/chunk-000/file-000.parquet"
    data = pq.read_table(data_path)
    chunks = [[i] * 5 if layout == "codes" else [[0] * 19 + [i / 100]] * 5 for i in range(len(data))]
    pq.write_table(data.set_column(data.column_names.index("action"), "action", pa.array(chunks)), data_path)
    write_labels(root, [dict(frame_index=1, reasoning="<think>Move.</think>")])
    rows = read_rows(root, ROOT, layout)
    for ep, row in enumerate(rows):
        assert [s["actions"] for s in row["steps"] if "actions" in s] == [[16 * ep + i] * 5 for i in range(16)]
        assert row["steps"][1]["reasoning"] == "Move."


def test_text_only_tail_and_replay_instruction(tmp_path):
    write_labels(
        tmp_path,
        [
            dict(frame_index=2, instruction="Switch", source="task_prompt", reasoning="Change arm"),
            dict(frame_index=14, reasoning="Check.", text_only=True),
        ],
    )
    steps = read_rows(ROOT, ROOT, trajectory_root=tmp_path)[0]["steps"]
    assert [s["frame_index"] for s in steps] == [0, 2, 2, 5, 14]
    assert steps[1]["instruction"] == "Switch" and not steps[2]["instruction"]
    assert "actions" not in steps[-1] and steps[-1]["reasoning"] == "Check."


def test_cup_replays_and_chat():
    root = ROOT.with_name("lerobot_v3_cup")
    steps = read_rows(root, ROOT, "raw", stride=30)[0]["steps"]
    assert [s["frame_index"] for s in steps] == [0, 0, 30, 60, 90, 90, 120, 120, 150, 180, 210, 240, 240, 270, 300]
    for i in (0, 4, 6, 11):
        text, action = steps[i : i + 2]
        assert text["source"] == "autonomous" and text["answer"] and "actions" not in text
        assert text["images"] == action["images"] and text["state_bins"] == action["state_bins"]
        assert len(action["actions"]) == 5 and not action["instruction"] and not action["answer"]
    assert steps[9]["source"] == "user_chat" and steps[9]["instruction"] == "你现在在做什么？"
    assert "actions" not in steps[9] and steps[-1]["done"]


@pytest.mark.parametrize(
    "options, expected",
    [
        ({}, [0, 2, 4, 6]),
        (dict(replay_policy="never"), [2, 6]),
        (dict(replay_policy="always"), [0, 1, 2, 4, 5, 6]),
        (dict(replay_user_reply=True, replay_autonomous_text=False), [1, 2, 5, 6]),
    ],
)
def test_replay_priority(tmp_path, options, expected):
    write_labels(
        tmp_path,
        [
            dict(frame_index=0, instruction="  ", answer="Plan"),
            dict(frame_index=1, instruction="Status?", reasoning="Busy"),
            dict(frame_index=2, instruction="Go", answer="OK", replay_action=True),
            dict(frame_index=3, answer="Wait", replay_action=False),
            dict(frame_index=4, instruction="Go", source="autonomous", answer="OK"),
            dict(frame_index=5, source="user_chat", answer="Hello"),
            dict(frame_index=6, instruction="Move"),
            dict(frame_index=7, answer="Stop", text_only=True),
            dict(frame_index=8, answer="Direct", enable_thinking=False),
            dict(frame_index=9, done=True),
        ],
    )
    steps = read_rows(ROOT, ROOT, trajectory_root=tmp_path, **options)[0]["steps"]
    assert [s["frame_index"] for s in steps if "actions" in s] == expected
    assert steps[0]["source"] == "autonomous"
    assert all(not s["instruction"] for s in steps if s.get("actions") and s["frame_index"] != 6)


@pytest.mark.parametrize(
    "label, error",
    [
        (dict(source="unknown", answer="OK"), "source"),
        (dict(replay_action="false", answer="OK"), "boolean"),
        (dict(replay_action=True), "replay_action"),
        (dict(replay_action=False, reasoning="Wait", actions=[1] * 5), "conflicts"),
    ],
)
def test_invalid_replay(tmp_path, label, error):
    write_labels(tmp_path, [dict(frame_index=0, **label)])
    with pytest.raises(ValueError, match=error):
        read_rows(ROOT, ROOT, trajectory_root=tmp_path)


@pytest.mark.parametrize("fps", [5, 10, 15, 20, 30, 50, 60])
def test_native_rate_preserves_frame_offsets(tmp_path, fps):
    av = pytest.importorskip("av")
    root = tmp_path / "native"
    shutil.copytree(ROOT, root)
    info_path = root / "meta/info.json"
    info = json.loads(info_path.read_text())
    info["fps"] = fps
    info_path.write_text(json.dumps(info))
    # Two 16-frame episodes share each camera stream. Encode one frame per control tick.
    for video in root.rglob("*.mp4"):
        with av.open(str(video), "w") as output:
            stream = output.add_stream("mpeg4", rate=fps)
            stream.width = stream.height = 64
            for i in range(32):
                frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), i * 7, dtype=np.uint8), format="rgb24")
                output.mux(stream.encode(frame))
            output.mux(stream.encode())

    meta_path = root / "meta/episodes/chunk-000/file-000.parquet"
    meta = pq.read_table(meta_path)
    for name in meta.column_names:
        if name.endswith(("/from_timestamp", "/to_timestamp")):
            start = 16 if name.endswith("/to_timestamp") else 0
            meta = meta.set_column(meta.column_names.index(name), name, [[start / fps, (start + 16) / fps]])
    pq.write_table(meta, meta_path)
    path = root / "data/chunk-000/file-000.parquet"
    data = pq.read_table(path)
    data = data.set_column(data.column_names.index("timestamp"), "timestamp", [[i / fps for i in range(16)] * 2])
    actions_by_frame = data["action"].to_pylist()
    for i, target in enumerate(actions_by_frame):
        target[19] = i / 100
    pq.write_table(data.set_column(data.column_names.index("action"), "action", [actions_by_frame]), path)
    write_labels(root, [dict(frame_index=1, answer="Moving"), dict(frame_index=7, done=True)])
    for ep, row in enumerate(read_rows(root, ROOT, "raw", stride=3)):
        steps = row["steps"]
        assert [s["frame_index"] for s in steps] == [0, 1, 1, 3, 6, 7]
        _, images = messages(row, root)
        for i, step in enumerate(steps):
            anchor = ep * 16 + step["frame_index"]
            assert np.asarray(images[i * 3]).mean() == pytest.approx(anchor * 7, abs=4)
            if "actions" in step:
                assert step["actions"] == list(range(anchor + 5, anchor + 10))


@pytest.mark.parametrize("fps", [None, False, 0, -10, "10", float("inf"), float("nan")])
def test_invalid_recording_rate(fps):
    with pytest.raises(ValueError, match="fps"):
        lerobot.recording_fps({"fps": fps})
