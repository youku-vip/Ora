"""Resolve episode image references lazily, only through the requested decision."""

from collections import defaultdict
from io import BytesIO

from PIL import Image
from pydantic import BaseModel, ConfigDict, NonNegativeFloat, NonNegativeInt, PositiveFloat


class VideoFrame(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    path: str
    seconds: NonNegativeFloat
    fps: PositiveFloat


class EmbeddedFrame(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    path: str
    column: str
    row: NonNegativeInt


def _video_frames(path, requests):
    import av

    # A shared file may contain many episodes. Seek to the keyframe preceding
    # the first requested timestamp and decode the prefix in presentation order.
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(requests[0][1]["seconds"] / stream.time_base), stream=stream)
        frames = container.decode(stream)
        previous = image = None
        for index, ref in requests:
            if image is not None and ref["seconds"] == previous:
                yield index, image.copy()
                continue
            target = ref["seconds"]
            tolerance = 0.49 / ref["fps"]
            for frame in frames:
                if frame.time is None or frame.time < target - tolerance:
                    continue
                if frame.time > target + tolerance:
                    raise ValueError(f"{path}: missing video frame at {target}s")
                image = frame.to_image().convert("RGB")
                previous = target
                yield index, image
                break
            else:
                raise ValueError(f"{path}: video ends before {target}s")


def _embedded_frames(path, requests):
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(path, memory_map=True)
    groups = defaultdict(list)
    start = 0
    for group in range(parquet.num_row_groups):
        end = start + parquet.metadata.row_group(group).num_rows
        for index, ref in requests:
            if start <= ref["row"] < end:
                groups[group].append((index, ref["column"], ref["row"] - start))
        start = end
    for group, items in groups.items():
        block = parquet.read_row_group(group, columns=sorted({key for _, key, _ in items}))
        for index, key, offset in items:
            value = block[key][offset].as_py()
            data = value.get("bytes") if isinstance(value, dict) else value
            if not data:
                raise ValueError(f"{path}: expected embedded image bytes for {key}")
            with Image.open(BytesIO(data)) as image:
                yield index, image.convert("RGB")


def load_images(root, refs):
    images = [None] * len(refs)
    batches = defaultdict(list)
    for index, ref in enumerate(refs):
        if isinstance(ref, str):
            with Image.open(root / ref) as image:
                images[index] = image.convert("RGB")
        else:
            batches[root / ref["path"]].append((index, ref))
    for path, requests in batches.items():
        decode = _video_frames if "seconds" in requests[0][1] else _embedded_frames
        for index, image in decode(path, requests):
            images[index] = image
    if any(image is None for image in images):
        raise ValueError("Missing image in LeRobot shard")
    return images
