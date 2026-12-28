"""Extract one native sweep from a reader-supplied ROS1 bag."""

import argparse
from itertools import islice
from pathlib import Path

import numpy as np


TOPICS = {"ntu": "/os1_cloud_node2/points", "graco": "/velodyne/points"}


def decode(msg, layout):
    """Preserve PointCloud2 record order, including missing returns."""
    h, w = msg.height, msg.width
    if msg.is_bigendian or w <= 0 or msg.row_step != w * msg.point_step:
        raise ValueError("Expected little-endian records without row padding")
    if len(msg.data) != h * msg.row_step:
        raise ValueError("PointCloud2 byte count mismatch")
    fields = {f.name: f for f in msg.fields}

    def field(name, code, dtype):
        f = fields.get(name)
        if f is None or (f.datatype, f.count) != (code, 1):
            raise ValueError(f"Missing or incompatible PointCloud2 field: {name}")
        if f.offset < 0 or f.offset + np.dtype(dtype).itemsize > msg.point_step:
            raise ValueError(f"Field outside record: {name}")
        return np.ndarray((h * w,), dtype=dtype, buffer=msg.data,
                          offset=f.offset, strides=(msg.point_step,)).copy()

    xyz = np.stack([field(k, 7, "<f4") for k in "xyz"], axis=1)
    out = dict(xyz=xyz, point_id=np.arange(h * w, dtype=np.int64))
    if layout == "ntu":
        if h != 16 or w not in (1024, 2048):
            raise ValueError("Expected the organized ground-facing OS1-16 stream")
        ring = field("ring", 2, "u1").reshape(h, w)
        if not np.all(ring == np.arange(h)[:, None]):
            raise ValueError("Ring IDs disagree with native row order")
        out["R"] = np.linalg.norm(xyz, axis=1).reshape(h, w)
    elif layout == "graco":
        if h != 1:
            raise ValueError("Expected original unorganized GRACO firing records")
        out.update(ring=field("ring", 4, "<u2"), time=field("time", 7, "<f4"))
    else:
        raise ValueError(f"Unknown layout: {layout}")
    return out


def extract(bag, layout, frame, topic=None):
    from rosbags.highlevel import AnyReader

    topic = topic or TOPICS[layout]
    with AnyReader([Path(bag)]) as reader:
        connections = [c for c in reader.connections if c.topic == topic]
        if not connections or any(c.msgtype != "sensor_msgs/msg/PointCloud2" for c in connections):
            raise ValueError(f"Expected a PointCloud2 stream on {topic}")
        count = sum(c.msgcount for c in connections)
        if frame is None:
            frame = count // 2
        if not 0 <= frame < count:
            raise ValueError(f"{topic} has {count} sweeps. Choose an index from 0 to {count-1}")
        # For a single indexed ROS1 connection, seek to the requested record.
        # Include ties in bag order if multiple sweeps share a timestamp.
        if len(connections) == 1 and not reader.is2:
            index = reader.readers[0].indexes[connections[0].id]
            t = index[frame].time
            first = frame
            while first and index[first - 1].time == t:
                first -= 1
            stream = reader.messages(connections=connections, start=t, stop=t + 1)
            conn, stamp, raw = next(islice(stream, frame - first, None))
        else:
            stream = reader.messages(connections=connections)
            conn, stamp, raw = next(islice(stream, frame, None))
        sample = decode(reader.deserialize(raw, conn.msgtype), layout)
        sample.update(frame=frame, message_time_ns=stamp)
        if layout == "graco":
            sample["fraction"] = (stamp - reader.start_time) / (reader.end_time - reader.start_time)
        return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=TOPICS)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path)
    index = parser.add_mutually_exclusive_group(required=True)
    index.add_argument("--frame", type=int, help="Zero-based index on the selected topic")
    index.add_argument("--middle", action="store_true", help="Read index N // 2 on the selected topic")
    parser.add_argument("--topic", help="Override the default topic for the same message layout")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz" or args.output.exists():
        parser.error("Choose an unused output .npz path")
    try:
        sample = extract(args.bag, args.layout, args.frame, args.topic)
    except ImportError as exc:
        parser.error(f"Bag extraction requires rosbags. Install requirements-bag.txt. {exc}")
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, **sample)
    print(f"{args.output} | frame {sample['frame']} | {len(sample['point_id'])} source records")
    if "fraction" in sample:
        print(f"Mask seed fraction: {sample['fraction']}")


if __name__ == "__main__":
    main()
