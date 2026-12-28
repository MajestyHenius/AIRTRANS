"""Join labels to records without relying on the file order."""

import numpy as np


def check_stamp(scan, other):
    for key in ("message_time_ns", "frame"):
        if key in scan and key in other and scan[key].item() != other[key].item():
            raise ValueError(f"Mismatched {key}")


def aligned(scan, other, field):
    """Predictions cover all source IDs. A partial reference may omit unknown IDs."""
    check_stamp(scan, other)
    ids, keys, values = scan["point_id"].ravel(), other["point_id"].ravel(), other[field].ravel()
    if (not ids.size or ids.dtype.kind not in "iu" or keys.dtype.kind not in "iu"
            or len(keys) != len(values) or len(np.unique(ids)) != len(ids)
            or len(np.unique(keys)) != len(keys)):
        raise ValueError("Supply one distinct integer point ID per record")
    if not np.isin(values, [-1, 0, 1]).all():
        raise ValueError(f"{field} must use -1, 0 and 1")
    if field == "pred" and len(keys) != len(ids):
        raise ValueError("Missing prediction IDs. Keep all records and mark abstentions -1")
    if not np.can_cast(keys.dtype, ids.dtype, casting="safe"):
        if keys.size and (int(keys.min()) < np.iinfo(ids.dtype).min or
                          int(keys.max()) > np.iinfo(ids.dtype).max):
            raise ValueError("Point ID outside source range")
    keys = keys.astype(ids.dtype, copy=False)
    order = np.argsort(ids)
    pos = np.searchsorted(ids[order], keys)
    if np.any(pos >= ids.size) or not np.array_equal(ids[order[pos]], keys):
        raise ValueError("Unknown source point ID")
    result = np.full(len(ids), -1, np.int8)
    result[order[pos]] = values
    return result
