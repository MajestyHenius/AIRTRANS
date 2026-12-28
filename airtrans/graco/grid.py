"""One GRACO VLP-16 sweep, in original firing order and sensor coordinates."""

import numpy as np


def organize(raw):
    """Restore native firing columns without moving or deleting any return."""
    xyz, ring, time, ids = (np.asarray(raw[k]) for k in ("xyz", "ring", "time", "point_id"))
    n = len(ids)
    if (not n or xyz.shape != (n, 3) or ring.shape != (n,)
            or time.shape != (n,) or ids.shape != (n,)):
        raise ValueError("Expected xyz[N,3], ring[N], time[N] and point_id[N]")
    if xyz.dtype.kind != "f" or not np.isfinite(xyz).all() or not np.isfinite(time).all():
        raise ValueError("Expected finite floating-point xyz and finite firing times")
    if ring.dtype.kind not in "iu" or np.any(ring < 0) or np.any(ring > 15):
        raise ValueError("Expected native GRACO firing IDs in [0, 15]")
    if ids.dtype.kind not in "iu" or ids.max() > np.iinfo(np.int64).max or np.any(ids < 0):
        raise ValueError("Expected nonnegative point IDs representable as int64")

    # GRACO VLP-16 alternates lower and upper banks. Recover cycle boundaries
    # from the laser firing order, independent of the apparent point density.
    laser = ring.astype(np.int64)
    ring = np.where(laser % 2 == 0, laser // 2, 8 + laser // 2)
    col = np.cumsum(np.r_[True, np.diff(laser) < 0]) - 1
    width = 64 * ((int(col[-1]) + 64) // 64)
    slots = ring * width + col
    if len(np.unique(slots)) != n or len(np.unique(ids)) != n:
        raise ValueError("Duplicate firing slots or point IDs")

    # Physical bearings provide an independent check on packet ordering.
    ranges = np.linalg.norm(xyz, axis=1)
    seen = ranges > 1
    bearing = np.arctan2(xyz[seen, 1], xyz[seen, 0]) + np.deg2rad(0.2) * laser[seen] / 24
    occupied = np.unique(col[seen])
    if len(occupied) > 100:
        mean = np.zeros(width, dtype=complex)
        np.add.at(mean, col[seen], np.exp(1j * bearing))
        delta = np.diff(np.angle(mean[occupied]))
        expected = -np.deg2rad(0.2) * np.diff(occupied)
        delta += 2 * np.pi * np.rint((expected - delta) / (2 * np.pi))
        if np.any(delta >= 0):
            raise ValueError("Unexpected GRACO scan direction or packet order")

    flat = np.full((16 * width, 3), np.nan, dtype=xyz.dtype)
    flat[slots] = xyz
    grid_ids = np.full(16 * width, -1, dtype=np.int64)
    grid_ids[slots] = ids
    return dict(R=np.linalg.norm(flat, axis=1).reshape(16, width),
                xyz=flat, source_point_id=grid_ids, raw_to_slot=slots)


def unpack(grid):
    """Reject incomplete mappings or inconsistent range and XYZ inputs."""
    r, xyz, ids, slots = (np.asarray(grid[k]) for k in
                          ("R", "xyz", "source_point_id", "raw_to_slot"))
    if r.ndim != 2 or r.shape[0] != 16 or not r.shape[1] or r.shape[1] % 64:
        raise ValueError("Expected R[16,W] with W padded to a multiple of 64")
    if xyz.shape not in {(r.size, 3), r.shape + (3,)} or ids.shape != (r.size,):
        raise ValueError("XYZ and source_point_id must match the native grid")
    if (slots.ndim != 1 or ids.dtype.kind != "i" or slots.dtype.kind not in "iu"
            or np.any(slots < 0) or np.any(slots >= r.size)
            or len(np.unique(slots)) != len(slots)):
        raise ValueError("Invalid raw-to-cell mapping")
    present = np.zeros(r.size, bool)
    present[slots] = True
    if (np.any(ids[~present] != -1) or np.any(ids[slots] < 0)
            or len(np.unique(ids[slots])) != len(slots)):
        raise ValueError("Expected exactly one nonnegative ID for each source record")
    xyz = xyz.reshape(*r.shape, 3)
    lengths = np.linalg.norm(xyz, axis=2)
    if (not np.isfinite(r.ravel()[slots]).all() or np.any(r.ravel()[slots] < 0)
            or np.isfinite(r.ravel()[~present]).any()
            or not np.allclose(r, lengths, equal_nan=True)):
        raise ValueError("R must match the sensor-frame XYZ norms, with NaN padding")
    return r, xyz, ids[slots], slots
