"""Batched overlap of arbitrarily oriented cuboids by clipping their faces."""
import numpy as np

from geometry import box_iou, rotation


def clip(polygon, counts, normal, limit):
    """Clip a batch of 2D convex polygons to normal · point <= limit."""
    size, width, _ = polygon.shape
    rows = np.arange(size)[:, None]
    slots = np.arange(width)
    prev_slots = np.where(slots == 0, counts[:, None] - 1, slots - 1)
    previous = polygon[rows, prev_slots]
    distances = (polygon * normal[:, None]).sum(axis=2) - limit[:, None]
    before = distances[rows, prev_slots]
    active = slots < counts[:, None]
    inside = active & (distances <= 1e-13)
    crossing = active & ((before <= 1e-13) != inside)
    if not crossing.any() and np.array_equal(inside, active):
        return polygon, counts
    # For each directed edge, append the intersection (if any), then its
    # endpoint if inside. Convex clipping adds at most one vertex per plane.
    ends = np.cumsum(inside.astype(int) + crossing, axis=1)
    output = np.zeros((size, max(1, int(ends[:, -1].max())), 2))
    r, c = np.nonzero(inside)
    output[r, ends[r, c] - 1] = polygon[r, c]
    r, c = np.nonzero(crossing)
    ratio = (before[r, c] / (before[r, c] - distances[r, c])).clip(0, 1)
    intersection = previous[r, c] + ratio[:, None] * (polygon[r, c] - previous[r, c])
    output[r, ends[r, c] - 1 - inside[r, c]] = intersection
    return output, ends[:, -1]


def face_area(half, other_basis, axis, other_half=None, offset=None, sign=1):
    """Clip a face against a box whose basis and center are given in this box's axes."""
    if other_half is None:
        other_half = half
    free = [(axis + 1) % 3, (axis + 2) % 3]
    square = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    polygon = half[:, None, free] * square
    counts = np.full(len(half), 4)
    for plane in range(3):
        normal = other_basis[:, free, plane]
        distance = other_basis[:, axis, plane] * half[:, axis] * sign
        if offset is not None:
            distance -= (offset * other_basis[:, :, plane]).sum(axis=1)
        extent = other_half[:, plane]
        polygon, counts = clip(polygon, counts, normal, extent - distance)
        polygon, counts = clip(polygon, counts, -normal, extent + distance)
    # Replacing unused slots by the first vertex closes each polygon.
    padded = np.arange(polygon.shape[1]) >= counts[:, None]
    polygon = np.where(padded[..., None], polygon[:, :1], polygon)
    x, y = polygon[:, :, 0], polygon[:, :, 1]
    return (x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(axis=1) / 2


def centered_iou(half, a, b):
    """Inputs have shape (N, 3) for half-extents and (N, 3, 3) for local-to-world bases."""
    relative = a.transpose(0, 2, 1) @ b
    # Opposite faces have equal area. Each face contributes a pyramid to the volume.
    volume = np.zeros(len(half))
    for axis in range(3):
        extent = half[:, axis]
        area_a = face_area(half, relative, axis)
        area_b = face_area(half, relative.transpose(0, 2, 1), axis)
        # When planes coincide, count their shared face only once.
        directions = np.abs(relative[:, None, :, axis])
        same_axis = np.max(np.abs(directions - np.eye(3)), axis=2) < 1e-13
        shared = (same_axis & (abs(half - extent[:, None]) < 1e-13)).any(axis=1)
        volume += (area_a + np.where(shared, 0., area_b)) * extent * (2 / 3)
    iou = volume / (2 * np.prod(2 * half, axis=1) - volume)
    if not np.all((iou >= -1e-8) & (iou <= 1 + 1e-8)):
        raise ArithmeticError("Invalid cuboid overlap")
    return iou.clip(0, 1)


def oriented_iou(half_a, basis_a, half_b, basis_b, delta):
    """One IoU per pair. Delta is center B minus center A in world coordinates."""
    relative = basis_a.transpose(0, 2, 1) @ basis_b
    in_a = (delta[:, None] @ basis_a)[:, 0]
    in_b = (-delta[:, None] @ basis_b)[:, 0]
    # Sum signed pyramid volumes from the center of A. A face of B on
    # the far side of the origin from its outward normal subtracts volume.
    volume = np.zeros(len(delta))
    for axis in range(3):
        for sign in (-1, 1):
            area_a = face_area(half_a, relative, axis, half_b, in_a, sign)
            area_b = face_area(half_b, relative.transpose(0, 2, 1), axis, half_a, in_b, sign)
            height_b = half_b[:, axis] - sign * in_b[:, axis]
            # Count coincident faces with equal outward normals once.
            aligned = np.linalg.norm(np.cross(relative[:, None, :, axis], np.eye(3)), axis=2) < 1e-12
            shared = (aligned & (abs(height_b[:, None] - half_a) < 1e-12)).any(axis=1)
            volume += (area_a * half_a[:, axis] + np.where(shared, 0., area_b * height_b)) / 3
    total = np.prod(2 * half_a, axis=1) + np.prod(2 * half_b, axis=1)
    iou = volume / (total - volume)
    if not np.all((iou >= -1e-8) & (iou <= 1 + 1e-8)):
        raise ArithmeticError("Invalid oriented box overlap")
    return iou.clip(0, 1)


def cross_check():
    """Compare clipped faces to independent plane-triple intersections."""
    rng = np.random.RandomState(2027)
    cases = [(0, 0), (90, 0), (0, 1), (180, 3), (0, 90), (45, 3)]
    cases.extend(rng.uniform(-180, 180, size=(24, 2)))
    half = rng.uniform(.5, 2.5, size=(len(cases), 3))
    a = np.array([rotation("x", pitch) @ rotation("y", yaw) for yaw, pitch in cases])
    b = np.array([rotation("y", yaw) @ rotation("x", pitch) for yaw, pitch in cases])
    reference = [box_iou(x, y, half=h) for x, y, h in zip(a, b, half)]
    np.testing.assert_allclose(centered_iou(half, a, b), reference, rtol=0, atol=1e-8)
