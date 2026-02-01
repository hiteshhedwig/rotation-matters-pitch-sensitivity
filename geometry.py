"""Run the synthetic pitch-bias study. Dependencies: Python 3, NumPy, Matplotlib."""
import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "geometry_results"
HALF = np.array([4.4, 1.5, 1.8]) / 2  # length (x), height (y), width (z), metres
SIGNS = np.array(list(product((-1, 1), repeat=3)))
CORNERS = SIGNS * HALF
BIASES = [-3, -2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2]
PITCH = 3
MODES = ("Physical transform", "Eq. 4, source yaw", "Eq. 4, projected target yaw")


def rotation(axis, degrees):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def box_iou(a, b, offset=None, half=HALF, half_b=None):
    """Intersect two cuboids by enumerating their bounding-plane triples."""
    offset = np.zeros(3) if offset is None else offset  # second center minus first
    if half_b is None:
        half_b = half
    planes = []
    for basis, center, extents in ((a, np.zeros(3), half), (b, offset, half_b)):
        for direction, extent in zip(basis.T, extents):
            for normal in (direction, -direction):
                plane = np.r_[normal, extent + normal @ center]
                if all(np.linalg.norm(plane - p) > 1e-9 for p in planes):
                    planes.append(plane)
    planes = np.asarray(planes)
    normals, limits = planes[:, :3], planes[:, 3]
    vertices = []
    for indices in combinations(range(len(planes)), 3):
        ids = list(indices)
        matrix = normals[ids]
        if abs(np.linalg.det(matrix)) < 1e-10:
            continue
        point = np.linalg.solve(matrix, limits[ids])
        if np.all(normals @ point <= limits + 1e-9):
            if all(np.linalg.norm(point - v) > 1e-8 for v in vertices):
                vertices.append(point)
    if len(vertices) < 4:
        return 0.
    vertices = np.array(vertices)
    interior = vertices.mean(axis=0)
    volume = 0.
    for normal, limit in zip(normals, limits):
        face = vertices[abs(vertices @ normal - limit) < 1e-8]
        if len(face) < 3:
            continue
        center = face.mean(axis=0)
        rays = face - center
        u = rays[np.argmax(np.linalg.norm(rays, axis=1))]
        angles = np.arctan2(rays @ np.cross(normal, u), rays @ u)
        ring = rays[np.argsort(angles)]
        area = (np.cross(ring, np.roll(ring, -1, axis=0)) @ normal).sum() / 2
        volume += area * (limit - normal @ interior) / 3
    return volume / (np.prod(2 * half) + np.prod(2 * half_b) - volume)


def corner_cm(a, b):
    return 100 * np.linalg.norm(CORNERS @ (a - b).T, axis=1).mean()


def check_geometry():
    identity = np.eye(3)
    q = rotation("x", 3) @ rotation("y", 27)
    delta = np.array([HALF[0], 0, 0])
    for basis in (identity, q):
        np.testing.assert_allclose(box_iou(basis, basis), 1)
        np.testing.assert_allclose(box_iou(basis, basis, basis @ delta), 1/3)
        np.testing.assert_allclose(box_iou(basis, basis, basis @ (3 * delta)), 0)
    tilt = rotation("x", 8)
    np.testing.assert_allclose(box_iou(identity, tilt, delta),
                               box_iou(q, q @ tilt, q @ delta))
    np.testing.assert_allclose(q.T @ q, identity, atol=1e-12)
    # Forward rotation homography vs projection of all eight 3D corners.
    points = CORNERS @ rotation("y", 45).T + [1, 0.5, 20]
    k = np.array([[750, 0, 600], [0, 750, 180], [0, 0, 1]])
    source = points @ k.T
    warped = source @ (k @ tilt @ np.linalg.inv(k)).T
    target = points @ tilt.T @ k.T
    np.testing.assert_allclose(warped / warped[:, 2:], target / target[:, 2:])


def study():
    rows = []
    for yaw in (0, 45, 90):
        source = rotation("y", yaw)
        truth = rotation("x", PITCH) @ source
        target_yaw = np.rad2deg(np.arctan2(-truth[2, 0], truth[0, 0]))
        for mode in MODES:
            def orientation(bias):
                pitch = rotation("x", PITCH + bias)
                if mode == MODES[0]:
                    return pitch @ source
                return rotation("y", yaw if mode == MODES[1] else target_yaw) @ pitch
            exact = orientation(0)
            for bias in BIASES:
                predicted = orientation(bias)
                radius = np.linalg.norm((CORNERS @ source.T if mode == MODES[0]
                                         else CORNERS)[:, 1:], axis=1).mean()
                expected = 200 * radius * np.sin(np.deg2rad(abs(bias)) / 2)
                np.testing.assert_allclose(corner_cm(predicted, exact), expected, atol=1e-10)
                rows.append(dict(mode=mode, yaw_deg=yaw, bias_deg=bias,
                                 physical_error_cm=corner_cm(predicted, truth),
                                 incremental_cm=corner_cm(predicted, exact),
                                 physical_iou=box_iou(predicted, truth),
                                 incremental_iou=box_iou(predicted, exact)))
    return rows


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    check_geometry()
    rows = study()
    OUT.mkdir(exist_ok=True)
    with (OUT / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, column, title in zip(axes.flat,
            ("physical_error_cm", "incremental_cm", "physical_iou", "incremental_iou"),
            ("Against physical truth", "Against exact-pitch output", "", "")):
        for yaw, mark in zip((0, 45, 90), ("o", "x", "+")):
            selected = [r for r in rows if r["mode"] == MODES[1] and r["yaw_deg"] == yaw]
            ax.plot(BIASES, [r[column] for r in selected], marker=mark, label=str(yaw) + "°")
        ax.set_title(title)
        ax.set_ylabel("Mean corner displacement (cm)" if "cm" in column else "Oriented 3D IoU")
        ax.axvline(0, color="grey", lw=0.7)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(title="Source yaw")
    for ax in axes[1]:
        ax.set_xlabel("Supplied pitch minus true pitch (degrees)")
    fig.suptitle("Equation 4 with source yaw held fixed | true pitch +3°")
    fig.text(0.5, 0.015, "Right panels: all three heading curves coincide.", ha="center")
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    fig.savefig(OUT / "pitch_bias.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
