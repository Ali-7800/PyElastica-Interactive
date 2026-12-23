"""PyElastica's KnotCase example: a controller ties a rod into an overhand knot.

Recorded with _record_knot.py.
"""

from pathlib import Path

import numpy as np
from svt import Dashboard

from interactive import (
    load_curves,
    load_recording,
    make_figure,
    make_scene,
    rod_object,
)


def build():
    recording = Path(__file__).with_suffix(".npz")
    rod = load_recording(recording)["rod"]
    curves = load_curves(recording)
    ends = np.linalg.norm(rod.position[:, :, -1] - rod.position[:, :, 0], axis=1)
    segments = np.linalg.norm(np.diff(rod.position, axis=2), axis=1)

    scene = make_scene(
        {
            "Perspective": ([1.6, -1.3, 0.5], [0.6, 0, 0]),
            "Front": ([0.6, -1.6, 0], [0.6, 0, 0]),
            "Close to the knot": ([0.95, -0.6, 0.3], [0.6, 0, -0.03]),
        }
    )
    scene.append(rod_object("rod", rod))

    dashboard = Dashboard("Knot")
    dashboard.add_text(
        "A controller leads one end of a soft rod around the rod, through the loop "
        "and back, which ties an overhand knot. Contact of the rod with itself holds "
        "the knot together. This is the "
        "[KnotCase example](https://github.com/GazzolaLab/PyElastica/tree/master/examples/KnotCase) "
        "of PyElastica."
    )
    dashboard.add_scene(scene, rod.times, title="Rod", width=7, height=460)
    dashboard.add_plot(
        make_figure(
            rod.times,
            {name.capitalize(): curves[name] for name in ("twist", "writhe", "link")},
            "Turns",
        ),
        title="Topology of the knot",
        width=5,
        height=460,
        follow_time=True,
    )
    dashboard.add_text(
        "**Twist** is how much the rod turns about its own centerline, **writhe** is "
        "how much the centerline coils around itself, and **link** is their sum. "
        "Writhe and link are computed with both ends of the rod extended straight by "
        "its rest length, 1.2 m. Link and writhe drop by about 2 near 2.6 s, when the "
        "line extended from the moving end crosses the rod. From then on it is knotted."
    )
    dashboard.add_plot(
        make_figure(
            rod.times,
            {"Along the rod": segments.sum(axis=1), "Between its ends": ends},
            "Length (m)",
        ),
        title="Length of the rod",
        width=12,
        height=300,
        follow_time=True,
    )
    return dashboard
