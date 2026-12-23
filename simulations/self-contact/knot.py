"""A rod that is tied into a knot, held together by contact with itself."""

from pathlib import Path

import numpy as np
from svt import Dashboard

from interactive import load_recording, make_figure, make_scene, rod_object


def build():
    rod = load_recording(Path(__file__).with_suffix(".npz"))["rod"]
    ends = np.linalg.norm(rod.position[:, :, -1] - rod.position[:, :, 0], axis=1)
    segments = np.linalg.norm(np.diff(rod.position, axis=2), axis=1)

    scene = make_scene(
        {
            "Perspective": ([2.4, 2.7, 1.6], [0.2, 0.45, 0.1]),
            "Front": ([3.4, 0.45, 0.1], [0.2, 0.45, 0.1]),
            "Close to the knot": ([0.9, 1.0, 0.7], [0, 0.6, 0]),
        }
    )
    scene.append(rod_object("rod", rod))

    dashboard = Dashboard("Knot")
    dashboard.add_text(
        "One end of a rod is led around the rod and pulled, which ties a knot that "
        "contact holds together. Lengths are in the units of the simulation."
    )
    # Recorded at 100 frames per second, of which 25 are enough to play smoothly
    dashboard.add_scene(scene, rod.times[::4], title="Rod", width=7, height=460)
    dashboard.add_plot(
        make_figure(
            rod.times,
            {"Along the rod": segments.sum(axis=1), "Between its ends": ends},
            "Length",
        ),
        title="Length of the rod",
        width=5,
        height=460,
        follow_time=True,
    )
    return dashboard
