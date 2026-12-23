"""The dashboard that the coiled muscle simulations share."""

from pathlib import Path

import numpy as np
from svt import Dashboard

from interactive import load_recording, make_figure, make_scene, rod_object


def coil_dashboard(title, text, recording):
    coil = load_recording(Path(__file__).with_name(recording))["coil"]
    x, y, z = np.moveaxis(coil.position, 1, 0)
    # The ends of the muscle bend toward its axis, so they are left out
    middle = slice(x.shape[1] // 8, -x.shape[1] // 8)
    coil_radius = np.hypot(x, y)[:, middle].mean(axis=1)

    scene = make_scene(
        {
            "Perspective": ([5.2, 5.2, 2.8], [0, 0, 1.2]),
            "Side": ([7.5, 0, 1.2], [0, 0, 1.2]),
            "Top": ([1.2, 0, 4.5], [0, 0, 1.2]),
        }
    )
    scene.append(rod_object("coil", coil, step=3))

    dashboard = Dashboard(title)
    dashboard.add_text(text)
    dashboard.add_scene(scene, coil.times, title="Muscle", width=12, height=560)
    dashboard.add_plot(
        make_figure(coil.times, {"Length": z[:, -1] - z[:, 0]}, "Length"),
        title="Length from end to end",
        height=300,
        follow_time=True,
    )
    dashboard.add_plot(
        make_figure(coil.times, {"Coil radius": coil_radius}, "Radius"),
        title="Mean radius of the coil",
        height=300,
        follow_time=True,
    )
    return dashboard
