"""Figure 3 of the paper: four courts with two kinds of friction, and five policies.

Recorded with _record.py, each court in a file of its own.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
from svt import Dashboard

from interactive import load_recording, make_scene, rod_object
from simulations.snake._scene import (
    ANISOTROPIC_GROUND,
    ISOTROPIC_GROUND,
    LENGTH,
    PAPER,
    disk,
    flat_mesh,
    grid_lines,
    legend,
    path_object,
    rectangle,
    rgb,
    target_object,
)

HALF = 6 * LENGTH  # the paper's courts reach 5 lengths, but snakes can leave them
THICKER = 2  # snakes are drawn this much thicker, to see them in a whole court
COURTS = ("I", "II", "III", "IV")
TARGETS = {"I": (-5, -1.25), "II": (-5, -1.25), "III": (-1.25, -5), "IV": (-5, -1.25)}
POLICIES = {
    "switch": ("Policy switch", "#4a5fc1"),
    "court_I": ("Learned on court I", "#c8323c"),
    "court_II": ("Learned on court II", "#e08a1e"),
    "court_III": ("Learned on court III", "#1a9988"),
    "court_IV": ("Learned on court IV", "#9c4fb0"),
}


def make_ground(court):
    """Return the ground of a court. The pattern lies just above the rest."""
    outside, inside = ISOTROPIC_GROUND, ANISOTROPIC_GROUND
    if court in ("II", "IV"):
        outside, inside = inside, outside
    patterns = {
        "I": [disk(3 * LENGTH, 0.001)],
        "II": [disk(3 * LENGTH, 0.001)],
        "III": [rectangle(-HALF, HALF, -3 * LENGTH, 3 * LENGTH, 0.001)],
        "IV": [
            rectangle(x * LENGTH, (x + 2) * LENGTH, -HALF, HALF, 0.001) for x in (-3, 1)
        ],
    }[court]
    ground = [flat_mesh("ground", rectangle(-HALF, HALF, -HALF, HALF), outside)]
    for i, corners in enumerate(patterns):
        ground.append(flat_mesh(f"pattern_{i}", corners, inside))
    return ground + grid_lines(HALF)


def make_court(court, rods):
    target = LENGTH * np.array(TARGETS[court])
    scene = make_scene(
        {
            "Top": ([0, -0.01, 14.8], [0, 0, 0]),
            "Perspective": ([-7.6, -8.6, 7.6], [-0.9, -0.9, 0]),
        },
        light=(4, -6, 20),
    )
    for mesh in make_ground(court):
        scene.append(mesh)
    scene.append(target_object([*target, 0.07], radius=0.07))
    for name, (_, color) in POLICIES.items():
        scene.append(path_object(f"path_{name}", rods[name], rgb(color), 0.008))
        snake = replace(rods[name], radius=THICKER * rods[name].radius)
        scene.append(rod_object(name, snake, rgb(color)))
    return scene


def build():
    recordings = {
        court: load_recording(Path(__file__).with_name(f"court_{court}.npz"))
        for court in COURTS
    }
    times = max(
        (rods["switch"].times for rods in recordings.values()), key=lambda t: t[-1]
    )
    dashboard = Dashboard("Heterogeneous Surfaces")
    dashboard.add_text(TEXT)
    dashboard.add_component(legend(dict(POLICIES.values())))
    dashboard.add_component(
        legend(
            {
                "Anisotropic friction": "#cdd0d6",
                "Isotropic friction": "#e6dc9a",
            }
        )
    )
    for court, rods in recordings.items():
        dashboard.add_scene(
            make_court(court, rods), times, title=f"Court {court}", height=620
        )
    return dashboard


TEXT = (
    "Each court has regions with anisotropic and with isotropic friction. In every "
    "court, five snakes start at the center and head for the black target. The first "
    "one switches between the two policies that were learned on homogeneous surfaces: "
    "it uses the isotropic one while H₁, the lateral force that it senses, is below "
    "0.375 N. The other four follow a policy that was learned from scratch on one of "
    "the courts, so one of them is on its own court, and three are not."
    "\n\nThe policy switch reaches the target in every court. The policies that were "
    "learned from scratch reach it in some courts only."
    "\n\nEach snake stops once its head is within 0.3 snake lengths of the target, or "
    "after 80 s. The snakes are separate simulations, shown together. Play one court "
    "and the others follow. The grid lines are one snake length (0.8 m) apart, and the "
    "snakes are drawn twice as thick as they are."
    f"\n\nThis is the case of Figure 3 in {PAPER}."
)
