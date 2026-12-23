"""A coiled muscle that contracts when it is activated."""

from ._coil import coil_dashboard


def build():
    return coil_dashboard(
        "Monocoil Active",
        "A muscle made of one coiled fiber, which contracts when it is activated. "
        "Lengths are in the units of the simulation.",
        "active.npz",
    )
