"""A coiled muscle that is stretched without being activated."""

from ._coil import coil_dashboard


def build():
    return coil_dashboard(
        "Monocoil Passive",
        "A muscle made of one coiled fiber, stretched without activation. "
        "Lengths are in the units of the simulation.",
        "passive.npz",
    )
