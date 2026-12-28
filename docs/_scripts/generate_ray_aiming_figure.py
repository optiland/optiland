"""Draw where rays land on the stop with paraxial and with robust ray aiming.

Writes ``docs/images/ray_aiming_stop.png``, used by ``docs/ray_aiming.rst``.

Run from the repository root:

    python docs/_scripts/generate_ray_aiming_figure.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import optiland.backend as be
from optiland.distribution import HexagonalDistribution
from optiland.samples.objectives import WideAngle100FOV

OUTPUT = Path(__file__).resolve().parents[1] / "images" / "ray_aiming_stop.png"


def main() -> None:
    """Trace the full field in both modes and save the figure."""
    lens = WideAngle100FOV()
    stop = lens.surfaces.stop_index
    wavelength = lens.primary_wavelength
    pupil = HexagonalDistribution()
    pupil.generate_points(num_rings=6)

    lens.ray_tracer.set_aiming("robust")
    lens.trace_generic(0.0, 1.0, 0.0, 1.0, wavelength)
    # With robust aiming the marginal ray of the pupil lands on the stop rim.
    radius = abs(float(be.to_numpy(lens.surfaces.y[stop])[0]))

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 4.8), sharex=True, sharey=True)
    for ax, mode in zip(axes, ("paraxial", "robust"), strict=True):
        lens.ray_tracer.set_aiming(mode)
        lens.trace_generic(0.0, 1.0, pupil.x, pupil.y, wavelength)
        x = be.to_numpy(lens.surfaces.x[stop]) / radius
        y = be.to_numpy(lens.surfaces.y[stop]) / radius
        worst = max((x**2 + y**2) ** 0.5)
        ax.add_patch(plt.Circle((0, 0), 1.0, fill=False, color="black"))
        ax.scatter(x, y, s=12, color="tab:blue")
        ax.set_title(f"{mode}\nfarthest ray: {worst:.2f} radii")
        ax.set_xlabel("x / stop radius")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        print(f"{mode}: {x.size} rays, farthest at {worst:.2f} radii")
    axes[0].set_ylabel("y / stop radius")
    fig.tight_layout()
    fig.savefig(OUTPUT, dpi=150)


if __name__ == "__main__":
    main()
