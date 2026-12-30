"""Interfaces, thin films and refractive index data."""

from __future__ import annotations

import math

import numpy as np

import optiland.backend as be
from optiland.materials import IdealMaterial, Material
from optiland.thin_film import ThinFilmStack

from . import references as ref
from .case import case

AREA = "Thin films and glass"
ROUND_OFF = "float64 round-off"


def _reflectance(layers, substrate, angles=(0.0,), polarization="u") -> np.ndarray:
    stack = ThinFilmStack(
        IdealMaterial(n=1.0), IdealMaterial(n=substrate), reference_wl_um=0.55
    )
    for n in layers:
        stack.add_layer_qwot(IdealMaterial(n=n))
    result = stack.compute_rtRTA(0.55, be.array(list(angles)), polarization)
    # A lossless stack must also conserve energy.
    total = be.to_numpy(result["R"]) + be.to_numpy(result["T"])
    np.testing.assert_allclose(total, 1.0, atol=1e-12)
    return be.to_numpy(result["R"]).ravel()


@case(
    area=AREA,
    kind="exact",
    quantity="Bare glass at 0° to 85°, and at Brewster's angle: s and p reflectance",
    source="Fresnel equations; Born & Wolf, *Principles of Optics*",
    tolerance=1e-13,
    why=ROUND_OFF,
    unit="",
)
def fresnel_reflectance():
    n = 1.52
    angles = [0.0, 0.5, 1.0, math.radians(85), math.atan(n)]
    actual = [_reflectance([], n, angles, pol) for pol in "sp"]
    expected = np.transpose([ref.fresnel_reflectance(1.0, n, a) for a in angles])
    expected[1, -1] = 0.0  # Brewster: exactly no p reflection
    return actual, expected


@case(
    area=AREA,
    kind="exact",
    quantity="Quarter-wave coating, and a 17-layer quarter-wave mirror: reflectance",
    source="Admittance transformer Y → n²/Y; Macleod, *Thin-Film Optical Filters*",
    tolerance=1e-12,
    why=ROUND_OFF,
    unit="",
)
def quarter_wave_reflectance():
    designs = [(1.52, [1.38]), (1.52, [2.35, 1.46] * 8 + [2.35])]
    actual = [_reflectance(layers, ns)[0] for ns, layers in designs]
    return actual, [ref.quarter_wave_stack(ns, layers) for ns, layers in designs]


@case(
    area=AREA,
    kind="published",
    quantity="Schott N-BK7: n at the d, e, F and C lines",
    source="`SCHOTT N-BK7 data sheet <https://media.schott.com/api/public/content/"
    "41e799d0bf874807a0bb8e702fbb75b5>`__, 2023",
    tolerance=6e-6,
    why="five printed decimals",
    unit="",
)
def n_bk7_index():
    glass = Material("N-BK7", reference="schott")
    lines = {
        0.5875618: 1.51680,
        0.546074: 1.51872,
        0.4861327: 1.52238,
        0.6562725: 1.51432,
    }
    actual = [float(np.ravel(be.to_numpy(glass.n(w)))[0]) for w in lines]
    return actual, list(lines.values())
