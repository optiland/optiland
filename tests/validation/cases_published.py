"""Numbers printed in the literature or by commercial design tools.

    These constants must NEVER be regenerated from Optiland.

If one stops matching, find out why. The OpticStudio and CODE V values were
reported in https://github.com/optiland/optiland/issues/710 by people who hold a
licence. They are copied from the tool's column of each report.
"""

from __future__ import annotations

import numpy as np

import optiland.backend as be
from optiland.mtf import FFTMTF
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland.samples.simple import SingletStopSurf2
from optiland.samples.telescopes import HubbleTelescope
from tests.test_cross_tool_validation import HUBBLE_RAYS

from .case import case
from .systems import build, trace

ISSUE = "`#710 <https://github.com/optiland/optiland/issues/710>`__"

# ---------------------------------------------------------------------------
# MIL-HDBK-141 (1962), section 5. Lengths have no unit in the handbook.
# K, L, M there are n times the direction cosines along X, Y, Z. The largest
# residual, 2.6e-8, is the handbook's: the 50-digit trace in references.py
# differs from Table 5.2 by the same amount, and from Optiland by 4e-16.
# ---------------------------------------------------------------------------

HANDBOOK = (
    "MIL-HDBK-141, *Optical Design* (US Department of Defense, 1962), {} "
    "(`scan <https://wp.optics.arizona.edu/jgreivenkamp/mil-hdbk-141>`__)"
)
HANDBOOK_START = (1.48, 0.0, 2.2)  # the object plane is 2.2 behind surface 1
HANDBOOK_DIRECTION = (0.0, 0.17360000, 0.98481625)
# Surface 2: X, Y, Z (from its vertex)
TABLE_5_2_POSITION = (1.43679417, -0.29386784, -0.01585220)
TABLE_5_2_DIRECTION = (-0.25700617, 0.23138586, 0.93830084)
TABLE_5_3_POSITION = (1.44043943, -0.29645624, -0.01594078)


def _handbook_ray(**first_surface) -> np.ndarray:
    optic = build(
        [
            {
                "radius": 1 / 0.25284872,
                "thickness": 0.6,
                "material": 1.62,
                **first_surface,
            },
            {"radius": 1 / -0.01473947, "thickness": 0.0},
        ]
    )
    # The image plane touches surface 2, so step back along the ray to it.
    trace(optic, HANDBOOK_START, HANDBOOK_DIRECTION)
    surface = optic.surfaces[2]
    fields = (surface.x, surface.y, surface.z, surface.L, surface.M, surface.N)
    ray = np.array([np.ravel(be.to_numpy(v))[0] for v in fields])
    ray[2] -= 0.6
    return ray


@case(
    area="Published ray traces",
    kind="published",
    quantity="Skew ray through a biconvex lens with a virtual object",
    source=HANDBOOK.format("Table 5.2"),
    tolerance=3e-8,
    why="rounding of the printed hand calculation",
    unit="",
)
def handbook_spherical_ray():
    return _handbook_ray(), TABLE_5_2_POSITION + TABLE_5_2_DIRECTION


@case(
    area="Published ray traces",
    kind="published",
    quantity="The same ray with 4th, 6th and 8th order terms on the first surface",
    source=HANDBOOK.format("Tables 5.3 and 5.4"),
    tolerance=3e-8,
    why="rounding of the printed hand calculation",
    unit="",
)
def handbook_aspheric_ray():
    ray = _handbook_ray(
        surface_type="even_asphere", coefficients=[0.0, -0.005, 0.00001, -0.0000005]
    )
    return ray[:3], TABLE_5_3_POSITION


# ---------------------------------------------------------------------------
# Commercial tools. (Hx, Hy, Px, Py) -> (x, y, L, M) at the image.
# ---------------------------------------------------------------------------

PUPILS = [
    (0.0, 0.0, 0.0, 1.0),
    (0.0, 0.0, 0.0, 0.7),
    (0.0, 1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 1.0),
    (0.0, 1.0, 0.0, -1.0),
    (0.0, 0.7, 0.7, 0.0),
]
SINGLET_RAYS = [
    (0.0, 1.4653721333e-01, 0.0, -0.1245945088),
    (0.0, 1.5017239660e-01, 0.0, -0.0866960876),
    (0.0, 8.6759605582, 0.0, 0.0931570448),
    (0.0, 8.6511552393, 0.0, -0.0339890298),
    (0.0, 8.6923658420, 0.0, 0.2154188845),
    (1.2500311767e-01, 6.0625712414, -0.0867725678, 0.0648771586),
]
COOKE_RAYS = [
    (0.0, -4.1956770813e-03, 0.0, -0.1004379746),
    (0.0, 4.0774404171e-03, 0.0, -0.0701907261),
    (0.0, 18.136025933, 0.0, 0.3253286152),
    (0.0, 18.158527780, 0.0, 0.2417469713),
    (0.0, 18.118974523, 0.0, 0.4075716963),
    (-1.2772480450e-02, 12.420010551, -0.0684146041, 0.2335858302),
]
DOUBLE_GAUSS_RAYS = [
    (0.0, -0.018003289, 0.0, -0.100148243),
    (0.0, -0.006469740, 0.0, -0.070053570),
    (0.0, 24.669769254, 0.0, 0.198075144),
    (0.0, 24.623905450, 0.0, 0.102966617),
    (0.0, 24.713715770, 0.0, 0.292811109),
    (-0.024622880, 17.191430724, -0.069514854, 0.144119690),
]


def _commercial_rays(sample, expected, pupils=PUPILS):
    optic = sample()
    actual = []
    for pupil in pupils:
        rays = optic.trace_generic(*pupil, wavelength=optic.primary_wavelength)
        actual.append([np.ravel(be.to_numpy(getattr(rays, a)))[0] for a in "xyLM"])
    return actual, expected


def _register_rays(name, label, sample, expected, tool, tolerance, why, pupils=PUPILS):
    def evaluate():
        return _commercial_rays(sample, expected, pupils)

    evaluate.__name__ = name
    case(
        area="Commercial tools",
        kind="commercial",
        quantity=f"{label}: six real rays at the image",
        source=f"{tool}, {ISSUE}",
        tolerance=tolerance,
        why=why,
        unit="mm",
    )(evaluate)


_register_rays(
    "opticstudio_singlet_rays",
    "Singlet",
    SingletStopSurf2,
    SINGLET_RAYS,
    "OpticStudio 2025 R2.02 (@DaveReed7983)",
    1e-10,
    "last printed digit",
)
_register_rays(
    "opticstudio_cooke_rays",
    "Cooke triplet",
    CookeTriplet,
    COOKE_RAYS,
    "OpticStudio 2026 R1.00 (@BHelber)",
    1e-9,
    "last printed digit",
)
_register_rays(
    "opticstudio_double_gauss_rays",
    "Double Gauss",
    DoubleGauss,
    DOUBLE_GAUSS_RAYS,
    "OpticStudio 2023 R1.02 (@RayPragma)",
    1e-9,
    "last printed digit",
)
_register_rays(
    "opticstudio_hubble_rays",
    "Hubble",
    HubbleTelescope,
    [values for _, values in HUBBLE_RAYS],
    "OpticStudio 2023 R1.02 (@RayPragma)",
    1e-9,
    "last printed digit",
    [pupil for pupil, _ in HUBBLE_RAYS],
)

# CODE V 2025.03: f2, EPD, EPL, XPD, XPL, FNO, F2, invariant; then S1 to S5.
CODEV = {
    "singlet": (
        SingletStopSurf2,
        [101.501826, 25.0, 6.318809, 23.397108, -92.738346, 4.060073, 2.255622]
        + [-1.093608, -0.032605, -0.000439, -0.011425, -0.006920, 0.001654],
    ),
    "double_gauss": (
        DoubleGauss,
        [100.003748, 20.000750, 57.912, 22.928885, -114.644417, 5.0, 0.000010]
        + [-2.493373, -0.003929, 0.000395, 0.003424, -0.016265, -0.046484],
    ),
    "hubble": (
        HubbleTelescope,
        [57600.080998, 2400.0, 4910.010160, 289.932110, -6958.363552, 24.000034]
        + [0.016864, -3.1416, -0.000003, 0.000337, -0.001452, -0.012841, 0.000760],
    ),
}
FIRST_ORDER = ("f2", "EPD", "EPL", "XPD", "XPL", "FNO", "F2", "invariant")


def _register_codev(key, sample, expected):
    def evaluate():
        optic = sample()
        actual = [
            np.ravel(be.to_numpy(getattr(optic.paraxial, name)()))[-1]
            for name in FIRST_ORDER
        ]
        return [*actual, *be.to_numpy(optic.aberrations.seidels())], expected

    evaluate.__name__ = f"codev_{key}_first_and_third_order"
    case(
        area="Commercial tools",
        kind="commercial",
        quantity=f"{key.replace('_', ' ').capitalize()}: eight first-order "
        "properties and S1 to S5",
        source=f"CODE V 2025.03, {ISSUE}",
        tolerance=1e-6,
        why="last printed digit",
        unit="mm",
    )(evaluate)


for _key, (_sample, _expected) in CODEV.items():
    _register_codev(_key, _sample, _expected)


# FFT MTF. Rows are Hy = 0, 0.7, 1; columns are T, S at each frequency.
SINGLET_MTF = [
    (0.099710, 0.099710, 0.070442, 0.070442, 0.045148, 0.045148),
    (0.042108, 0.149460, 0.077809, 0.056957, 0.069466, 0.045402),
    (0.387217, 0.035717, 0.025413, 0.006160, 0.180040, 0.014018),
]
COOKE_MTF = [
    (0.867377, 0.867377, 0.645542, 0.645542, 0.399806, 0.399806),
    (0.415869, 0.562002, 0.114407, 0.192142, 0.033018, 0.110271),
    (0.590222, 0.532516, 0.073624, 0.136146, 0.185900, 0.129549),
]


def _register_mtf(name, label, sample, frequencies, expected, tool):
    def evaluate():
        # num_rays=512 puts 128 rays across the pupil. The singlet's MTF
        # oscillates quickly, so it must be read close to a computed frequency:
        # here those are 10.02, 20.04 and 30.05 cycles/mm on axis.
        mtf = FFTMTF(sample(), fields=[(0, 0), (0, 0.7), (0, 1)], num_rays=512)
        actual = []
        for k in range(3):
            axes = [
                np.interp(frequencies, be.to_numpy(f[k]), be.to_numpy(mtf.mtf[k][i]))
                for i, f in enumerate((mtf.freq_tang, mtf.freq_sag))
            ]
            actual.append(np.stack(axes, axis=1).ravel())
        return actual, expected

    evaluate.__name__ = name
    case(
        area="Commercial tools",
        kind="commercial",
        quantity=f"{label}: FFT MTF at three fields and three frequencies, T and S",
        source=f"{tool}, {ISSUE}",
        tolerance=0.01,
        why="criterion of #710; pupil sampling differs between tools",
        unit="",
    )(evaluate)


_register_mtf(
    "opticstudio_singlet_mtf",
    "Singlet",
    SingletStopSurf2,
    [10.0, 20.0, 30.0],
    SINGLET_MTF,
    "OpticStudio 2025 R1.00 (@somnus-J-307)",
)
_register_mtf(
    "opticstudio_cooke_mtf",
    "Cooke triplet",
    CookeTriplet,
    [20.0, 40.0, 60.0],
    COOKE_MTF,
    "OpticStudio 2026 R1.00 (@BHelber)",
)


@case(
    area="Commercial tools",
    kind="commercial",
    quantity="Double Gauss on axis: polychromatic FFT MTF, 10 to 50 cycles/mm",
    source=f"OpticStudio 2023 R1.02 (@RayPragma), {ISSUE}",
    tolerance=0.01,
    why="criterion of #710; pupil sampling differs between tools",
    unit="",
)
def opticstudio_double_gauss_polychromatic_mtf():
    # Three equally weighted wavelengths. On axis the OTF is real, and here it
    # is positive, so the polychromatic MTF is the mean of the three.
    frequencies = [10.0, 20.0, 30.0, 40.0, 50.0]
    curves = []
    for wavelength in (0.4861, 0.5876, 0.6563):
        mtf = FFTMTF(
            DoubleGauss(),
            fields=[(0, 0)],
            wavelength=wavelength,
            num_rays=128,
            grid_size=1024,
        )
        axis, values = be.to_numpy(mtf.freq_tang[0]), be.to_numpy(mtf.mtf[0][0])
        curves.append(np.interp(frequencies, axis, values))
    return np.mean(curves, axis=0), [0.892437, 0.717704, 0.560906, 0.450467, 0.380308]
