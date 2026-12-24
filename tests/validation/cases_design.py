"""First-order properties, third-order aberrations and their gradients."""

from __future__ import annotations

import math

import numpy as np

import optiland.backend as be
from optiland.samples.objectives import CookeTriplet
from optiland.samples.telescopes import HubbleTelescope
from optiland.wavefront import OPD, Wavefront

from . import references as ref
from .case import case
from .cases_rays import COOKE, DECIMAL, HUBBLE, as_conics
from .systems import build, parabola

AREA = "First order, aberrations and wavefront"
ROUND_OFF = "float64 round-off"
WELFORD = "Welford, *Aberrations of Optical Systems* (1986), Seidel sum formulas"


def _scalar(value) -> float:
    return float(np.ravel(be.to_numpy(value))[-1])


@case(
    area=AREA,
    kind="exact",
    quantity="Thick biconvex, meniscus and ball lenses: focal and back focal length",
    source="Lensmaker's equation with thickness",
    tolerance=1e-11,
    why=ROUND_OFF,
    unit="mm",
)
def thick_lens_focal_length():
    actual, expected = [], []
    for n, r1, r2, t in [
        (1.5, 50.0, -80.0, 12.0),
        (1.8, 30.0, 45.0, 6.0),
        (1.5, 10.0, -10.0, 20.0),
    ]:
        optic = build(
            [{"radius": r1, "thickness": t, "material": n}, {"radius": r2}], epd=1.0
        )
        actual.append([_scalar(optic.paraxial.f2()), _scalar(optic.paraxial.F2())])
        expected.append(ref.lensmaker(n, r1, r2, t))
    return actual, expected


@case(
    area=AREA,
    kind="exact",
    quantity="Autodiff derivative of the focal length with respect to a radius",
    source="Derivative of the lensmaker's equation",
    tolerance=1e-12,
    why=ROUND_OFF,
    unit="",
    backends=("torch",),
)
def focal_length_gradient():
    n, r1, r2, t = 1.5, 50.0, -80.0, 12.0
    radius = be.array(r1).clone().detach().requires_grad_(True)
    optic = build(
        [{"radius": radius, "thickness": t, "material": n}, {"radius": r2}], epd=1.0
    )
    optic.paraxial.f2().sum().backward()
    return _scalar(radius.grad), ref.lensmaker_df_dr1(n, r1, r2, t)


@case(
    area=AREA,
    kind="exact",
    quantity="Spherical mirror, stop on the mirror: Seidel sums S1 to S5",
    source=WELFORD,
    tolerance=1e-15,
    why=ROUND_OFF,
    unit="mm",
)
def spherical_mirror_seidels():
    optic = build(
        [{"radius": -200.0, "thickness": -100.0, "material": "mirror"}],
        epd=40.0,
        field=2.0,
    )
    welford = ref.spherical_mirror_seidels(-200.0, 20.0, math.tan(math.radians(2)))
    # Optiland's Seidel sums have the opposite sign to Welford's S1 to S5.
    # Coma also changes sign with the direction of the field.
    s1, s2, s3, s4, s5 = welford
    return be.to_numpy(optic.aberrations.seidels()), [-s1, s2, -s3, -s4, s5]


@case(
    area=AREA,
    kind="exact",
    quantity="Ritchey-Chrétien telescope: S1 = S2 = 0, and focal length",
    source="Schroeder, *Astronomical Optics*, two-mirror telescopes",
    tolerance=1e-11,
    why=ROUND_OFF,
    unit="mm",
)
def ritchey_chretien():
    focal_length = 1000.0
    g = ref.ritchey_chretien(focal_length, magnification=4.0, back_focus=60.0)
    optic = build(
        [
            {
                "radius": g["r1"],
                "conic": g["k1"],
                "thickness": -g["separation"],
                "material": "mirror",
            },
            {
                "radius": g["r2"],
                "conic": g["k2"],
                "thickness": g["image_distance"],
                "material": "mirror",
            },
        ],
        epd=100.0,
        field=0.5,
    )
    s1, s2 = be.to_numpy(optic.aberrations.seidels())[:2]
    return [s1, s2, abs(_scalar(optic.paraxial.f2()))], [0.0, 0.0, focal_length]


@case(
    area=AREA,
    kind="exact",
    quantity="Wavefront of a perfect F/2.5 wave measured 0.5 mm out of focus",
    source="Distance from a sphere to a displaced sphere, along each ray",
    tolerance=1e-8,
    why="float64 round-off, in units of a 0.55 µm wave",
    unit="waves",
)
def defocused_wavefront():
    focal_length, defocus, epd = 100.0, 0.5, 40.0
    optic = parabola(epd=epd, focal_length=focal_length, defocus=defocus)
    wavefront = Wavefront(optic, num_rays=8, distribution="line_y")
    actual = be.to_numpy(wavefront.get_data((0, 0), 0.55).opd)
    heights = np.linspace(-1, 1, 8) * epd / 2
    angles = 2 * np.arctan(heights / (2 * focal_length))
    # Optiland counts the path from the reference sphere to the wavefront.
    expected = -ref.defocus_opd(focal_length, defocus, angles) / 0.55e-3
    return actual, expected


EPD, OBSCURATION = 2400.0, 177.80035


def hubble_reference_wavefront(x, y) -> np.ndarray:
    """Wavefront error in waves at pupil points in mm, for the 0.15° field."""
    primary, slope = 4910.01016, math.tan(math.radians(0.15))
    # The stop is the primary. Its image in the secondary is the exit pupil.
    exit_pupil = 1 / (2 / -1349.31166 - 1 / primary)
    points = [(0.0, -primary * slope, 0.0)]
    points += [(a, b - primary * slope, 0.0) for a, b in zip(x, y, strict=True)]
    surfaces = as_conics(HubbleTelescope(), HUBBLE, 0.55)
    error = ref.wavefront(points, (0.0, slope, 1.0), surfaces, exit_pupil)
    return error[1:] / 0.55e-3


@case(
    area=AREA,
    kind="independent",
    quantity="Hubble at 0.15°: wavefront error at 60 pupil points",
    source=DECIMAL,
    tolerance=1e-7,
    why="float64 round-off over a 16 m path, in units of a 0.55 µm wave",
    unit="waves",
)
def hubble_wavefront():
    opd = OPD(HubbleTelescope(), (0, 1), 0.55, num_rays=4)
    data = opd.get_data((0, 1), 0.55)
    # The central point is behind the obscuration.
    passed = be.to_numpy(data.intensity) > 0
    x, y = (
        be.to_numpy(v)[passed] * EPD / 2
        for v in (opd.distribution.x, opd.distribution.y)
    )
    return be.to_numpy(data.opd)[passed], hubble_reference_wavefront(x, y)


@case(
    area=AREA,
    kind="independent",
    quantity="Hubble at 0.15°: RMS wavefront error over the obscured pupil",
    source=DECIMAL + ", Gauss quadrature over the annulus",
    tolerance=1e-3,
    why="pixelated pupil edges, 256 samples across",
    unit="waves",
)
def hubble_rms_wavefront():
    opd = OPD(HubbleTelescope(), (0, 1), 0.55, num_rays=256, distribution="uniform")
    # Gauss-Legendre nodes in r^2 and equal steps in angle: exact for a
    # polynomial wavefront. 6 x 16 and 10 x 24 nodes agree to 1e-12 waves.
    nodes, weights = np.polynomial.legendre.leggauss(6)
    inner, outer = OBSCURATION**2, (EPD / 2) ** 2
    r = np.sqrt(inner + (nodes + 1) / 2 * (outer - inner))
    angle = (np.arange(16) + 0.5) * np.pi / 8
    x, y = np.outer(np.cos(angle), r).ravel(), np.outer(np.sin(angle), r).ravel()
    error = hubble_reference_wavefront(x, y).reshape(16, 6)
    mean = (error @ weights).mean() / 2
    variance = ((error - mean) ** 2 @ weights).mean() / 2
    return [_scalar(opd.rms())], [math.sqrt(variance)]


@case(
    area=AREA,
    kind="independent",
    quantity="Cooke triplet on axis and at 20°: RMS wavefront error, with a mean of "
    "about 0.5 and 0.8 waves",
    source=DECIMAL + ", Gauss quadrature over the pupil",
    tolerance=2e-4,
    why="pupil sampling, 32 hexapolar rings",
    unit="waves",
)
def cooke_rms_wavefront():
    optic = CookeTriplet()
    surfaces = as_conics(optic, COOKE, 0.55)
    # The paraxial pupils only define the aimed rays and the reference sphere.
    entrance = _scalar(optic.paraxial.EPL())
    exit_pupil = _scalar(optic.paraxial.exit_pupil_point_gcs()[2])
    # Gauss-Legendre nodes in r^2 and equal steps in angle, as for Hubble.
    # 8 x 16 and 12 x 24 nodes agree to 1e-11 waves.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    r = np.sqrt((nodes + 1) / 2) * _scalar(optic.paraxial.EPD()) / 2
    angle = (np.arange(16) + 0.5) * np.pi / 8
    x, y = np.outer(np.cos(angle), r).ravel(), np.outer(np.sin(angle), r).ravel()
    actual, expected = [], []
    for hy, slope in ((0, 0.0), (1, math.tan(math.radians(20)))):
        actual.append(_scalar(OPD(optic, (0, hy), 0.55, num_rays=32).rms()))
        # Start in front of the lens, on lines through the entrance pupil.
        shift = (-10.0 - entrance) * slope
        points = [(0.0, shift, -10.0)]
        points += [(a, b + shift, -10.0) for a, b in zip(x, y, strict=True)]
        error = ref.wavefront(points, (0.0, slope, 1.0), surfaces, exit_pupil)
        error = error[1:].reshape(16, 8) / 0.55e-3
        mean = (error @ weights).mean() / 2
        variance = ((error - mean) ** 2 @ weights).mean() / 2
        expected.append(math.sqrt(variance))
    return actual, expected
