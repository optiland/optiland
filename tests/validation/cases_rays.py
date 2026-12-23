"""Real rays: intersection, refraction, reflection, diffraction, gradient index."""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np

import optiland.backend as be
from optiland.analysis import FieldCurvature
from optiland.materials import GradientMaterial
from optiland.propagation.grin import GRINPropagation
from optiland.samples.objectives import CookeTriplet, DoubleGauss
from optiland.samples.telescopes import HubbleTelescope

from . import references as ref
from .case import case
from .systems import build, index_after, trace

AREA = "Real rays"
ROUND_OFF = "float64 round-off"
BORN_WOLF = "Born & Wolf, *Principles of Optics*, 7th ed."
AXIS = (0.0, 0.0, 1.0)


def _fan(half_height: float, z: float = -200.0) -> np.ndarray:
    """Starting points on a skew line across the pupil."""
    t = np.linspace(-1, 1, 9)
    return np.stack([0.6 * half_height * t, 0.8 * half_height * t, 0 * t + z], axis=1)


@case(
    area=AREA,
    kind="exact",
    quantity="Paraboloid mirror at F/0.56: every axial ray meets the focus, "
    "with equal optical path",
    source="Definition of a parabola",
    tolerance=1e-11,
    why=ROUND_OFF,
    unit="mm",
)
def paraboloid_focus():
    optic = build(
        [{"radius": -200.0, "conic": -1.0, "thickness": -100.0, "material": "mirror"}]
    )
    rays = trace(optic, _fan(90.0), AXIS)
    return rays[:, [0, 1, 6]], np.tile([0.0, 0.0, 300.0], (len(rays), 1))


@case(
    area=AREA,
    kind="exact",
    quantity="Ellipsoidal surface into glass, k = -1/n²: perfect axial focus",
    source=f"{BORN_WOLF} (Cartesian surfaces)",
    tolerance=1e-11,
    why=ROUND_OFF,
    unit="mm",
)
def cartesian_ellipsoid():
    n, radius = 1.5, 50.0
    focus = n * radius / (n - 1)
    optic = build(
        [{"radius": radius, "conic": -1 / n**2, "thickness": focus, "material": n}]
    )
    rays = trace(optic, _fan(50.0), AXIS)
    # Fermat: every path equals the one along the axis.
    return rays[:, [0, 1, 6]], np.tile([0.0, 0.0, 200 + n * focus], (len(rays), 1))


@case(
    area=AREA,
    kind="exact",
    quantity="Plano-hyperbolic lens, k = -n²: perfect axial focus",
    source=f"{BORN_WOLF} (Cartesian surfaces)",
    tolerance=1e-11,
    why=ROUND_OFF,
    unit="mm",
)
def cartesian_hyperboloid():
    n, radius, center = 1.5, 50.0, 20.0
    focus = radius / (n - 1)
    optic = build(
        [
            {"thickness": center, "material": n},
            {"radius": -radius, "conic": -(n**2), "thickness": focus},
        ]
    )
    rays = trace(optic, _fan(30.0), AXIS)
    expected = [0.0, 0.0, 200 + n * center + focus]
    return rays[:, [0, 1, 6]], np.tile(expected, (len(rays), 1))


@case(
    area=AREA,
    kind="exact",
    quantity="Aplanatic points of a sphere: axial image, and sin U'/sin U = 1/n",
    source=f"{BORN_WOLF}",
    tolerance=1e-11,
    why=ROUND_OFF,
    unit="mm",
)
def aplanatic_sphere():
    # Object inside the glass, at R/n beyond the centre of the sphere. Its
    # virtual image is at n R beyond the centre.
    n, radius = 1.5, 50.0
    optic = build([{"thickness": 10.0, "material": n}, {"radius": -radius}])
    sin_u = np.linspace(-0.6, 0.6, 9)
    vertex = 10.0
    start = (0.0, 0.0, vertex - radius - radius / n)
    d = np.stack([0 * sin_u, sin_u, np.sqrt(1 - sin_u**2)], axis=1)
    rays = trace(optic, start, d, skip=2)
    keep = sin_u != 0
    crossing = rays[:, 2] - rays[:, 1] * rays[:, 5] / np.where(keep, rays[:, 4], 1.0)
    actual = np.stack([crossing[keep], rays[keep, 4] / sin_u[keep]])
    expected = np.stack(
        [np.full(keep.sum(), vertex - radius - n * radius), np.full(keep.sum(), 1 / n)]
    )
    return actual, expected


@case(
    area=AREA,
    kind="exact",
    quantity="Spherical mirror: axis crossing of rays up to 0.6 R off axis",
    source="Law of reflection: s = R - R / (2 cos I), sin I = h/R",
    tolerance=1e-11,
    why=ROUND_OFF,
    unit="mm",
)
def spherical_mirror_aberration():
    radius = 100.0
    optic = build([{"radius": -radius, "thickness": -50.0, "material": "mirror"}])
    # Near h = 0.707 R the reflected ray runs parallel to the image plane, and
    # the crossing can no longer be read from the hit on that plane.
    heights = np.linspace(5.0, 60.0, 9)
    start = np.stack([0 * heights, heights, 0 * heights - 200], axis=1)
    rays = trace(optic, start, AXIS)
    crossing = rays[:, 2] - rays[:, 1] * rays[:, 5] / rays[:, 4]
    return -crossing, [ref.spherical_mirror_crossing(radius, h) for h in heights]


@case(
    area=AREA,
    kind="exact",
    quantity="Plane-parallel plate: displacement for incidence up to 80°",
    source="Snell's law",
    tolerance=1e-11,
    why=ROUND_OFF,
    unit="mm",
)
def plane_parallel_plate():
    n, thickness = 1.5, 10.0
    optic = build([{"thickness": thickness, "material": n}, {"thickness": 0.0}])
    angles = np.radians([5.0, 20.0, 45.0, 60.0, 80.0])
    d = np.stack([0 * angles, np.sin(angles), np.cos(angles)], axis=1)
    rays = trace(optic, (0.0, 0.0, 0.0), d)
    displacement = thickness * np.tan(angles) - rays[:, 1]
    return displacement, [ref.plate_displacement(n, thickness, a) for a in angles]


@case(
    area=AREA,
    kind="exact",
    quantity="60° prism of tilted planes: angle of minimum deviation",
    source=f"{BORN_WOLF}",
    tolerance=1e-13,
    why=ROUND_OFF,
    unit="rad",
)
def prism_minimum_deviation():
    n, apex = 1.5, math.radians(60.0)
    optic = build(
        [
            {"z": 0.0, "rx": apex / 2, "material": n},
            {"z": 20.0, "rx": -apex / 2},
        ]
    )
    deviation = ref.minimum_deviation(n, apex)
    # At minimum deviation the ray crosses symmetrically, so it enters at half
    # the deviation. Scan incidence about that angle: no ray may turn by less.
    entry = deviation / 2 + np.linspace(-0.2, 0.2, 41)
    d = np.stack([0 * entry, np.sin(entry), np.cos(entry)], axis=1)
    ray = trace(optic, (0.0, 0.0, -5.0), d)
    turned = np.abs(np.arctan2(ray[:, 4], ray[:, 5]) - entry)
    return [turned.min(), turned[20]], [deviation, deviation]


@case(
    area=AREA,
    kind="exact",
    quantity="Plane grating, orders -2 to 2 at 20° incidence: sin θ of each order",
    source=f"{BORN_WOLF} (grating equation)",
    tolerance=1e-13,
    why=ROUND_OFF,
    unit="",
)
def grating_equation():
    period, sin_i = 5.0, math.sin(math.radians(20.0))
    actual = []
    for order in (-2, -1, 0, 1, 2):
        optic = build(
            [
                {
                    "surface_type": "grating",
                    "grating_order": order,
                    "grating_period": period,
                    "groove_orientation_angle": 0.0,
                    "thickness": 10.0,
                }
            ]
        )
        d = (0.0, sin_i, math.sqrt(1 - sin_i**2))
        actual.append(trace(optic, (0.0, 0.0, -1.0), d)[0, 4])
    expected = [sin_i + m * 0.55 / period for m in (-2, -1, 0, 1, 2)]
    # The sign of an order is a convention, so compare the set of directions.
    return sorted(actual), expected


@case(
    area=AREA,
    kind="exact",
    quantity="Axial gradient n = 1.5 + 0.02 z: height after 10 mm",
    source="n sin θ is conserved; elementary integral",
    tolerance=3e-5,
    why="the last partial step (up to 0.1 mm) is a straight chord",
    unit="mm",
)
def axial_gradient():
    # A chord of length h departs from a path of curvature K by up to K h^2 / 2.
    # Here K <= slope * sin(theta) / n = 0.0057 per mm, which gives 2.9e-5 mm.
    n0, slope, length = 1.5, 0.02, 10.0
    medium = GradientMaterial(n0=n0, nz1=slope, propagation_model=GRINPropagation(0.1))
    optic = build([{"thickness": length, "material": medium}])
    angles = np.radians([5.0, 20.0, 40.0])
    d = np.stack([0 * angles, np.sin(angles), np.cos(angles)], axis=1)
    # Rays start in air, on the surface, and refract into the gradient.
    rays = trace(optic, (0.0, 0.0, 0.0), d)
    inside = np.sin(angles) / n0
    return rays[:, 1], [ref.axial_gradient_height(n0, slope, length, s) for s in inside]


def as_conics(optic, prescription, wavelength) -> list[ref.Conic]:
    """The prescription as reference surfaces, with Optiland's glass indices.

    Radii, conics and spacings are typed in by the caller. Only the refractive
    indices are read from Optiland, so this checks tracing, not glass data.
    """
    surfaces, z = [], 0.0
    for k, (radius, thickness, conic, is_mirror) in enumerate(prescription, start=1):
        curvature = Decimal(0) if radius is None else 1 / Decimal(radius)
        index = None if is_mirror else index_after(optic, k, wavelength)
        surfaces.append(ref.Conic(z, curvature, conic, index))
        z += thickness
    return surfaces


def _lens(*rows):
    return [(radius, thickness, 0.0, False) for radius, thickness in rows]


COOKE = _lens(
    (22.01359, 3.25896),
    (-435.76044, 6.00755),
    (-22.21328, 0.99997),
    (20.29192, 4.75041),
    (79.68360, 2.95208),
    (-18.39533, 42.20778),
    (None, 0.0),
)
DOUBLE_GAUSS = _lens(
    (56.20238, 8.75),
    (152.28580, 0.5),
    (37.68262, 12.5),
    (None, 3.8),
    (24.23130, 16.369445),
    (None, 13.747957),
    (-28.37731, 3.8),
    (None, 11.0),
    (-37.92546, 0.5),
    (177.41176, 7.0),
    (-79.41143, 61.487536),
    (None, 0.0),
)
HUBBLE = [
    (None, 4910.01016, 0.0, False),
    (-11040.02286, -4910.01016, -1.001152, True),
    (-1349.31166, 6365.20955, -1.483014, True),
    (-635.38227, 0.0, 0.0, False),
]


def _against_decimal(sample, prescription, starts, angle, wavelength):
    optic = sample()
    surfaces = as_conics(optic, prescription, wavelength)
    # Rays aimed so that a field at `angle` passes near the stop.
    direction = (0.1 * math.tan(angle), math.tan(angle), 1.0)
    actual = trace(optic, starts, direction, wavelength)
    expected = np.array([ref.trace_ray(p, direction, surfaces) for p in starts])
    # Optiland returns image coordinates in the global frame, like the reference.
    return actual, expected


DECIMAL = "50-digit decimal ray trace in ``tests/validation/references.py``"


@case(
    area=AREA,
    kind="independent",
    quantity="Cooke triplet, skew rays at 14°: position, direction and optical path",
    source=DECIMAL,
    tolerance=1e-12,
    why=ROUND_OFF,
    unit="mm",
)
def cooke_skew_rays():
    starts = [(x, y, -1.0) for x in (-3.0, 0.0, 2.0) for y in (-6.0, -3.0, 0.5)]
    return _against_decimal(CookeTriplet, COOKE, starts, math.radians(14), 0.55)


@case(
    area=AREA,
    kind="independent",
    quantity="Double Gauss, skew rays at 10°: position, direction and optical path",
    source=DECIMAL,
    tolerance=1e-12,
    why=ROUND_OFF,
    unit="mm",
)
def double_gauss_skew_rays():
    starts = [(x, y, -2.0) for x in (-7.0, 0.0, 5.0) for y in (-16.0, -10.0, -3.0)]
    return _against_decimal(DoubleGauss, DOUBLE_GAUSS, starts, math.radians(10), 0.5876)


@case(
    area=AREA,
    kind="independent",
    quantity="Hubble, skew rays at 0.15°: position, direction and optical path",
    source=DECIMAL,
    tolerance=1e-10,
    why="float64 round-off over a 16 m path",
    unit="mm",
)
def hubble_skew_rays():
    starts = [(x, y, -1.0) for x in (-800.0, 300.0) for y in (-900.0, 200.0, 700.0)]
    return _against_decimal(HubbleTelescope, HUBBLE, starts, math.radians(0.15), 0.55)


@case(
    area=AREA,
    kind="independent",
    quantity="Hubble at 0.15°: tangential and sagittal focus shifts",
    source=DECIMAL + ", neighbouring rays 1e-10 mm apart",
    tolerance=1e-6,
    why="finite pupil step of the ``FieldCurvature`` analysis",
    unit="mm",
)
def hubble_astigmatic_foci():
    optic = HubbleTelescope()
    curves = FieldCurvature(optic, wavelengths=[0.55], num_points=16).data[0]
    actual = [float(np.ravel(be.to_numpy(c))[-1]) for c in curves[:2]]
    surfaces = as_conics(optic, HUBBLE, 0.55)
    angle, primary = math.radians(0.15), 4910.01016
    chief = (0.0, -primary * math.tan(angle), 0.0)
    direction = (0.0, math.tan(angle), 1.0)
    return actual, ref.astigmatic_foci(chief, direction, surfaces)


# ---------------------------------------------------------------------------
# Aspheric, toroidal and freeform surfaces, and tilts: a single lens whose first
# surface is the one under test. The coefficients bend rays strongly, but follow
# no real design. The Newton tolerance of the surfaces is 1e-13 mm, so that it
# does not limit the comparison. The default of 1e-6 mm does: with it, the
# optical paths here are wrong by up to 6e-7 mm.
# ---------------------------------------------------------------------------

GLASS = 1.6
# Skew rays, up to 13 mm off axis and 7 degrees in angle.
LENS_STARTS = [(x, y, -5.0) for x in (-9.0, -2.0, 6.0) for y in (-8.0, 1.0, 10.0)]
LENS_DIRECTION = (0.05, -0.1, 1.0)


def _lens_rays(front, sag, placement=None):
    """Rays through a 6 mm thick lens with ``front`` as its first surface."""
    placement = placement or {}
    optic = build(
        [
            {"z": 0.0, "material": GLASS, "tol": 1e-13, **front, **placement},
            {"z": 6.0, "radius": -80.0},
        ]
    )
    tilt = tuple(placement.get(name, 0.0) for name in ("rx", "ry", "rz"))
    surfaces = [
        ref.Placed(
            ref.Sag(0.0, sag, GLASS), placement.get("x", 0), placement.get("y", 0), tilt
        ),
        ref.Conic(6.0, 1 / Decimal(-80), 0.0, 1.0),
        ref.Conic(26.0, Decimal(0), 0.0, 1.0),
    ]
    actual = trace(optic, LENS_STARTS, LENS_DIRECTION)
    return actual, [ref.trace_ray(p, LENS_DIRECTION, surfaces) for p in LENS_STARTS]


def _lens_case(quantity):
    return case(
        area=AREA,
        kind="independent",
        quantity=f"{quantity}, skew rays: position, direction and optical path",
        source=DECIMAL,
        tolerance=1e-12,
        why=ROUND_OFF + ", with ``tol=1e-13``",
        unit="mm",
    )


EVEN = {"radius": 40.0, "conic": -0.7, "coefficients": [1e-3, -2e-6, 3e-8, -4e-11]}
EVEN_TERMS = {2: 1e-3, 4: -2e-6, 6: 3e-8, 8: -4e-11}


@_lens_case("Even asphere, conic plus r² to r⁸")
def even_asphere_rays():
    front = {"surface_type": "even_asphere", **EVEN}
    return _lens_rays(front, ref.asphere(40.0, -0.7, EVEN_TERMS))


@_lens_case("Odd asphere, conic plus r to r⁵")
def odd_asphere_rays():
    terms = [2e-3, -5e-4, 3e-5, 2e-7, -1e-8]
    front = {"surface_type": "odd_asphere", "radius": 40.0, "conic": 0.5}
    front["coefficients"] = terms
    return _lens_rays(front, ref.asphere(40.0, 0.5, dict(enumerate(terms, start=1))))


@_lens_case("Toroid, radii 30 and -90 mm, conic and y⁴ and y⁶ terms")
def toroid_rays():
    front = {"surface_type": "toroidal", "radius_x": 30.0, "radius_y": -90.0}
    front |= {"conic": -2.0, "toroidal_coeffs_poly_y": [0.0, 3e-6, -1e-8]}
    return _lens_rays(front, ref.toroid(30.0, -90.0, -2.0, {4: 3e-6, 6: -1e-8}))


@_lens_case("Biconic, radii 30 and 55 mm")
def biconic_rays():
    front = {"surface_type": "biconic", "radius_x": 30.0, "radius_y": 55.0}
    front |= {"conic_x": -1.4, "conic_y": 0.8}
    return _lens_rays(front, ref.biconic(30.0, 55.0, -1.4, 0.8))


@_lens_case("XY polynomial freeform, conic plus terms to fourth order")
def xy_polynomial_rays():
    terms = {(1, 0): 0.01, (1, 1): 4e-4, (0, 3): 2e-5, (2, 1): -3e-5, (2, 2): 1e-6}
    table = [[terms.get((i, j), 0.0) for j in range(4)] for i in range(3)]
    front = {"surface_type": "polynomial", "radius": 50.0, "conic": -0.5}
    front["coefficients"] = table
    return _lens_rays(front, ref.xy_polynomial(50.0, -0.5, terms))


@_lens_case("Even asphere, decentered in x and y and tilted about all three axes")
def tilted_asphere_rays():
    front = {"surface_type": "even_asphere", **EVEN}
    placement = {"x": 1.5, "y": -0.8, "rx": 0.12, "ry": -0.2, "rz": 0.7}
    return _lens_rays(front, ref.asphere(40.0, -0.7, EVEN_TERMS), placement)


@_lens_case("Biconic, decentered in x and y and tilted about all three axes")
def tilted_biconic_rays():
    front = {"surface_type": "biconic", "radius_x": 30.0, "radius_y": 55.0}
    front |= {"conic_x": -1.4, "conic_y": 0.8}
    placement = {"x": 1.5, "y": -0.8, "rx": 0.12, "ry": -0.2, "rz": 0.7}
    return _lens_rays(front, ref.biconic(30.0, 55.0, -1.4, 0.8), placement)
