"""Reference values computed without Optiland.

Nothing in this module may import Optiland: a reference that shares code with
the code under test proves nothing. ``test_validation.py`` enforces this.

The closed forms are textbook results. The ray tracer below them is a second,
deliberately plain implementation in 50-digit decimal arithmetic. It solves the
conic quadratic directly, solves every other surface by Newton's method, and
applies Snell's law in vector form, so its rounding error is far below anything
float64 can show.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import j1

if TYPE_CHECKING:
    from collections.abc import Callable

_DIGITS = 50

# ---------------------------------------------------------------------------
# Geometrical optics: closed forms
# ---------------------------------------------------------------------------


def lensmaker(n: float, r1: float, r2: float, t: float) -> tuple[float, float]:
    """Focal length and back focal length of a thick lens in air."""
    power = (n - 1) * (1 / r1 - 1 / r2 + (n - 1) * t / (n * r1 * r2))
    focal_length = 1 / power
    return focal_length, focal_length * (1 - (n - 1) * t / (n * r1))


def lensmaker_df_dr1(n: float, r1: float, r2: float, t: float) -> float:
    """Derivative of the thick-lens focal length with respect to ``r1``."""
    focal_length, _ = lensmaker(n, r1, r2, t)
    dpower = -(n - 1) / r1**2 * (1 + (n - 1) * t / (n * r2))
    return -(focal_length**2) * dpower


def spherical_mirror_crossing(radius: float, height: float) -> float:
    """Distance from the vertex at which a ray parallel to the axis crosses it."""
    r = abs(radius)
    return r - r / (2 * math.sqrt(1 - (height / r) ** 2))


def plate_displacement(n: float, thickness: float, angle: float) -> float:
    """Displacement, along the plate, of a ray leaving a plane-parallel plate."""
    return thickness * (math.tan(angle) - math.tan(math.asin(math.sin(angle) / n)))


def minimum_deviation(n: float, apex: float) -> float:
    """Minimum deviation of a prism with the given apex angle, in radians."""
    return 2 * math.asin(n * math.sin(apex / 2)) - apex


def axial_gradient_height(n0: float, slope: float, z: float, sin0: float) -> float:
    """Ray height after ``z`` in a medium with index ``n0 + slope * z``.

    ``n sin(theta)`` is conserved, so the height is an elementary integral.
    """
    beta = n0 * sin0
    return beta / slope * (math.acosh((n0 + slope * z) / beta) - math.acosh(n0 / beta))


def spherical_mirror_seidels(radius: float, height: float, field: float) -> list[float]:
    """Welford's S1 to S5 of a concave mirror with the stop on it.

    ``height`` is the marginal ray height and ``field`` the tangent of the
    field angle; the object is at infinity.
    """
    r = abs(radius)
    return [
        2 * height**4 / r**3,
        2 * height**3 * field / r**2,
        2 * height**2 * field**2 / r,
        -2 * height**2 * field**2 / r,
        0.0,
    ]


def ritchey_chretien(
    focal_length: float, magnification: float, back_focus: float
) -> dict[str, float]:
    """Third-order aplanatic Cassegrain, following Schroeder.

    ``back_focus`` is the distance from the primary vertex to the focus behind
    it. ``magnification`` is the secondary's, and is positive.
    """
    m = magnification
    f1 = focal_length / m
    beta = back_focus / f1
    k = (1 + beta) / (m + 1)
    return {
        "r1": -2 * f1,
        "r2": -2 * f1 * k * m / (m - 1),
        "separation": f1 * (1 - k),
        "image_distance": f1 * (1 - k) + back_focus,
        "k1": -1 - 2 * (1 + beta) / (m**2 * (m - beta)),
        "k2": -(((m + 1) / (m - 1)) ** 2)
        - 2 * m * (m + 1) / ((m - beta) * (m - 1) ** 3),
    }


def defocus_opd(focus: float, defocus: float, angles: np.ndarray) -> np.ndarray:
    """OPD of a perfect spherical wave measured about a displaced point.

    The wave converges on a point ``focus`` from the pupil centre. The reference
    sphere is centred ``defocus`` beyond that point and passes through the pupil
    centre. ``angles`` are the ray angles at the focus. The result is the path
    from the wavefront to the reference sphere, along each ray.
    """
    radius = focus + defocus
    # Ray through the focus: find the distance s back to the reference sphere.
    # |s u - defocus z|^2 = radius^2 with u at `angles` to the axis.
    cos = np.cos(angles)
    s = -defocus * cos + np.sqrt((defocus * cos) ** 2 + radius**2 - defocus**2)
    return focus - s


# ---------------------------------------------------------------------------
# Diffraction: closed forms
# ---------------------------------------------------------------------------


def _jinc(v: np.ndarray) -> np.ndarray:
    """``2 J1(v) / v``, equal to 1 at the origin."""
    safe = np.where(np.abs(v) < 1e-12, 1.0, v)
    return np.where(np.abs(v) < 1e-12, 1.0, 2 * j1(safe) / safe)


def airy(radius: np.ndarray, wavelength: float, fno: float) -> np.ndarray:
    """Airy pattern with a peak of 1. Lengths share one unit."""
    return _jinc(np.pi * radius / (wavelength * fno)) ** 2


def annular_airy(
    radius: np.ndarray, wavelength: float, fno: float, obscuration: float
) -> np.ndarray:
    """PSF of an annular pupil with linear obscuration ratio, peak 1."""
    v = np.pi * radius / (wavelength * fno)
    e2 = obscuration**2
    return ((_jinc(v) - e2 * _jinc(obscuration * v)) / (1 - e2)) ** 2


def circular_mtf(frequency: np.ndarray, cutoff: float) -> np.ndarray:
    """Diffraction-limited incoherent MTF of a circular pupil."""
    nu = np.clip(frequency / cutoff, 0, 1)
    return 2 / np.pi * (np.arccos(nu) - nu * np.sqrt(1 - nu**2))


def defocused_mtf(frequency: np.ndarray, cutoff: float, waves: float) -> np.ndarray:
    """MTF of a circular pupil with ``waves`` of defocus at its edge.

    Hopkins's overlap integral. The phase difference across the shear is linear
    in x, so the y integral is the height of the overlap region and only one
    numerical integral is left (midpoint rule, 20 000 points).
    """
    values = []
    for shear in 2 * np.clip(frequency / cutoff, 0, 1):
        half_width = 1 - shear / 2
        x = (np.arange(20_000) + 0.5) / 20_000 * half_width
        height = np.sqrt(1 - (x + shear / 2) ** 2)
        phase = 4 * np.pi * waves * shear * x
        values.append(4 / np.pi * np.mean(height * np.cos(phase)) * half_width)
    return np.abs(values)


def defocus_strehl(waves: float) -> float:
    """On-axis intensity with ``waves`` of defocus at the edge of the pupil."""
    return (math.sin(math.pi * waves) / (math.pi * waves)) ** 2


# ---------------------------------------------------------------------------
# Thin films: closed forms
# ---------------------------------------------------------------------------


def fresnel_reflectance(n1: float, n2: float, angle: float) -> tuple[float, float]:
    """Power reflectance (s, p) of a bare interface."""
    ci = math.cos(angle)
    ct = math.sqrt(1 - (n1 / n2 * math.sin(angle)) ** 2)
    rs = (n1 * ci - n2 * ct) / (n1 * ci + n2 * ct)
    rp = (n2 * ci - n1 * ct) / (n2 * ci + n1 * ct)
    return rs**2, rp**2


def quarter_wave_stack(ns: float, layers: list[float]) -> float:
    """Reflectance in air of quarter-wave layers, listed from the air side.

    Each quarter-wave layer transforms the admittance ``Y`` to ``n**2 / Y``.
    """
    admittance = ns
    for n in reversed(layers):
        admittance = n**2 / admittance
    return ((1 - admittance) / (1 + admittance)) ** 2


# ---------------------------------------------------------------------------
# Independent ray tracer, 50-digit decimal arithmetic
# ---------------------------------------------------------------------------

Vector = tuple[Decimal, Decimal, Decimal]


@dataclass(frozen=True)
class Conic:
    """A conic surface, and the medium after it. ``index=None`` is a mirror."""

    z: float
    curvature: Decimal
    conic: float
    index: float | None

    def intersect(self, p: Vector, d: Vector) -> tuple[Decimal, Vector]:
        """Path to ``c(x^2 + y^2 + (1 + k) z^2) = 2 z``, and the unit normal."""
        c, q = self.curvature, 1 + _dec(self.conic)
        x, y, z = p[0], p[1], p[2] - _dec(self.z)
        a = c * (d[0] ** 2 + d[1] ** 2 + q * d[2] ** 2)
        b = c * (x * d[0] + y * d[1] + q * z * d[2]) - d[2]
        e = c * (x**2 + y**2 + q * z**2) - 2 * z
        root = (b * b - a * e).sqrt()
        for sign in (1, -1):
            path = e / (-b + sign * root) if -b + sign * root else Decimal("NaN")
            hit = (x + path * d[0], y + path * d[1], z + path * d[2])
            normal = (c * hit[0], c * hit[1], c * q * hit[2] - 1)
            # The sheet through the vertex is the one whose normal points to -z.
            if not path.is_nan() and normal[2] < 0:
                break
        return path, _unit(normal)


@dataclass(frozen=True)
class Sag:
    """A surface ``z = f(x, y)``, and the medium after it.

    ``sag`` returns ``f`` and its two slopes. Newton's method finds the
    intersection, starting from the plane through the vertex.
    """

    z: float
    sag: Callable[[Decimal, Decimal], Vector]
    index: float | None

    def intersect(self, p: Vector, d: Vector) -> tuple[Decimal, Vector]:
        """Path to the surface, and the unit normal."""
        path = (_dec(self.z) - p[2]) / d[2]
        for _ in range(50):
            x, y, z = (a + path * b for a, b in zip(p, d, strict=True))
            f, fx, fy = self.sag(x, y)
            step = (f + _dec(self.z) - z) / (d[2] - fx * d[0] - fy * d[1])
            path += step
            if abs(step) < Decimal("1e-40"):
                return path, _unit((fx, fy, Decimal(-1)))
        raise ArithmeticError("Newton's method did not converge")


@dataclass(frozen=True)
class Placed:
    """A surface moved sideways, then turned about its vertex.

    ``tilt`` holds right-handed rotations in radians about the fixed x, y and z
    axes, applied in that order.
    """

    surface: Conic | Sag
    x: float = 0.0
    y: float = 0.0
    tilt: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def index(self) -> float | None:
        """Refractive index after the surface; None for a mirror."""
        return self.surface.index

    def intersect(self, p: Vector, d: Vector) -> tuple[Decimal, Vector]:
        """Path to the surface, and the unit normal, in global coordinates."""
        vertex = (_dec(self.x), _dec(self.y), _dec(self.surface.z))
        q = tuple(a - b for a, b in zip(p, vertex, strict=True))
        for axis in (2, 1, 0):
            q, d = (_rotate(v, axis, -self.tilt[axis]) for v in (q, d))
        path, normal = self.surface.intersect((q[0], q[1], q[2] + vertex[2]), d)
        for axis in (0, 1, 2):
            normal = _rotate(normal, axis, self.tilt[axis])
        return path, normal


Surface = Conic | Sag | Placed


def _dec(value: float) -> Decimal:
    """The exact decimal value of a float (or a Decimal, unchanged)."""
    return Decimal(value)


def _dot(a: Vector, b: Vector) -> Decimal:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(v: Vector) -> Vector:
    length = _dot(v, v).sqrt()
    return tuple(a / length for a in v)


def _sin_cos(angle: float) -> tuple[Decimal, Decimal]:
    """Sine and cosine from their power series."""
    term, total = Decimal(1), [Decimal(0), Decimal(1)]
    for n in range(1, 60):
        term *= _dec(angle) / n
        total[n % 2 == 0] += -term if n % 4 in (2, 3) else term
    return total[0], total[1]


def _rotate(v: Vector, axis: int, angle: float) -> Vector:
    """Right-handed rotation about the x, y or z axis (0, 1, 2)."""
    sin, cos = _sin_cos(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    out = list(v)
    out[i], out[j] = cos * v[i] - sin * v[j], sin * v[i] + cos * v[j]
    return tuple(out)


def _profile(c: Decimal, k: float, terms: dict[int, float], h: Decimal):
    """Height and slope of a conic plus ``sum(terms[n] * h^n)`` at ``h``."""
    root = (1 - (1 + _dec(k)) * c * c * h * h).sqrt()
    z, slope = c * h * h / (1 + root), c * h / root
    for power, value in terms.items():
        z += _dec(value) * h**power
        slope += power * _dec(value) * h ** (power - 1)
    return z, slope


def asphere(radius: float, conic: float, terms: dict[int, float]) -> Callable:
    """Rotationally symmetric conic plus ``terms[n] * r^n``."""

    def sag(x, y):
        r = (x * x + y * y).sqrt()
        z, slope = _profile(1 / _dec(radius), conic, terms, r)
        return (z, slope * x / r, slope * y / r) if r else (z, r, r)

    return sag


def biconic(rx: float, ry: float, kx: float, ky: float) -> Callable:
    """Sum of a conic profile in x and another in y."""

    def sag(x, y):
        zx, sx = _profile(1 / _dec(rx), kx, {}, x)
        zy, sy = _profile(1 / _dec(ry), ky, {}, y)
        return zx + zy, sx, sy

    return sag


def toroid(rx: float, ry: float, conic: float, terms: dict[int, float]) -> Callable:
    """A profile in y, turned about the axis parallel to y at ``z = rx``."""

    def sag(x, y):
        g, slope = _profile(1 / _dec(ry), conic, terms, y)
        arm = _dec(rx) - g
        depth = (arm * arm - x * x).sqrt().copy_sign(_dec(rx))
        return _dec(rx) - depth, x / depth, slope * arm / depth

    return sag


def xy_polynomial(radius: float, conic: float, terms: dict) -> Callable:
    """A conic plus ``terms[i, j] * x^i * y^j``."""
    base = asphere(radius, conic, {})

    def sag(x, y):
        z, zx, zy = base(x, y)
        for (i, j), value in terms.items():
            a = _dec(value)
            z += a * x**i * y**j
            zx += i * a * x ** (i - 1) * y**j if i else 0
            zy += j * a * x**i * y ** (j - 1) if j else 0
        return z, zx, zy

    return sag


def _trace(p: Vector, d: Vector, n: Decimal, surfaces: list[Surface]):
    opl = Decimal(0)
    for s in surfaces:
        path, normal = s.intersect(p, d)
        opl += n * path
        p = tuple(a + path * b for a, b in zip(p, d, strict=True))
        cos = _dot(d, normal)
        if cos < 0:
            normal, cos = tuple(-v for v in normal), -cos
        if s.index is None:
            d = tuple(a - 2 * cos * b for a, b in zip(d, normal, strict=True))
            continue
        mu = n / _dec(s.index)
        cos_t = (1 - mu * mu * (1 - cos * cos)).sqrt()
        d = tuple(
            mu * a + (cos_t - mu * cos) * b for a, b in zip(d, normal, strict=True)
        )
        n = _dec(s.index)
    return p, d, opl


def _launch(position, direction) -> tuple[Vector, Vector]:
    p = tuple(_dec(v) for v in position)
    d = tuple(_dec(v) for v in direction)
    return p, _unit(d)


def trace_ray(position, direction, surfaces: list[Surface], n0: float = 1.0):
    """Trace one ray.

    Returns:
        ``(x, y, z, L, M, N, opl)`` at the last surface, as floats.
    """
    with localcontext() as context:
        context.prec = _DIGITS
        p, d = _launch(position, direction)
        p, d, opl = _trace(p, d, _dec(n0), surfaces)
        return tuple(float(v) for v in (*p, *d, opl))


def astigmatic_foci(
    position, direction, surfaces: list[Surface], n0: float = 1.0
) -> tuple[float, float]:
    """Tangential and sagittal foci of a thin parallel pencil about a y-z ray.

    Returns:
        Distances along z from the ray's last intersection to the two foci.
    """
    with localcontext() as context:
        context.prec = _DIGITS
        p0, d0 = _launch(position, direction)
        chief, u, _ = _trace(p0, d0, _dec(n0), surfaces)
        step = Decimal("1e-10")
        shifts = []
        for offset in ((0, step, 0), (step, 0, 0)):
            start = tuple(a + b for a, b in zip(p0, offset, strict=True))
            q, v, _ = _trace(start, d0, _dec(n0), surfaces)
            w = tuple(a - b for a, b in zip(chief, q, strict=True))
            uv = _dot(u, v)
            # Closest approach of the two rays, along the chief ray.
            s = (uv * _dot(v, w) - _dot(u, w)) / (1 - uv * uv)
            shifts.append(float(s * u[2]))
        return shifts[0], shifts[1]


def wavefront(points, direction, surfaces: list[Surface], pupil: float) -> np.ndarray:
    """Wavefront error of a parallel beam, in the length unit of the system.

    The reference sphere is centred where the chief ray meets the last surface,
    and passes through the centre of the exit pupil, on the axis. A positive
    value means that the ray arrives early.

    Args:
        points: Starting points of the rays. The first is the chief ray.
        direction: Common direction of the rays.
        surfaces: The system, in air.
        pupil: z coordinate of the exit pupil.
    """
    with localcontext() as context:
        context.prec = _DIGITS
        paths = []
        for point in points:
            p, d = _launch(point, direction)
            # Start every ray on the same plane wavefront.
            start = _dot(p, d)
            p, d, opl = _trace(p, d, Decimal(1), surfaces)
            if not paths:
                centre, to_pupil = p, (-p[0], -p[1], _dec(pupil) - p[2])
                side = -1 if to_pupil[2] < 0 else 1
            w = tuple(a - b for a, b in zip(p, centre, strict=True))
            b = _dot(d, w)
            root = (b * b - _dot(w, w) + _dot(to_pupil, to_pupil)).sqrt()
            paths.append(start + opl - b + side * root)
        return np.array([float(paths[0] - v) for v in paths])


def axial_mtf(
    frequency: np.ndarray, wavelength: float, sines: np.ndarray, phase: np.ndarray
) -> np.ndarray:
    """MTF of an axial image point of a rotationally symmetric system.

    The autocorrelation of the pupil, integrated over the overlap of the two
    sheared copies (midpoint rule, 600 x 600 points in one quadrant).

    Args:
        frequency: Spatial frequencies, in cycles per length unit.
        wavelength: Wavelength in the same length unit.
        sines: Sines of the ray angles at the image, from 0 to the pupil edge.
        phase: Optical path of each ray to the image point, in length units.
    """
    edge = sines[-1]
    curve = CubicSpline(sines, phase)
    grid = (np.arange(600) + 0.5) / 600
    values = []
    for shear in np.asarray(frequency) * wavelength:
        half_width = edge - shear / 2
        x = grid[:, None] * half_width
        height = np.sqrt(edge**2 - (x + shear / 2) ** 2)
        y = height * grid
        path = curve(np.hypot(x + shear / 2, y)) - curve(np.hypot(x - shear / 2, y))
        overlap = np.cos(2 * np.pi / wavelength * path) * height
        values.append(4 * overlap.mean() * half_width / (np.pi * edge**2))
    return np.array(values)
