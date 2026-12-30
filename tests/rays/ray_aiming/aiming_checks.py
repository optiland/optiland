"""Checks of aimed rays that do not rely on the solver that aimed them.

An aimer reports its own misses. These helpers trace the launches again, surface
by surface, and answer three questions for any aimer:

- :func:`stop_miss`: how far from its target does each ray land on the stop?
- :func:`fold_ratio`: is a ray on the same side of a pupil fold as the chief ray?
- :func:`reachable`: does a regular real ray reach a target at all?

:func:`high_na_singlet`, :func:`tma_with_stop_on_m3` and
:func:`random_retrofocus_lenses` give difficult systems to ask them about.

A launch is the tuple ``(x, y, z, L, M, N)`` that ``aim_rays`` returns. The
helpers take arrays of the active backend or NumPy arrays, and return NumPy
arrays. They need float64. Their traces clear the ray records of the surfaces.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

import optiland.backend as be
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.paraxial_path import paraxial_seed_scope
from optiland.rays import RealRays
from optiland.rays.ray_aiming.initialization import get_stop_radius_strategy
from optiland.rays.ray_aiming.parameterization import LaunchParameterization

if TYPE_CHECKING:
    from collections.abc import Iterator

# Launch step of the central differences, in mm or, for a finite object, radians.
_STEP = 1e-6

# Distance of a reachable target from the edge of the region, in stop radii.
_MARGIN = 0.02


def _to_numpy(values) -> np.ndarray:
    return np.asarray(be.to_numpy(values), dtype=float).reshape(-1)


def trace_to_stop(optic, launch, wavelength) -> tuple[np.ndarray, np.ndarray]:
    """Trace launches from the object to the stop, one surface at a time.

    Args:
        optic: The optical system.
        launch: Launch state ``(x, y, z, L, M, N)`` of the rays.
        wavelength: Wavelength in micrometers.

    Returns:
        The x and y of each ray in the local frame of the stop surface, NaN for a
        ray that does not get there.
    """
    state = [_to_numpy(v) for v in launch]
    if be.get_backend() == "torch":
        import torch

        # The tests run with gradients on, and a graph of a dense scan needs GBs.
        no_graph = torch.no_grad()
    else:
        no_graph = contextlib.nullcontext()
    with no_graph:
        rays = RealRays(*state, np.ones_like(state[0]), wavelength)
        first = 1 if optic.object_surface.is_infinite else 0
        stop = optic.surfaces.stop_index
        for index in range(first, stop + 1):
            optic.surfaces[index].trace(rays, record=False)
        optic.surfaces[stop].geometry.cs.localize(rays)
        return _to_numpy(rays.x), _to_numpy(rays.y)


def robust_stop_radius(optic) -> float:
    """Stop radius in mm that ``"robust"`` aims the pupil coordinates at."""
    with paraxial_seed_scope():
        radius = get_stop_radius_strategy(optic, "robust").calculate_stop_radius()
    return float(_to_numpy(be.array(radius))[0])


def stop_miss(optic, launch, wavelength, targets) -> np.ndarray:
    """Distance on the stop between where rays land and where they should.

    Args:
        optic: The optical system.
        launch: Launch state ``(x, y, z, L, M, N)`` of the rays.
        wavelength: Wavelength in micrometers.
        targets: Target ``(x, y)`` of the rays in the local frame of the stop, in mm.

    Returns:
        The distance in mm, NaN for a ray that does not reach the stop.
    """
    x_hit, y_hit = trace_to_stop(optic, launch, wavelength)
    x, y = map(_to_numpy, targets)
    return np.hypot(x_hit - x, y_hit - y)


class _LaunchChart:
    """The launches of one field as points ``(xi, eta)`` around its chief ray."""

    def __init__(self, optic, chief, wavelength) -> None:
        self.optic = optic
        self.wavelength = wavelength
        self.chief = [_to_numpy(v)[:1] for v in chief]
        param = LaunchParameterization.for_optic(
            optic, bool(optic.object_surface.is_infinite)
        )
        self._bound = param.bind(*(be.array(v) for v in self.chief))

    def _launch(self, xi, eta) -> list[np.ndarray]:
        launch = self._bound.launch(be.array(xi), be.array(eta))
        # The fixed components have one entry, that of the chief ray.
        return [np.broadcast_to(_to_numpy(v), xi.shape) for v in launch]

    def trace(self, xi, eta) -> tuple[np.ndarray, np.ndarray]:
        """Local stop coordinates of the launches at ``(xi, eta)``."""
        return trace_to_stop(self.optic, self._launch(xi, eta), self.wavelength)

    def coordinates(self, launch) -> tuple[np.ndarray, np.ndarray]:
        """The ``(xi, eta)`` of launches.

        Raises:
            ValueError: If a launch does not belong to the field of the chief ray.
        """
        launch = [_to_numpy(v) for v in launch]
        xi, eta = map(_to_numpy, self._bound.project(*map(be.array, launch)))
        lost = np.isnan(np.sum(launch, axis=0))
        for given, rebuilt in zip(launch, self._launch(xi, eta), strict=True):
            if not np.allclose(given[~lost], rebuilt[~lost], rtol=1e-9, atol=1e-9):
                raise ValueError("A launch does not belong to the chief ray's field.")
        return xi, eta

    def determinant(self, xi, eta) -> np.ndarray:
        """``det(d stop / d launch)`` at ``(xi, eta)``, from finite differences."""
        n = len(xi)
        step = _STEP * np.repeat([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], n, axis=0)
        hits = self.trace(np.tile(xi, 5) + step[:, 0], np.tile(eta, 5) + step[:, 1])
        (x_xi, x_eta), (y_xi, y_eta) = (self._slopes(h.reshape(5, n)) for h in hits)
        return x_xi * y_eta - x_eta * y_xi

    @staticmethod
    def _slopes(hit) -> tuple[np.ndarray, np.ndarray]:
        """Slopes of one stop coordinate along xi and eta."""

        def slope(plus, minus):
            central = (plus - minus) / (2 * _STEP)
            # At the edge of the reachable region one neighbor can be lost.
            one_sided = np.where(np.isnan(minus), plus - hit[0], hit[0] - minus)
            return np.where(np.isnan(central), one_sided / _STEP, central)

        return slope(hit[1], hit[2]), slope(hit[3], hit[4])


def fold_ratio(optic, launch, chief, wavelength) -> np.ndarray:
    """``det(d stop / d launch)`` of each ray relative to that of the chief ray.

    The pupil folds where the determinant goes through zero: two launches then
    reach the same point of the stop. A negative value marks a ray from behind
    the fold. A ray behind two folds has a positive value again.

    Args:
        optic: The optical system.
        launch: Launch state ``(x, y, z, L, M, N)`` of rays of one field.
        chief: Launch state of the ray of that field through the stop center.
        wavelength: Wavelength in micrometers.

    Returns:
        The ratio, NaN for a lost ray.

    Raises:
        ValueError: If a launch does not belong to the field of the chief ray, or
            for an object at infinity does not start in the same plane.
    """
    chart = _LaunchChart(optic, chief, wavelength)
    origin = np.zeros(1)
    return chart.determinant(*chart.coordinates(launch)) / chart.determinant(
        origin, origin
    )


def _regular_region(chart, box, n, sign, limit) -> tuple[np.ndarray, ...]:
    """Trace a launch grid and find the rays that are regular like the chief ray.

    These are the rays that land within ``limit`` of the stop center, have a
    determinant of the given sign, and connect to the chief ray through such rays.

    Returns:
        The grid lines ``xi`` and ``eta``, the hits ``x`` and ``y`` on the stop,
        and the mask of the regular rays.
    """
    xi, eta = np.linspace(*box[0], n), np.linspace(*box[1], n)
    grid = np.meshgrid(xi, eta, indexing="ij")
    x, y = (h.reshape(n, n) for h in chart.trace(*(g.ravel() for g in grid)))
    x_xi, x_eta = np.gradient(x, xi, eta)
    y_xi, y_eta = np.gradient(y, xi, eta)
    regular = (x_xi * y_eta - x_eta * y_xi) * sign > 0
    regular &= np.hypot(x, y) < limit
    labels, _ = ndimage.label(regular)
    own = labels[np.abs(xi).argmin(), np.abs(eta).argmin()]
    if own == 0:
        raise ValueError("The chief ray does not pass near the stop center.")
    return xi, eta, x, y, labels == own


def reachable(optic, chief, wavelength, targets, radius: float) -> np.ndarray:
    """Which targets on the stop a regular real ray reaches, from a dense scan.

    The scan traces a grid of launches around the chief ray and solves nothing. A
    target counts as reached when regular real rays land on it and all around it,
    at least 2% of the stop radius away. The answer is on the safe side: a target
    between 2% and 4% from the edge of the reachable region can get False.

    Args:
        optic: The optical system.
        chief: Launch state ``(x, y, z, L, M, N)`` of the ray of the field through
            the stop center.
        wavelength: Wavelength in micrometers.
        targets: Targets ``(x, y)`` in the local frame of the stop, in mm.
        radius: Stop radius in mm.

    Returns:
        One bool per target.

    Raises:
        ValueError: If the chief ray does not pass the stop center, or the region
            has no edge.
    """
    chart = _LaunchChart(optic, chief, wavelength)
    origin = np.zeros(1)
    det = chart.determinant(origin, origin)[0]
    limit = 1.1 * radius
    half = 2 * radius / np.sqrt(abs(det))
    for _ in range(10):
        box = ((-half, half), (-half, half))
        xi, eta, *_, region = _regular_region(chart, box, 101, np.sign(det), limit)
        rows, cols = np.flatnonzero(region.any(axis=1)), np.flatnonzero(region.any(0))
        if min(rows[0], cols[0]) > 1 and max(rows[-1], cols[-1]) < 99:
            break
        half *= 2
    else:
        raise ValueError("The scan did not find the edge of the reachable region.")
    # A regular ray has regular neighbors, so the region ends in the second cell.
    box = (xi[rows[[0, -1]] + [-2, 2]], eta[cols[[0, -1]] + [-2, 2]])
    *_, x_hit, y_hit, region = _regular_region(chart, box, 301, np.sign(det), limit)

    # A ray within half a margin of each point of a ring of 1.5 margins is at least
    # one margin away from the target.
    margin = _MARGIN * radius
    angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    ring = 1.5 * margin * np.stack([np.cos(angles), np.sin(angles)], axis=-1)
    ring = np.concatenate([np.zeros((1, 2)), ring])
    points = np.stack([_to_numpy(v) for v in targets], axis=-1)
    tree = cKDTree(np.stack([x_hit[region], y_hit[region]], axis=-1))
    distance, _ = tree.query(points[:, None] + ring)
    return (distance < 0.5 * margin).all(axis=1)


def high_na_singlet(object_na: float) -> Optic:
    """A plano-convex singlet close to its object, with the stop behind it.

    On axis the height on the stop turns back at 6.92 mm, for a ray of NA 0.724:
    the marginal ray of a larger NA comes from behind a fold. Above NA 0.774 it is
    totally reflected and does not reach the stop.
    """
    optic = Optic(name="high NA singlet")
    optic.surfaces.add(index=0, thickness=6.0)
    optic.surfaces.add(
        index=1, radius=np.inf, thickness=5.0, material=IdealMaterial(n=1.6)
    )
    optic.surfaces.add(index=2, radius=-8.0, thickness=1.0)
    optic.surfaces.add(index=3, thickness=20.0, is_stop=True)
    optic.surfaces.add(index=4)
    optic.set_aperture("objectNA", object_na)
    optic.fields.set_type("object_height")
    optic.fields.add(y=0.0)
    optic.fields.add(y=1.0)
    optic.wavelengths.add(value=0.55, is_primary=True)
    return optic


def tma_with_stop_on_m3() -> Optic:
    """The freeform three-mirror anastigmat of the gallery, its stop moved to M3."""
    # (radius, conic, thickness, tilt about x, decenter in y), coefficients in 1e-5
    mirrors = [
        (
            (-99.9773, 2.35645e-06, -20.0003, -0.261801, 0.0),
            [
                [2.05790534, -2.04095791, 4.55045366, 1.47183545],
                [3.64010850e-3, -0.918266382, 3.12457789e-2, -3.43010757e-3],
                [-11.8212287, 0.297963986, -0.131354947, 7.34797747e-2],
                [-0.109979245, 8.55358588e-2, -3.94583506e-2, -5.01115270e-3],
            ],
        ),
        (
            (-100.019, -2.21455e-07, 20.0003, -0.174532, -11.5),
            [
                [-2.05802662, 2.05376130, -2.91883756, 4.01274602],
                [-2.94473576e-3, -0.163268440, -0.535655902, -1.50920309],
                [4.87006021, -1.70308923, 2.12362562, 1.51092539],
                [-1.04657810, -2.25376153, -0.802314506, 0.302373985],
            ],
        ),
        (
            (-99.9774, 5.32063e-08, -20.0003, -0.0174547, -15.0),
            [
                [2.05787912, -2.05604065, 2.54616632, -3.62841214],
                [6.24577550e-5, 1.09936457e-2, -0.269199040, -1.05068667],
                [-3.28005504, 1.88336844, -3.34058539, 0.493261709],
                [6.09659324e-2, -0.158589636, -1.16163570, -2.26243673],
            ],
        ),
    ]
    optic = Optic(name="TMA, stop on M3")
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    for index, (shape, coefficients) in enumerate(mirrors, start=1):
        radius, conic, thickness, rx, dy = shape
        optic.surfaces.add(
            index=index,
            surface_type="polynomial",
            radius=radius,
            conic=conic,
            thickness=thickness,
            rx=rx,
            dy=dy,
            material="mirror",
            coefficients=1e-5 * np.array(coefficients),
            is_stop=(index == 3),
        )
    optic.surfaces.add(index=4, dy=-19.3)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    for angle in (0.0, 1.5, -1.5):
        optic.fields.add(y=angle)
    optic.wavelengths.add(value=0.587, is_primary=True)
    return optic


def _retrofocus_lens(rng: np.random.Generator) -> Optic:
    """A lens of negative front elements, a stop and a positive rear group."""
    glass = {name: IdealMaterial(n=rng.uniform(1.5, 1.75)) for name in "abcde"}
    rows = [
        # radius, thickness, material
        (rng.uniform(30, 100), rng.uniform(1.5, 2.5), glass["a"]),
        (rng.uniform(9, 14), rng.uniform(6, 10), "air"),
        (rng.uniform(50, 200), rng.uniform(1.0, 2.0), glass["b"]),
        (rng.uniform(10, 18), rng.uniform(5, 12), "air"),
        (rng.uniform(15, 30), rng.uniform(3, 6), glass["c"]),
        (-rng.uniform(20, 60), rng.uniform(1, 4), "air"),
        (np.inf, rng.uniform(0.5, 2), "air"),
        (-rng.uniform(20, 200), rng.uniform(2, 3), glass["d"]),
        (-rng.uniform(10, 16), 0.2, "air"),
        (rng.uniform(18, 40), rng.uniform(2, 4), glass["e"]),
        (-rng.uniform(18, 40), 20.0, "air"),
        (np.inf, 0.0, "air"),
    ]
    optic = Optic(name="random retrofocus")
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    for index, (radius, thickness, material) in enumerate(rows, start=1):
        optic.surfaces.add(
            index=index,
            radius=radius,
            thickness=thickness,
            material=material,
            is_stop=(index == 7),
        )
    optic.set_aperture("imageFNO", rng.uniform(2.0, 4.0))
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=rng.uniform(45.0, 75.0))
    optic.wavelengths.add(value=0.55, is_primary=True)
    return optic


def _outer_field_reaches_stop_center(optic) -> bool:
    """Whether a real ray of the outer field passes through the stop center.

    A fan of parallel rays across the front of the lens decides it. The height on
    the stop then changes its sign between two rays.
    """
    angle = np.radians(float(optic.fields.max_field))
    y = np.linspace(-100, 100, 2001)
    ones = np.ones_like(y)
    # The rays cross the plane of the first vertex at y, and start 200 mm before.
    launch = (
        0 * ones,
        y - 200 * np.tan(angle),
        -200 * ones,
        0 * ones,
        np.sin(angle) * ones,
        np.cos(angle) * ones,
    )
    _, height = trace_to_stop(optic, launch, optic.primary_wavelength)
    height = height[~np.isnan(height)]
    return bool(np.any(height < 0) and np.any(height > 0))


def random_retrofocus_lenses(count: int, seed: int = 0) -> Iterator[Optic]:
    """Random retrofocus lenses with an outer field angle of 45 to 75 degrees.

    Every lens is one that a real ray of its outer field crosses through the stop
    center, so an aimer has no excuse to raise on it. A smaller ``count`` gives
    the first lenses of a larger one.

    Args:
        count: Number of lenses.
        seed: Seed of the random generator.

    Yields:
        The lenses, each with the fields 0 and the outer angle along y.
    """
    rng = np.random.default_rng(seed)
    while count:
        optic = _retrofocus_lens(rng)
        if _outer_field_reaches_stop_center(optic):
            count -= 1
            yield optic
