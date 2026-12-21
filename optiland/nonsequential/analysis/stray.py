"""Ghost analysis and point source transmittance (PST).

:func:`ghost_analysis` converts a sequential lens, ranks its ghost paths by
flux and images each of them. :func:`point_source_transmittance` sweeps a
distant point source over angle and splits the irradiance that reaches the
detector into nominal, ghost and scattered light.

Both classify a detected ray by its path signature (see
:mod:`optiland.nonsequential.paths`): *scatter* if any BSDF scattered it, else
*ghost* if it had at least one Fresnel reflection, else *nominal*. Mirror
reflections alone do not make a ghost, so a telescope's signal is nominal.

Kramer Harrison, 2026
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

import optiland.backend as be
from optiland.backend.utils import to_numpy
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential.components.absorbing import AbsorbingComponent
from optiland.nonsequential.components.base import _get_transform
from optiland.nonsequential.components.geometry.analytic import AnnularPlaneGeometry
from optiland.nonsequential.components.reflective import ReflectiveComponent
from optiland.nonsequential.convert import sequential_to_nonsequential
from optiland.nonsequential.detectors.configs import (
    IrradianceDetectorConfig,
    RayDatabaseConfig,
)
from optiland.nonsequential.ir.scene_ir import SamplingPolicy
from optiland.nonsequential.paths import (
    PathFilter,
    exact_path,
    ghost_order,
    scattered_at,
)
from optiland.nonsequential.results.irradiance_map import IrradianceMap
from optiland.nonsequential.scene import NSQScene
from optiland.nonsequential.signatures import EventType, decode_event
from optiland.nonsequential.sources.base import Spectrum
from optiland.nonsequential.sources.configs import (
    CollimatedSourceConfig,
    PointSourceConfig,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from optiland._types import ScalarOrArrayT
    from optiland.nonsequential.backends.base import TracerBackend
    from optiland.nonsequential.components.base import BaseComponent
    from optiland.nonsequential.paths import PathRow, PathTable
    from optiland.nonsequential.results.ray_database import RayDatabase
    from optiland.nonsequential.tracer import SimulationResult
    from optiland.optic.optic import Optic

NOMINAL: PathFilter = ghost_order(0) & ~scattered_at()
GHOST: PathFilter = ghost_order(min=1) & ~scattered_at()
SCATTER: PathFilter = scattered_at()

# Reflection is sampled with a constant 15 % probability whatever the Fresnel
# reflectance; the ray weights keep the estimate unbiased. On a Cooke triplet
# this gave the lowest error per second for second-order ghosts, ahead of
# plain Fresnel sampling and of ray splitting. Roulette starts late because
# ghosts of coated lenses are faint by nature.
STRAY_SAMPLING = SamplingPolicy(reflect_prob=0.15, rr_start_flux=1e-6)

# PST follows ghosts up to this order. Every further pair of reflections costs
# a factor of about R^2, so higher orders add little.
_PST_MAX_ORDER = 4

# Rays the brightest cell should hold before its irradiance is called a peak.
_PEAK_MIN_RAYS = 100


# ---------------------------------------------------------------------------
# Scene helpers
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _forward_only() -> Iterator[None]:
    """Skip building an autograd graph when the Torch backend is active."""
    if be.get_backend() != "torch":
        yield
        return
    import torch  # noqa: PLC0415

    with torch.no_grad():
        yield


@dataclass(frozen=True)
class _Screen:
    """Placement and size [mm] of a rectangular detector."""

    cs: CoordinateSystem
    width: float
    height: float


def _image_screen(converted: NSQScene) -> _Screen:
    """The image plane of a converted lens, 1.2 times the converter's size.

    The converter's detector ends exactly at the paraxial image height, which
    would cut the image of a full-field point in half.
    """
    screen = converted.detectors[0]
    side = 1.2 * _scalar(screen.width)
    return _Screen(screen.cs, side, side)


def _scalar(value: ScalarOrArrayT) -> float:
    return float(np.squeeze(to_numpy(value)))


def _finite_boxes(scene: NSQScene) -> list[Any]:
    """Bounding boxes of the scene's surfaces, skipping unbounded ones."""
    sides = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
    boxes = [s.bounding_box for s in scene.surfaces]
    return [b for b in boxes if all(math.isfinite(getattr(b, s)) for s in sides)]


def _opening(surface: BaseComponent) -> tuple[np.ndarray, float, float]:
    """Vertex, half-width and extent along z of a surface [mm]."""
    box = surface.bounding_box
    radius = max(box.xmax - box.xmin, box.ymax - box.ymin) / 2.0
    vertex = _get_transform(surface.cs)[0]
    return np.asarray(vertex, np.float64), float(radius), float(box.zmax - box.zmin)


def _converted(optic: Optic) -> NSQScene:
    """Convert a lens and, if it has no mirror, mount its elements.

    The converter creates bare elements floating in air, so a beam wider than
    a small element would pass around it and reach the detector directly. In a
    real lens the barrel blocks that light. Here each element sits in the hole
    of an opaque plate at its edge. Systems with mirrors are left unmounted,
    since a plate could block their folded beam.

    Args:
        optic: The sequential lens.

    Returns:
        The converted scene.
    """
    scene = sequential_to_nonsequential(optic)
    if any(isinstance(s, ReflectiveComponent) for s in scene.surfaces):
        return scene
    screen = scene.detectors[0]
    widest = max(_opening(s)[1] for s in scene.surfaces)
    outer = 10.0 * max(widest, _scalar(screen.width), _scalar(screen.height))
    edges = [s for s in scene.surfaces if s.name.endswith(".edge")]
    for i, edge in enumerate(edges):
        geometry = edge.geometry
        plate = AnnularPlaneGeometry(
            inner_radius=geometry.r_front,
            outer_radius=outer,
            z_offset=(geometry.z_front + geometry.z_back) / 2.0,
        )
        name = f"mount_{i + 1}"
        scene.add_component(name, AbsorbingComponent(edge.cs, plate, name=name))
    return scene


def _entrance(scene: NSQScene) -> tuple[np.ndarray, float, float]:
    """The opening that light travelling toward +z meets first.

    Args:
        scene: A scene with at least one bounded surface.

    Returns:
        ``(center, radius, depth)`` of the frontmost surface: the center of
        its front, its half-width and its extent along z [mm].

    Raises:
        ValueError: If the scene has no bounded surface.
    """
    boxes = _finite_boxes(scene)
    if not boxes:
        raise ValueError("The scene has no bounded component to illuminate.")
    box = min(boxes, key=lambda b: b.zmin)
    center = np.array(
        [(box.xmin + box.xmax) / 2.0, (box.ymin + box.ymax) / 2.0, box.zmin],
        dtype=np.float64,
    )
    radius = max(box.xmax - box.xmin, box.ymax - box.ymin) / 2.0
    return center, float(radius), float(box.zmax - box.zmin)


def _aimed_cs(position: np.ndarray, direction: np.ndarray) -> CoordinateSystem:
    """Coordinate system at ``position`` whose local +z is ``direction``."""
    x, y, z = (float(v) for v in position)
    lx, ly, lz = (float(v) for v in direction / np.linalg.norm(direction))
    return CoordinateSystem(x=x, y=y, z=z, rx=-math.asin(ly), ry=math.atan2(lx, lz))


def _add_beam(
    scene: NSQScene,
    target: np.ndarray,
    direction: np.ndarray,
    radius: float,
    spectrum: Spectrum,
) -> None:
    """Add a 1 W collimated beam through ``target``, starting outside the scene."""
    d = direction / np.linalg.norm(direction)
    corners = np.array(
        [
            (x, y, z)
            for b in _finite_boxes(scene)
            for x in (b.xmin, b.xmax)
            for y in (b.ymin, b.ymax)
            for z in (b.zmin, b.zmax)
        ]
    )
    distance = max(float(np.max((target - corners) @ d)), 0.0) + 1.0
    scene.add_source(
        "beam",
        _aimed_cs(target - distance * d, d),
        CollimatedSourceConfig(
            spectrum=spectrum, total_flux=1.0, aperture_radius=radius
        ),
    )


def _bare_scene(scene: NSQScene) -> NSQScene:
    """A scene sharing the components of ``scene``, with no source or detector."""
    out = NSQScene()
    out.component_registry = scene.component_registry
    policy = scene.sampling_policy
    out.sampling_policy = STRAY_SAMPLING if policy == SamplingPolicy() else policy
    return out


def _path_depth(scene: NSQScene, max_order: int) -> int:
    """Bounce cap that no path with ``max_order`` reflections can reach.

    Between two reflections a ray crosses each optical surface at most once.
    """
    optical = sum(not isinstance(s, AbsorbingComponent) for s in scene.surfaces)
    return max(16, (max_order + 1) * optical + 1)


# ---------------------------------------------------------------------------
# Ghost analysis
# ---------------------------------------------------------------------------


def _draw_images(axes, panels: list[tuple[str, IrradianceMap]], reference: float):
    """Draw irradiance maps over ``reference`` on one shared log scale.

    The scale starts below the 1st percentile of the lit pixels, so faint ones
    stay visible, and spans at most five and a half decades.

    Returns:
        The last ``pcolormesh`` artist, for the color bar.
    """
    from matplotlib import colormaps  # noqa: PLC0415
    from matplotlib.colors import LogNorm  # noqa: PLC0415

    images = [np.asarray(image.irradiance) / reference for _, image in panels]
    lit = np.concatenate([im[im > 0.0] for im in images])
    high = float(lit.max()) if lit.size else 1.0
    low = max(float(np.percentile(lit, 1)), 1e-5 * high) if lit.size else 0.1
    norm = LogNorm(vmin=low / 3.0, vmax=high)
    cmap = colormaps["inferno"]
    mesh = None
    for ax, (title, source), image in zip(axes, panels, images, strict=True):
        mesh = ax.pcolormesh(
            source.x_coords,
            source.y_coords,
            np.ma.masked_less_equal(image, 0.0),
            norm=norm,
            cmap=cmap,
        )
        ax.set_facecolor(cmap(0.0))
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("x [mm]")
        ax.set_ylabel("y [mm]")
    return mesh


@dataclass(frozen=True)
class GhostPath:
    """One ghost of a :class:`GhostReport`.

    Attributes:
        row: The ghost's row in the path ranking (flux, share, error, ...).
        image: Its irradiance on the detector.
        relative_flux: Its detected flux over that of the nominal image.
        peak_irradiance: Its peak irradiance [W/mm^2] for a 1 W beam, taken
            over the finest square cells whose brightest one holds at least
            100 rays, so noise is not mistaken for a peak.
        relative_peak: ``peak_irradiance`` over that of the nominal image. The
            nominal image is often smaller than a pixel, and its peak is then
            the mean over that pixel, so this depends on the pixel size.
        best_focus: Signed distance along the detector normal from the
            detector to the ghost's best focus [mm], negative in front of it.
            It is where the ghost's detected rays have the smallest RMS
            radius; infinite for a collimated ghost, NaN with under 3 rays.
        rms_radius: RMS radius of the ghost on the detector [mm].
    """

    row: PathRow
    image: IrradianceMap
    relative_flux: float
    peak_irradiance: float
    relative_peak: float
    best_focus: float
    rms_radius: float

    @property
    def path(self) -> str:
        """Readable path, e.g. ``"L2.back R, L1.front R"``."""
        return self.row.path

    @property
    def order(self) -> int:
        """Number of Fresnel reflections."""
        return self.row.ghost_order


@dataclass(frozen=True)
class GhostReport:
    """Result of :func:`ghost_analysis`.

    Attributes:
        ghosts: The strongest ghosts, by detected flux.
        nominal: Irradiance of the nominal image.
        nominal_flux: Flux of the nominal image for a 1 W beam [W].
        ranking: The paths that reached the detector, nominal included. Paths
            with more than the requested ``max_order`` may be cut short.
        num_rays: Rays traced per pass.
        reason: Why ``ghosts`` is empty; empty string otherwise.
        scene: The traced scene, for follow-up work.
    """

    ghosts: tuple[GhostPath, ...]
    nominal: IrradianceMap
    nominal_flux: float
    ranking: PathTable
    num_rays: int
    reason: str = ""
    scene: NSQScene | None = field(default=None, repr=False)

    def to_dataframe(self):
        """The ghosts as a pandas ``DataFrame``, one row each."""
        import pandas as pd  # noqa: PLC0415

        return pd.DataFrame(
            [
                {
                    "path": g.path,
                    "order": g.order,
                    "relative_flux": g.relative_flux,
                    "relative_error": g.row.relative_error,
                    "relative_peak": g.relative_peak,
                    "best_focus": g.best_focus,
                    "rms_radius": g.rms_radius,
                    "num_rays": g.row.num_rays,
                }
                for g in self.ghosts
            ]
        )

    def table(self) -> str:
        """Fixed-width text table of the ghosts."""
        if not self.ghosts:
            return f"No ghosts found: {self.reason}"
        lines = [
            f"{'order':>5}  {'rel. flux':>9}  {'rel.err':>7}  {'rel. peak':>9}  "
            f"{'focus [mm]':>10}  {'RMS [mm]':>8}  path"
        ]
        lines += [
            f"{g.order:>5}  {g.relative_flux:>9.2e}  {g.row.relative_error:>7.1%}  "
            f"{g.relative_peak:>9.2e}  {g.best_focus:>10.2f}  {g.rms_radius:>8.3f}  "
            f"{g.path}"
            for g in self.ghosts
        ]
        return "\n".join(lines)

    def plot(self, num_ghosts: int = 5):
        """Plot the nominal image and the strongest ghosts.

        Every panel is relative to the brightest pixel of the nominal image,
        on a logarithmic scale. The ghosts share one scale, separate from the
        nominal one, because they are usually orders of magnitude fainter.

        Args:
            num_ghosts: Number of ghost panels.

        Returns:
            The Matplotlib figure.
        """
        import matplotlib.pyplot as plt  # noqa: PLC0415

        shown = self.ghosts[:num_ghosts]
        cols = min(len(shown) + 1, 3)
        rows = math.ceil((len(shown) + 1) / cols)
        fig, axes = plt.subplots(
            rows,
            cols,
            figsize=(3.6 * cols + 1.0, 3.4 * rows),
            squeeze=False,
            layout="constrained",
        )
        for ax in axes.flat[len(shown) + 1 :]:
            ax.set_axis_off()

        reference = float(np.max(self.nominal.irradiance)) or 1.0
        label = "Irradiance / nominal peak"
        mesh = _draw_images(axes.flat[:1], [("nominal", self.nominal)], reference)
        fig.colorbar(mesh, ax=axes.flat[0], label=label, shrink=0.8)
        if shown:
            ghost_axes = axes.flat[1 : len(shown) + 1]
            panels = [(g.path, g.image) for g in shown]
            mesh = _draw_images(ghost_axes, panels, reference)
            fig.colorbar(mesh, ax=list(ghost_axes), label=label, shrink=0.8)
        return fig


def ghost_analysis(
    optic: Optic,
    *,
    field: tuple[float, float] = (0.0, 0.0),
    wavelength: float | None = None,
    num_rays: int = 1_000_000,
    max_order: int = 2,
    top_k: int = 20,
    detector: str = "image",
    backend: TracerBackend | str | None = "auto",
    seed: int = 0,
    beam_diameter: float | None = None,
    detector_size: float | None = None,
    num_pixels: int = 64,
) -> GhostReport:
    """Find, rank and image the ghosts of a sequential lens.

    The lens is converted with
    :func:`~optiland.nonsequential.convert.sequential_to_nonsequential`
    (coatings included). Unless the system has mirrors, each element is mounted
    in an opaque plate, as a lens barrel would, so no light passes around it.
    The lens is then traced twice with the same seed. The first pass
    ranks every path that reaches the detector. Random numbers are keyed by
    ray id, so the second pass repeats the same rays, and one exact-path
    filter per ghost collects its rays.

    Args:
        optic: The lens.
        field: Normalized field point ``(Hx, Hy)``.
        wavelength: Wavelength [um]; defaults to the primary one.
        num_rays: Rays per pass.
        max_order: Largest number of Fresnel reflections reported.
        top_k: Number of ghosts reported.
        detector: Only ``"image"``, the converted image surface.
        backend: As for :meth:`NSQScene.trace`.
        seed: RNG seed.
        beam_diameter: Diameter of a beam aimed at the center of the entrance
            pupil [mm]. By default the light instead fills the clear aperture
            of the front surface, as real scene light does.
        detector_size: Side of the square detector [mm]. Defaults to 2.4 times
            the paraxial image height, so the edge of the field is on it.
        num_pixels: Pixels along each side of the irradiance images.

    Returns:
        The report. If no ghost was found it says why in ``reason``.

    Raises:
        ConversionError: If the lens cannot be converted.
        ValueError: If ``detector`` is not ``"image"`` or ``max_order`` is
            below 1.

    Warns:
        UserWarning: Uncoated surfaces reflect as bare glass (issued by the
            converter).
    """
    _check_image_only(detector)
    if max_order < 1:
        raise ValueError("max_order must be at least 1.")

    converted = _converted(optic)
    screen = _image_screen(converted)
    if detector_size is not None:
        screen = _Screen(screen.cs, float(detector_size), float(detector_size))
    base = _bare_scene(converted)
    _add_field_source(base, optic, field, wavelength, beam_diameter)
    trace_args = {
        "num_rays": int(num_rays),
        "max_depth": _path_depth(base, max_order),
        "seed": seed,
        "backend": backend,
    }

    size = {"width": screen.width, "height": screen.height}
    base.add_detector(
        "image",
        screen.cs,
        IrradianceDetectorConfig(
            **size,
            num_pixels_x=num_pixels,
            num_pixels_y=num_pixels,
            splat="hard",
            path_filter=NOMINAL,
        ),
    )
    base.add_detector(
        "all",
        screen.cs,
        IrradianceDetectorConfig(**size, num_pixels_x=1, num_pixels_y=1, splat="hard"),
    )
    with _forward_only():
        first = base.trace(paths=True, **trace_args)
    ranking = first.paths.rank("all", top_k=None)
    nominal = first.detectors["image"]
    nominal_flux = nominal.total_flux_float

    chosen = [
        r for r in ranking if 1 <= r.ghost_order <= max_order and not _is_scattered(r)
    ][:top_k]
    report = {
        "nominal": nominal,
        "nominal_flux": nominal_flux,
        "ranking": ranking,
        "num_rays": int(num_rays),
        "scene": base,
    }
    if not chosen:
        return GhostReport(
            ghosts=(), reason=_why_no_ghosts(ranking, max_order), **report
        )

    base.remove_detector("all")
    base.remove_detector("image")
    for i, row in enumerate(chosen):
        base.add_detector(
            f"ghost_{i}",
            screen.cs,
            RayDatabaseConfig(**size, path_filter=exact_path(row)),
        )
    with _forward_only():
        second = base.trace(**trace_args)

    nominal_peak = _peak_irradiance(nominal, nominal.num_rays_hit)
    ghosts = tuple(
        _image_ghost(
            row,
            second.detectors[f"ghost_{i}"],
            screen,
            num_pixels,
            nominal_flux,
            nominal_peak,
            int(num_rays),
        )
        for i, row in enumerate(chosen)
    )
    return GhostReport(ghosts=ghosts, **report)


def _is_scattered(row: PathRow) -> bool:
    scatter = (EventType.SCATTER_R, EventType.SCATTER_T)
    return any(decode_event(code)[1] in scatter for code in row.signature)


def _check_image_only(detector: str) -> None:
    if detector != "image":
        raise ValueError(
            f"detector={detector!r}: a converted lens has only the 'image' detector."
        )


def _why_no_ghosts(ranking: PathTable, max_order: int) -> str:
    if ranking.num_paths == 0:
        return "no ray reached the detector; check the field and the apertures"
    if any(r.ghost_order > max_order for r in ranking):
        return f"only ghosts above max_order={max_order} were found; increase it"
    return "no detected ray had a Fresnel reflection; increase num_rays"


def _add_field_source(
    scene: NSQScene,
    optic: Optic,
    field_point: tuple[float, float],
    wavelength: float | None,
    beam_diameter: float | None,
) -> None:
    """Illuminate the front surface from one field point of the lens."""
    from optiland.fields.field_types import AngleField  # noqa: PLC0415

    if wavelength is None:
        wavelength = _scalar(optic.primary_wavelength)
    spectrum = Spectrum.monochromatic(float(wavelength))
    field_max = _scalar(optic.fields.max_field)
    fx, fy = (float(h) * field_max for h in field_point)

    target, aperture, depth = _opening(scene.surfaces[0])
    if beam_diameter is not None:
        aperture, depth = beam_diameter / 2.0, 0.0
        pupil = _scalar(optic.paraxial.EPL())  # from the first surface
        if math.isfinite(pupil):
            target = target + np.array([0.0, 0.0, pupil])

    if isinstance(optic.fields.field_definition, AngleField):
        tilt = np.tan(np.radians([fx, fy]))
        direction = np.array([tilt[0], tilt[1], 1.0])
        direction /= np.linalg.norm(direction)
        # A tilted beam must also cover the sag of the front surface.
        margin = depth * math.hypot(direction[0], direction[1])
        _add_beam(scene, target, direction, aperture + margin, spectrum)
        return

    # Finite object: the converter accepts object heights only.
    z_object = _scalar(optic.object_surface.geometry.cs.z)
    origin = np.array([fx, fy, z_object])
    to_front = target - origin
    distance = float(np.linalg.norm(to_front))
    scene.add_source(
        "beam",
        _aimed_cs(origin, to_front),
        PointSourceConfig(
            spectrum=spectrum,
            total_flux=1.0,
            half_angle_deg=math.degrees(math.atan2(aperture, distance)),
        ),
    )


def _local_rays(rays: RayDatabase, screen: _Screen) -> tuple[np.ndarray, np.ndarray]:
    """Positions and directions in the detector frame, each shape (N, 3)."""
    translation, rotation = _get_transform(screen.cs)
    positions = np.stack([rays.x, rays.y, rays.z], axis=1) - translation
    directions = np.stack([rays.L, rays.M, rays.N], axis=1)
    return positions @ rotation, directions @ rotation


def _best_focus(
    xy: np.ndarray, slopes: np.ndarray, weights: np.ndarray
) -> tuple[float, float]:
    """Defocus that minimizes the RMS radius, and the RMS radius at zero.

    With positions ``p + z s`` the weighted mean square radius is a parabola
    in ``z``; its vertex is ``-<dp . ds> / <ds . ds>``.

    Args:
        xy: Ray positions on the plane [mm], shape (N, 2).
        slopes: ``(L / N, M / N)`` per ray, shape (N, 2).
        weights: Ray fluxes, shape (N,).

    Returns:
        ``(z, rms)`` [mm].
    """
    if len(xy) < 3 or weights.sum() <= 0.0:
        return math.nan, math.nan
    w = weights / weights.sum()
    dp = xy - w @ xy
    ds = slopes - w @ slopes
    rms = math.sqrt(float(w @ (dp**2).sum(axis=1)))
    spread = float(w @ (ds**2).sum(axis=1))
    if spread < 1e-18:
        return math.inf, rms
    return -float(w @ (dp * ds).sum(axis=1)) / spread, rms


def _peak_irradiance(image: IrradianceMap, num_rays_hit: int) -> float:
    """Peak irradiance over cells coarse enough to be statistically sound.

    Pixels are merged 2 x 2 until the brightest cell holds about
    ``_PEAK_MIN_RAYS`` rays, judged by its effective sample size
    ``flux**2 / flux_sq``.
    """
    if num_rays_hit == 0:
        return 0.0
    flux, flux_sq = np.asarray(image.flux), np.asarray(image.flux_sq)
    pixel = (image.x_coords[1] - image.x_coords[0]) * (
        image.y_coords[1] - image.y_coords[0]
    )
    while True:
        i = np.unravel_index(np.argmax(flux), flux.shape)
        enough = flux[i] ** 2 >= _PEAK_MIN_RAYS * flux_sq[i]
        if enough or min(flux.shape) < 2:
            return float(flux[i] / pixel)
        ny, nx = (n - n % 2 for n in flux.shape)
        flux, flux_sq = (
            a[:ny, :nx].reshape(ny // 2, 2, nx // 2, 2).sum(axis=(1, 3))
            for a in (flux, flux_sq)
        )
        pixel *= 4.0


def _image_ghost(
    row: PathRow,
    rays: RayDatabase,
    screen: _Screen,
    num_pixels: int,
    nominal_flux: float,
    nominal_peak: float,
    num_rays: int,
) -> GhostPath:
    """Image, focus and size of one ghost from its detected rays."""
    positions, directions = _local_rays(rays, screen)
    xy = positions[:, :2]
    focus, rms = _best_focus(xy, directions[:, :2] / directions[:, 2:], rays.flux)

    edges = [
        np.linspace(-side / 2.0, side / 2.0, num_pixels + 1)
        for side in (screen.width, screen.height)
    ]
    flux, flux_sq = (
        np.histogram2d(xy[:, 1], xy[:, 0], bins=(edges[1], edges[0]), weights=w)[0]
        for w in (rays.flux, rays.flux**2)
    )
    pixel = (edges[0][1] - edges[0][0]) * (edges[1][1] - edges[1][0])
    image = IrradianceMap(
        irradiance=flux / pixel,
        x_coords=0.5 * (edges[0][1:] + edges[0][:-1]),
        y_coords=0.5 * (edges[1][1:] + edges[1][:-1]),
        total_flux=float(flux.sum()),
        num_rays_hit=rays.num_rays,
        data=flux.ravel(),
        flux_sq=flux_sq,
        num_rays_launched=num_rays,
    )
    peak = _peak_irradiance(image, rays.num_rays)
    return GhostPath(
        row=row,
        image=image,
        relative_flux=row.flux / nominal_flux if nominal_flux > 0.0 else math.inf,
        peak_irradiance=peak,
        relative_peak=peak / nominal_peak if nominal_peak > 0.0 else math.inf,
        best_focus=focus,
        rms_radius=rms,
    )


# ---------------------------------------------------------------------------
# Point source transmittance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PSTResult:
    """Result of :func:`point_source_transmittance`.

    Every array has one entry per angle. PST is the mean irradiance on the
    detector over the irradiance of the incoming beam on a plane normal to
    it.

    Attributes:
        angles_deg: Angles between the source direction and the z axis [deg].
        azimuth_deg: Azimuth of the source direction [deg].
        nominal: PST of nominal light, the signal of an in-field source.
        ghost: PST of light with at least one Fresnel reflection.
        scatter: PST of light scattered by at least one BSDF.
        nominal_error: Monte Carlo standard error of ``nominal``.
        stray_error: Monte Carlo standard error of ``ghost + scatter``.
    """

    angles_deg: np.ndarray
    azimuth_deg: float
    nominal: np.ndarray
    ghost: np.ndarray
    scatter: np.ndarray
    nominal_error: np.ndarray
    stray_error: np.ndarray

    @property
    def total(self) -> np.ndarray:
        """PST of all light."""
        return self.nominal + self.stray

    @property
    def stray(self) -> np.ndarray:
        """PST of ghosts and scatter, the part that is never signal."""
        return self.ghost + self.scatter

    @property
    def in_field(self) -> np.ndarray:
        """True where nominal light reaches the detector.

        There ``total`` contains signal; read ``stray`` for stray light.
        """
        return self.nominal > 0.0

    def to_dataframe(self):
        """One row per angle, as a pandas ``DataFrame``."""
        import pandas as pd  # noqa: PLC0415

        columns = ("nominal", "ghost", "scatter", "total", "stray", "in_field")
        return pd.DataFrame(
            {
                "angle_deg": self.angles_deg,
                **{c: getattr(self, c) for c in columns},
                "nominal_error": self.nominal_error,
                "stray_error": self.stray_error,
            }
        )

    def plot(self, ax=None):
        """Plot PST against angle on a logarithmic scale.

        Args:
            ax: Matplotlib axes; a new figure is made if ``None``.

        Returns:
            The Matplotlib figure.
        """
        import matplotlib.pyplot as plt  # noqa: PLC0415

        if ax is None:
            _, ax = plt.subplots(layout="constrained")
        curves = (
            ("nominal", self.nominal, {"ls": "--", "color": "0.5"}),
            ("ghost", self.ghost, {"marker": "o", "color": "tab:blue"}),
            ("scatter", self.scatter, {"marker": "s", "color": "tab:orange"}),
        )
        for label, values, style in curves:
            if np.any(values > 0.0):
                shown = np.where(values > 0.0, values, np.nan)
                ax.plot(self.angles_deg, shown, label=label, ms=4, **style)
        ax.set_yscale("log")
        ax.set_xlabel("Source angle [deg]")
        ax.set_ylabel("Point source transmittance")
        ax.grid(True, which="both", alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
        return ax.get_figure()


def point_source_transmittance(
    optic_or_scene: Optic | NSQScene,
    angles_deg: Sequence[float] | np.ndarray,
    *,
    azimuth_deg: float = 0.0,
    detector: str = "image",
    illuminated_radius: float | None = None,
    num_rays: int = 1_000_000,
    backend: TracerBackend | str | None = "auto",
    seed: int = 0,
    wavelength: float | None = None,
) -> PSTResult:
    """Point source transmittance against the angle of a distant source.

    For each angle a collimated beam covers the entrance, and three filtered
    detectors on the detector plane split the light that arrives into nominal,
    ghost and scatter. The scene's own sources are not used, and its other
    detectors are left out.

    Args:
        optic_or_scene: A sequential lens, converted and mounted as in
            :func:`ghost_analysis`, or a scene. A scene is not modified.
        angles_deg: Angles from the z axis [deg], each below 90 in magnitude.
        azimuth_deg: Direction of the tilt: 0 tilts the light's direction
            toward +y, 90 toward +x.
        detector: Name of a rectangular detector of the scene. ``"image"``
            also accepts the only detector of a scene, whatever its name. For
            a lens it is the only choice: a square on the image plane with a
            side of 2.4 times the paraxial image height.
        illuminated_radius: Radius of the beam [mm], centered on the first
            surface of a lens or the front of a scene's frontmost component.
            Defaults to that component's half-width, plus what a tilted beam
            needs to cover its depth. Light must not miss an opening that
            stands behind the frontmost component, so set it for such scenes.
        num_rays: Rays per angle.
        backend: As for :meth:`NSQScene.trace`.
        seed: RNG seed, shared by all angles.
        wavelength: Wavelength [um]. Defaults to the lens's primary one, or to
            the spectrum of the scene's first source.

    Returns:
        PST per angle, split by origin. Ghosts are followed up to fourth
        order; what is left of higher orders is not counted.

    Raises:
        ValueError: If an angle is out of range, the detector is unknown or
            not rectangular, or no wavelength can be inferred.
    """
    angles = np.atleast_1d(np.asarray(angles_deg, dtype=np.float64))
    if np.any(np.abs(angles) >= 90.0):
        raise ValueError("angles_deg must lie strictly between -90 and 90.")

    if isinstance(optic_or_scene, NSQScene):
        source_scene = optic_or_scene
        spectrum = _scene_spectrum(source_scene, wavelength)
        center, radius, depth = _entrance(source_scene)
        screen = _find_screen(source_scene, detector)
    else:
        _check_image_only(detector)
        source_scene = _converted(optic_or_scene)
        screen = _image_screen(source_scene)
        center, radius, depth = _opening(source_scene.surfaces[0])
        if wavelength is None:
            wavelength = _scalar(optic_or_scene.primary_wavelength)
        spectrum = Spectrum.monochromatic(float(wavelength))
    width, height = screen.width, screen.height

    scene = _bare_scene(source_scene)
    parts = {"nominal": NOMINAL, "ghost": GHOST, "scatter": SCATTER}
    for name, path_filter in parts.items():
        scene.add_detector(
            name,
            screen.cs,
            IrradianceDetectorConfig(
                width=width,
                height=height,
                num_pixels_x=1,
                num_pixels_y=1,
                splat="hard",
                path_filter=path_filter,
            ),
        )

    azimuth = math.radians(azimuth_deg)
    values = {name: np.zeros(angles.size) for name in parts}
    variances = {name: np.zeros(angles.size) for name in parts}
    for i, angle in enumerate(np.radians(angles)):
        s = math.sin(angle)
        direction = np.array(
            [s * math.sin(azimuth), s * math.cos(azimuth), math.cos(angle)]
        )
        beam = illuminated_radius
        if beam is None:
            beam = radius + min(depth, radius) * abs(s)
        _add_beam(scene, center, direction, float(beam), spectrum)
        with _forward_only():
            result = scene.trace(
                num_rays=int(num_rays),
                max_depth=_path_depth(scene, _PST_MAX_ORDER),
                seed=seed,
                backend=backend,
            )
        scene.remove_source("beam")
        # E_detector / E_input for a 1 W beam of area pi * beam**2.
        scale = math.pi * float(beam) ** 2 / (width * height)
        _collect_parts(result, scale, i, values, variances)

    return PSTResult(
        angles_deg=angles,
        azimuth_deg=float(azimuth_deg),
        nominal=values["nominal"],
        ghost=values["ghost"],
        scatter=values["scatter"],
        nominal_error=np.sqrt(variances["nominal"]),
        stray_error=np.sqrt(variances["ghost"] + variances["scatter"]),
    )


def _collect_parts(
    result: SimulationResult,
    scale: float,
    index: int,
    values: dict[str, np.ndarray],
    variances: dict[str, np.ndarray],
) -> None:
    """Store one angle's scaled detector fluxes and their variances."""
    for name in values:
        reading = result.detectors[name]
        values[name][index] = scale * reading.total_flux_float
        variances[name][index] = scale**2 * float(np.sum(reading.variance))


def _scene_spectrum(scene: NSQScene, wavelength: float | None) -> Spectrum:
    if wavelength is not None:
        return Spectrum.monochromatic(float(wavelength))
    if not scene.sources:
        raise ValueError("The scene has no source to take a spectrum from; pass one.")
    return scene.sources[0].spectrum


def _find_screen(scene: NSQScene, name: str) -> _Screen:
    """The rectangular detector called ``name`` (see the ``detector`` argument)."""
    names = scene.detector_names
    if name in names:
        screen = scene.detectors[names.index(name)]
    elif name == "image" and len(names) == 1:
        screen = scene.detectors[0]
    else:
        raise ValueError(f"No detector named {name!r}; the scene has {names}.")
    # A ray database keeps its extent on its geometry.
    holder = screen if hasattr(screen, "width") else screen.geometry
    if getattr(holder, "width", None) is None or holder.height is None:
        raise ValueError(f"Detector {name!r} is not rectangular.")
    return _Screen(screen.cs, _scalar(holder.width), _scalar(holder.height))
