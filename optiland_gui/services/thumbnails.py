"""Lens thumbnails for the Home page.

Thumbnails are rendered on a single low-priority worker thread. The worker
builds the optic, traces a handful of rays and paints the lens outline with
``QPainter`` into a ``QImage`` using colours from the design tokens. It never
creates a ``QPixmap``, a widget or a matplotlib figure: only ``QImage`` is safe
off the GUI thread. The GUI thread converts the finished image to a pixmap.

Images are cached on disk under ``CacheLocation/thumbnails`` (PNG plus a JSON
sidecar with the one-line spec). The cache keeps the 200 most recently used
entries. Keys are:

* file sources: ``sha1(file bytes)`` + mode + palette;
* gallery samples: ``sha1(class qualname + optiland.__version__)`` + mode +
  palette.

Example:
    >>> service = ThumbnailService()
    >>> service.thumbnailReady.connect(on_ready)
    >>> service.request(ThumbnailSource.for_file("design.json"), "dark", "A")
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import (
    QObject,
    QPointF,
    QRunnable,
    QStandardPaths,
    Qt,
    QThread,
    QThreadPool,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPolygonF

from optiland_gui.theme.engine import parse_color
from optiland_gui.theme.tokens import resolve_tokens

logger = logging.getLogger(__name__)

#: Logical thumbnail size in px (rendered at :data:`DEVICE_RATIO` times this).
THUMB_WIDTH = 320
THUMB_HEIGHT = 180
DEVICE_RATIO = 2

#: Maximum number of cached thumbnails kept on disk.
CACHE_LIMIT = 200

#: Result statuses of a thumbnail job.
OK = "ok"
MISSING = "missing"
CORRUPT = "corrupt"
FAILED = "failed"


@dataclass(frozen=True)
class ThumbnailSource:
    """Where a thumbnail comes from.

    Attributes:
        kind: ``"file"`` (an Optiland JSON path) or ``"sample"``.
        ident: The path, or ``"module:ClassName"`` for a sample class.
    """

    kind: str
    ident: str

    @classmethod
    def for_file(cls, path: str) -> ThumbnailSource:
        """Return a file source for *path*."""
        return cls("file", path)

    @classmethod
    def for_sample(cls, optic_class: type) -> ThumbnailSource:
        """Return a sample source for a gallery class."""
        return cls("sample", f"{optic_class.__module__}:{optic_class.__qualname__}")


@dataclass(frozen=True)
class ThumbnailResult:
    """Outcome of one job.

    Attributes:
        source: The request this answers.
        mode: ``"dark"`` or ``"light"``.
        palette: Palette name.
        status: One of :data:`OK`, :data:`MISSING`, :data:`CORRUPT`, :data:`FAILED`.
        image: The rendered ``QImage`` (``None`` unless ``status == OK``).
        spec: One line such as ``"EFL 50.0 mm · F/5.0 · 0.0-20.0° field"``.
        message: Error text for non-OK results.
    """

    source: ThumbnailSource
    mode: str
    palette: str
    status: str
    image: QImage | None = None
    spec: str = ""
    message: str = ""


# ---------------------------------------------------------------------------
# Keys and cache
# ---------------------------------------------------------------------------
def _optiland_version() -> str:
    import optiland

    return str(getattr(optiland, "__version__", "0"))


def thumbnail_key(identity: bytes, mode: str, palette: str) -> str:
    """Return the cache key for a source identity.

    Args:
        identity: File bytes (recent files) or ``qualname + version`` encoded
            (gallery samples).
        mode: ``"dark"`` or ``"light"``.
        palette: Palette name.

    Returns:
        A file-name-safe key, stable across runs.
    """
    return f"{hashlib.sha1(identity).hexdigest()}_{mode}_{palette}"


def sample_identity(qualified_name: str) -> bytes:
    """Return the identity bytes of a gallery sample."""
    return f"{qualified_name}@{_optiland_version()}".encode()


def default_cache_dir() -> Path:
    """Return ``CacheLocation/thumbnails``."""
    base = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.CacheLocation
    )
    return Path(base or os.path.join(os.path.expanduser("~"), ".cache")) / "thumbnails"


class ThumbnailCache:
    """Disk cache of PNG thumbnails with a least-recently-used limit."""

    def __init__(self, directory: Path | None = None, limit: int = CACHE_LIMIT) -> None:
        """Create the cache.

        Args:
            directory: Cache folder; defaults to :func:`default_cache_dir`.
            limit: Maximum number of entries kept.
        """
        self.directory = Path(directory) if directory else default_cache_dir()
        self.limit = int(limit)

    def _png(self, key: str) -> Path:
        return self.directory / f"{key}.png"

    def _meta(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def get(self, key: str) -> tuple[QImage, str] | None:
        """Return ``(image, spec)`` for *key* and mark it recently used."""
        png = self._png(key)
        try:
            image = QImage(str(png))
            if image.isNull():
                return None
            spec = ""
            if self._meta(key).exists():
                spec = json.loads(self._meta(key).read_text("utf-8")).get("spec", "")
            os.utime(png, None)
        except (OSError, ValueError):
            return None
        image.setDevicePixelRatio(DEVICE_RATIO)
        return image, spec

    def put(self, key: str, image: QImage, spec: str) -> None:
        """Store a thumbnail, then evict the least recently used entries."""
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            image.save(str(self._png(key)), "PNG")
            self._meta(key).write_text(json.dumps({"spec": spec}), "utf-8")
            self.prune()
        except OSError as exc:
            logger.debug("Thumbnail cache write failed: %s", exc)

    def prune(self) -> None:
        """Delete the oldest entries beyond :attr:`limit`."""
        try:
            files = sorted(
                self.directory.glob("*.png"), key=lambda p: p.stat().st_mtime
            )
        except OSError:
            return
        for png in files[: max(0, len(files) - self.limit)]:
            for path in (png, png.with_suffix(".json")):
                with contextlib.suppress(OSError):
                    path.unlink()

    def count(self) -> int:
        """Return the number of cached thumbnails."""
        return len(list(self.directory.glob("*.png"))) if self.directory.exists() else 0


# ---------------------------------------------------------------------------
# Rendering (worker thread: QImage / QPainter only)
# ---------------------------------------------------------------------------
def spec_line(optic: Any) -> str:
    """Return a one-line summary: EFL, F/# and maximum field.

    Args:
        optic: A built :class:`~optiland.optic.Optic`.

    Returns:
        Text such as ``"EFL 50.0 mm · F/5.0 · field 20.0°"``; parts that cannot
        be computed are left out.
    """
    parts: list[str] = []
    with contextlib.suppress(Exception):  # the spec is decoration; never fail a card
        parts.append(f"EFL {float(optic.paraxial.f2()):.1f} mm")
    with contextlib.suppress(Exception):
        parts.append(f"F/{float(optic.paraxial.FNO()):.1f}")
    try:
        field = float(max(abs(optic.fields.max_y_field), abs(optic.fields.max_x_field)))
        kind = type(optic.fields.field_definition).__name__.lower()
        unit = "\u00b0" if "angle" in kind else " mm"
        parts.append(f"field {field:.1f}{unit}")
    except Exception:
        logger.debug("No field value.", exc_info=True)
    return " · ".join(parts)


def _geometry(optic):
    """Return surface vertices, semi-heights and traced ray paths (numpy)."""
    import numpy as np

    import optiland.backend as be

    surfaces = optic.surfaces
    wavelength = optic.primary_wavelength
    paths: list[tuple[np.ndarray, np.ndarray]] = []
    heights = np.zeros(surfaces.num_surfaces)
    for hy in (0.0, 1.0):
        optic.trace(
            Hx=0.0,
            Hy=hy,
            wavelength=wavelength,
            num_rays=5,
            distribution="line_y",
        )
        z = be.to_numpy(surfaces.z)
        y = be.to_numpy(surfaces.y)
        heights = np.maximum(heights, np.nanmax(np.abs(np.nan_to_num(y)), axis=1))
        for column in range(y.shape[1]):
            paths.append((z[:, column].copy(), y[:, column].copy()))
    vertices = np.array(
        [float(be.to_numpy(s.geometry.cs.z)) for s in surfaces.surfaces]
    )
    return vertices, heights, paths


def render_optic_image(
    optic: Any,
    tokens: dict[str, str],
    width: int = THUMB_WIDTH,
    height: int = THUMB_HEIGHT,
) -> QImage:
    """Paint a 2D layout of *optic* into a ``QImage``.

    Only thread-safe Qt classes are used (``QImage``, ``QPainter``,
    ``QColor``), so this may run on a worker thread.

    Args:
        optic: A built optic.
        tokens: Resolved design tokens (see ``resolve_tokens``).
        width: Logical width in px.
        height: Logical height in px.

    Returns:
        An ARGB image of ``width * 2`` by ``height * 2`` px with device pixel
        ratio 2.
    """
    import numpy as np

    vertices, heights, paths = _geometry(optic)
    surfaces = optic.surfaces.surfaces
    first = 1 if len(surfaces) > 2 else 0
    z_all = [p[0][first:] for p in paths]
    finite = np.concatenate([z[np.isfinite(z)] for z in z_all])
    z0, z1 = float(finite.min()), float(finite.max())
    y_max = max(float(np.nanmax(heights[first:])), 1e-6)
    margin = 14.0
    scale = min(
        (width - 2 * margin) / max(z1 - z0, 1e-6),
        (height - 2 * margin) / (2 * y_max),
    )
    cx = width / 2 - scale * (z0 + z1) / 2
    cy = height / 2

    def point(z: float, y: float) -> QPointF:
        return QPointF(cx + scale * z, cy - scale * y)

    image = QImage(
        width * DEVICE_RATIO,
        height * DEVICE_RATIO,
        QImage.Format.Format_ARGB32_Premultiplied,
    )
    image.setDevicePixelRatio(DEVICE_RATIO)
    image.fill(parse_color(tokens["surface-2"]))
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        axis = parse_color(tokens["border"])
        painter.setPen(QPen(axis, 1, Qt.PenStyle.DashLine))
        painter.drawLine(point(z0, 0.0), point(z1, 0.0))

        fill = parse_color(tokens["accent-muted"])
        edge = parse_color(tokens["text-secondary"])
        painter.setPen(QPen(edge, 1.2))
        painter.setBrush(fill)
        for index in range(first, len(surfaces) - 1):
            front, rear = surfaces[index], surfaces[index + 1]
            if not _is_glass(front, optic):
                continue
            half = max(heights[index], heights[index + 1])
            if not np.isfinite(half) or half <= 0:
                continue
            ys = np.linspace(-half, half, 25)
            outline = QPolygonF()
            for y in ys:
                outline.append(point(vertices[index] + _sag(front, y), y))
            for y in ys[::-1]:
                outline.append(point(vertices[index + 1] + _sag(rear, y), y))
            painter.drawPolygon(outline)

        ray_color = parse_color(tokens["live"])
        ray_color.setAlpha(190)
        painter.setPen(QPen(ray_color, 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for zs, ys in paths:
            line = QPainterPath()
            started = False
            for zv, yv in zip(zs[first:], ys[first:], strict=False):
                if not (np.isfinite(zv) and np.isfinite(yv)):
                    continue
                if started:
                    line.lineTo(point(zv, yv))
                else:
                    line.moveTo(point(zv, yv))
                    started = True
            painter.drawPath(line)
    finally:
        painter.end()
    return image


def _sag(surface, y: float) -> float:
    import optiland.backend as be

    try:
        return float(be.to_numpy(surface.geometry.sag(0.0, y)))
    except Exception:
        logger.debug("No sag at the edge.", exc_info=True)
        return 0.0


def _is_glass(surface, optic) -> bool:
    """Return ``True`` when the medium after *surface* is denser than air."""
    import numpy as np

    import optiland.backend as be

    try:
        index = float(
            np.ravel(be.to_numpy(surface.material_post.n(optic.primary_wavelength)))[0]
        )
    except Exception:
        logger.debug("No refractive index.", exc_info=True)
        return False
    return index > 1.0001


def placeholder_image(tokens: dict[str, str]) -> QImage:
    """Return a plain tile used while no rendered thumbnail exists."""
    image = QImage(
        THUMB_WIDTH * DEVICE_RATIO,
        THUMB_HEIGHT * DEVICE_RATIO,
        QImage.Format.Format_ARGB32_Premultiplied,
    )
    image.setDevicePixelRatio(DEVICE_RATIO)
    image.fill(QColor(parse_color(tokens["surface-2"])))
    return image


# ---------------------------------------------------------------------------
# Worker and service
# ---------------------------------------------------------------------------
def _load_source(source: ThumbnailSource, mode: str, palette: str):
    """Return ``(identity bytes, builder)`` for *source*; raises on failure."""
    if source.kind == "sample":
        module, _, name = source.ident.partition(":")
        cls = getattr(importlib.import_module(module), name)
        return sample_identity(source.ident), cls
    with open(source.ident, "rb") as handle:
        data = handle.read()

    def build():
        from optiland.optic import Optic

        return Optic.from_dict(json.loads(data))

    return data, build


def run_job(
    source: ThumbnailSource, mode: str, palette: str, cache: ThumbnailCache
) -> ThumbnailResult:
    """Produce a thumbnail (cache first). Safe to call on a worker thread.

    Args:
        source: What to render.
        mode: ``"dark"`` or ``"light"``.
        palette: Palette name.
        cache: Disk cache to read and update.

    Returns:
        The result; never raises.
    """

    def result(status: str, **extra) -> ThumbnailResult:
        return ThumbnailResult(source, mode, palette, status, **extra)

    try:
        identity, build = _load_source(source, mode, palette)
    except FileNotFoundError as exc:
        return result(MISSING, message=str(exc))
    except OSError as exc:
        return result(MISSING, message=str(exc))
    except Exception as exc:
        logger.debug(
            "Thumbnail source %s unusable: %s", source.ident, exc, exc_info=True
        )
        return result(FAILED, message=str(exc))
    key = thumbnail_key(identity, mode, palette)
    cached = cache.get(key)
    if cached is not None:
        return result(OK, image=cached[0], spec=cached[1])
    try:
        optic = build()
    except Exception as exc:
        logger.debug(
            "Thumbnail build failed for %s: %s", source.ident, exc, exc_info=True
        )
        return result(CORRUPT if source.kind == "file" else FAILED, message=str(exc))
    try:
        image = render_optic_image(optic, resolve_tokens(mode, palette))
        spec = spec_line(optic)
    except Exception as exc:
        logger.debug(
            "Thumbnail render failed for %s: %s", source.ident, exc, exc_info=True
        )
        return result(FAILED, message=str(exc))
    cache.put(key, image, spec)
    return result(OK, image=image, spec=spec)


class _Emitter(QObject):
    """Carries a finished result from a worker thread to the service."""

    done = Signal(object)


class _Job(QRunnable):
    """One render job; reports through an emitter that outlives the service."""

    def __init__(
        self, emitter: _Emitter, cache: ThumbnailCache, source, mode, palette
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._emitter = emitter
        self._cache = cache
        self._args = (source, mode, palette)

    def run(self) -> None:
        """Render, then emit unless the service is already gone."""
        outcome = run_job(*self._args, self._cache)
        try:
            self._emitter.done.emit(outcome)
        except RuntimeError:  # emitter deleted during shutdown
            logger.debug("Thumbnail result dropped: service destroyed")


class ThumbnailService(QObject):
    """Renders thumbnails on one low-priority worker thread.

    Attributes:
        thumbnailReady: Emitted (queued, on the GUI thread) with a
            :class:`ThumbnailResult` for every finished job.
    """

    thumbnailReady = Signal(object)

    def __init__(
        self, cache: ThumbnailCache | None = None, parent: QObject | None = None
    ) -> None:
        """Create the service.

        Args:
            cache: Disk cache; defaults to the application cache folder.
            parent: Optional Qt parent.
        """
        super().__init__(parent)
        self.cache = cache or ThumbnailCache()
        self._closed = False
        self._emitter = _Emitter(self)
        self._emitter.done.connect(self._forward)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(1)
        self._pool.setThreadPriority(QThread.Priority.LowPriority)

    def _forward(self, outcome: ThumbnailResult) -> None:
        if not self._closed:
            self.thumbnailReady.emit(outcome)

    def cancel_pending(self) -> None:
        """Drop queued jobs that have not started (e.g. after a theme change)."""
        self._pool.clear()

    def request(self, source: ThumbnailSource, mode: str, palette: str) -> None:
        """Queue a thumbnail job.

        Args:
            source: What to render.
            mode: ``"dark"`` or ``"light"``.
            palette: Palette name.
        """
        if self._closed:
            return
        self._pool.start(_Job(self._emitter, self.cache, source, mode, palette), -1)

    def refresh_file(self, path: str, mode: str, palette: str) -> None:
        """Queue a fresh thumbnail for a file that was just saved.

        Args:
            path: The saved file.
            mode: ``"dark"`` or ``"light"``.
            palette: Palette name.
        """
        self.request(ThumbnailSource.for_file(path), mode, palette)

    def wait(self, timeout_ms: int = 10000) -> bool:
        """Block until the queue is empty (tests only)."""
        return self._pool.waitForDone(timeout_ms)

    def shutdown(self) -> None:
        """Drop queued jobs, wait for the running one and stop emitting."""
        self._closed = True
        self._pool.clear()
        self._pool.waitForDone(3000)
