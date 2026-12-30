"""Glass library for the GUI: search index, user catalogs, sidecar, embedding.

This module has no Qt dependency except :class:`GlassIndexLoader`. It holds

* :class:`GlassIndex`, a precomputed lowercase index over a glass table with
  a ranked fuzzy search (used by the smart picker),
* readers for the optional per-catalog ``status.yml`` sidecar,
* importers (AGF, refractiveindex.info YAML, CSV) and the writer of
  ``~/.optiland/catalogs/<name>/``,
* helpers that embed non-builtin glass definitions in a lens file and
  register them again, session-scoped, on load.

Glass data comes from ``optiland.materials.GlassTable`` when it exists, else
from a slow path over ``MaterialRegistry`` (see :func:`load_glass_frame`).
"""

from __future__ import annotations

import contextlib
import logging
import math
import pathlib
import re
import threading
import warnings
from dataclasses import dataclass, field
from importlib import resources
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml

from optiland_gui.services.materials_model import (
    WAVELENGTH_C,
    WAVELENGTH_D,
    WAVELENGTH_F,
    GlassKind,
    GlassRef,
    Palette,
    is_builtin_file,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    import pandas as pd

logger = logging.getLogger(__name__)

#: Wavelength of the g line (mercury), in micrometres.
WAVELENGTH_G = 0.4358343

#: Columns the index reads from a glass frame. Others are ignored.
FRAME_COLUMNS = (
    "name",
    "catalog",
    "nd",
    "vd",
    "pgf",
    "dpgf",
    "lambda_min",
    "lambda_max",
)

#: Default result cap of :meth:`GlassIndex.search`.
RESULT_CAP = 50

_ALNUM = "0123456789abcdefghijklmnopqrstuvwxyz"
_BIT = {c: 1 << i for i, c in enumerate(_ALNUM)}
_NON_ALNUM = re.compile(r"[^0-9a-z]")
_FILE_SAFE = re.compile(r"[^0-9A-Za-z._+() -]")


def user_catalogs_root() -> pathlib.Path:
    """Return the folder of the global user glass library.

    Returns:
        ``~/.optiland/catalogs``. It may not exist.
    """
    return pathlib.Path.home() / ".optiland" / "catalogs"


def _squash(text: str) -> str:
    """Lowercase ``text`` and drop everything but letters and digits."""
    return _NON_ALNUM.sub("", text.lower())


def _mask(squashed: str) -> int:
    """Return the bit set of the characters in a squashed string."""
    bits = 0
    for ch in squashed:
        bits |= _BIT.get(ch, 0)
    return bits


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# ---------------------------------------------------------------------------
# Sidecar status
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlassStatus:
    """Optional sidecar facts about one glass.

    Attributes:
        status: Free text status such as ``"preferred"``, or None.
        relative_price: Price relative to a reference glass, or None.
    """

    status: str | None = None
    relative_price: float | None = None

    @property
    def preferred(self) -> bool:
        """Whether the status marks the glass as preferred."""
        return (self.status or "").strip().lower() == "preferred"


def read_status(catalog_dir: str | pathlib.Path) -> dict[str, GlassStatus]:
    """Read ``status.yml`` of one catalog folder.

    The file maps glass names to ``{status, relative_price}`` (optionally
    under a top-level ``glasses`` key). A missing or malformed file gives an
    empty mapping: status is never guessed.

    Args:
        catalog_dir: The catalog folder.

    Returns:
        Statuses keyed by glass name.
    """
    path = pathlib.Path(catalog_dir) / "status.yml"
    if not path.is_file():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    if isinstance(data, dict) and isinstance(data.get("glasses"), dict):
        data = data["glasses"]
    if not isinstance(data, dict):
        return {}
    out: dict[str, GlassStatus] = {}
    for name, entry in data.items():
        if isinstance(entry, str):
            out[str(name)] = GlassStatus(status=entry)
        elif isinstance(entry, dict):
            status = entry.get("status")
            out[str(name)] = GlassStatus(
                status=None if status is None else str(status),
                relative_price=_finite(entry.get("relative_price")),
            )
    return out


def load_statuses(
    root: str | pathlib.Path | None = None,
) -> dict[tuple[str, str], GlassStatus]:
    """Read every catalog sidecar below ``root``.

    Args:
        root: Library folder; defaults to :func:`user_catalogs_root`.

    Returns:
        Statuses keyed by ``(catalog.lower(), name.lower())``.
    """
    base = pathlib.Path(root) if root is not None else user_catalogs_root()
    out: dict[tuple[str, str], GlassStatus] = {}
    if not base.is_dir():
        return out
    for sub in sorted(base.iterdir()):
        if sub.is_dir():
            for name, status in read_status(sub).items():
                out[(sub.name.lower(), name.lower())] = status
    return out


# ---------------------------------------------------------------------------
# Glass frame
# ---------------------------------------------------------------------------


def _normal_line_dpgf(pgf: float, vd: float) -> float:
    """Return PgF minus the standard normal line ``0.6438 - 0.001682 Vd``."""
    return pgf - (0.6438 - 0.001682 * vd)


def _evaluate_file(path: str) -> tuple[np.ndarray, tuple[float, float] | None] | None:
    """Return n at g, F, d, C and the data range of a catalog file, or None."""
    from optiland.materials.dispersion import evaluate_formula
    from optiland.materials.rii import decode_formula, decode_table

    wave = np.array([WAVELENGTH_G, WAVELENGTH_F, WAVELENGTH_D, WAVELENGTH_C])
    data = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))
    for block in (data or {}).get("DATA", []):
        kind = str(block.get("type", ""))
        if kind.startswith("formula "):
            disp = decode_formula(block)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                n = np.asarray(
                    evaluate_formula(disp.formula, list(disp.coefficients), wave),
                    dtype=float,
                )
            return n, disp.wavelength_range_um
        if kind.startswith("tabulated"):
            index, _ = decode_table(block)
            if index is None:
                continue
            w = np.asarray(index.wavelengths_um)
            n = np.interp(wave, w, np.asarray(index.indices))
            return n, (float(w[0]), float(w[-1]))
    return None


def frame_from_registry(
    registry: Any = None, groups: Sequence[str] = ("glass", "user")
) -> pd.DataFrame:
    """Build a glass frame from ``MaterialRegistry`` (slow path).

    Parses every catalog file once (about 9 ms each). Run it in a worker
    thread; see :class:`GlassIndexLoader`.

    Args:
        registry: A ``MaterialRegistry``; defaults to the singleton.
        groups: Registry groups to include.

    Returns:
        A frame with :data:`FRAME_COLUMNS` plus a boolean ``user`` column.
    """
    import pandas as pd

    from optiland.materials.registry import MaterialRegistry

    reg = registry or MaterialRegistry.instance()
    df = reg._get_combined_df()
    root = pathlib.Path(str(resources.files("optiland.database"))) / "data-nk"
    records: list[dict[str, Any]] = []
    for row in df[df["group"].isin(list(groups))].itertuples(index=False):
        path = pathlib.Path(row.filename)
        if not path.is_absolute():
            path = root / path
        rec: dict[str, Any] = {
            "name": str(row.filename_no_ext),
            "catalog": str(row.catalog_dir).lower(),
            "nd": math.nan,
            "vd": math.nan,
            "pgf": math.nan,
            "dpgf": math.nan,
            "lambda_min": _finite(row.min_wavelength) or math.nan,
            "lambda_max": _finite(row.max_wavelength) or math.nan,
            "user": row.group == "user",
        }
        with contextlib.suppress(Exception):
            result = _evaluate_file(str(path))
            if result is not None:
                ng, nf, nd, nc = (float(v) for v in result[0])
                if all(math.isfinite(v) for v in (nf, nd, nc)) and nf != nc:
                    rec["nd"] = nd
                    rec["vd"] = (nd - 1.0) / (nf - nc)
                    if math.isfinite(ng):
                        rec["pgf"] = (ng - nf) / (nf - nc)
                        rec["dpgf"] = _normal_line_dpgf(rec["pgf"], rec["vd"])
        records.append(rec)
    return pd.DataFrame.from_records(records)


def load_glass_frame() -> pd.DataFrame:
    """Return the glass frame: ``GlassTable`` if available, else the registry.

    Returns:
        A frame with (at least) :data:`FRAME_COLUMNS`.
    """
    try:
        from optiland.materials import GlassTable  # type: ignore[attr-defined]

        return GlassTable.load().frame
    except (ImportError, AttributeError):
        return frame_from_registry()


# ---------------------------------------------------------------------------
# Search index
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlassHit:
    """One search result.

    Attributes:
        row: Row number in the index.
        ref: The glass.
        tier: 0 exact, 1 prefix, 2 substring, 3 ignoring punctuation, 4 fuzzy.
        in_palette: Whether the glass is in the palette (True without one).
        lambda_min: Short end of the data range in micrometres, or None.
        lambda_max: Long end of the data range in micrometres, or None.
        status: Sidecar status, or None.
    """

    row: int
    ref: GlassRef
    tier: int
    in_palette: bool
    lambda_min: float | None = None
    lambda_max: float | None = None
    status: GlassStatus | None = None


class GlassIndex:
    """Precomputed lowercase index over a glass frame.

    Args:
        frame: DataFrame with the columns of :data:`FRAME_COLUMNS`. A boolean
            ``user`` column, if present, marks user-catalog glasses.
        user_catalogs: Extra catalog keys that count as user catalogs.
        statuses: Sidecar statuses keyed by ``(catalog.lower(), name.lower())``.
    """

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        user_catalogs: Iterable[str] = (),
        statuses: dict[tuple[str, str], GlassStatus] | None = None,
    ) -> None:
        cols = {c: frame[c].tolist() for c in FRAME_COLUMNS if c in frame.columns}
        n = len(frame)
        self.names: list[str] = [str(v) for v in cols.get("name", [])]
        self.catalogs: list[str] = [
            str(v).lower() for v in cols.get("catalog", [""] * n)
        ]
        nan = [math.nan] * n
        self.nd = np.asarray(cols.get("nd", nan), dtype=float)
        self.vd = np.asarray(cols.get("vd", nan), dtype=float)
        self.dpgf = np.asarray(cols.get("dpgf", nan), dtype=float)
        self.lambda_min = np.asarray(cols.get("lambda_min", nan), dtype=float)
        self.lambda_max = np.asarray(cols.get("lambda_max", nan), dtype=float)
        user_set = {c.lower() for c in user_catalogs}
        flag = frame["user"].tolist() if "user" in frame.columns else [False] * n
        self.is_user = np.asarray(
            [
                bool(f) or c in user_set
                for f, c in zip(flag, self.catalogs, strict=True)
            ],
            dtype=bool,
        )
        self.statuses = statuses or {}

        self._lc = [s.lower() for s in self.names]
        self._squash = [_squash(s) for s in self.names]
        self._mask = np.asarray([_mask(s) for s in self._squash], dtype=np.uint64)
        # Rank of each row by (length, name) for stable tie-breaking.
        order = sorted(range(n), key=lambda i: (len(self._lc[i]), self._lc[i], i))
        self._lex = np.empty(n, dtype=np.int64)
        self._lex[np.asarray(order, dtype=np.int64)] = np.arange(n, dtype=np.int64)
        # Sorted names for prefix range queries.
        self._sorted_rows = np.asarray(
            sorted(range(n), key=lambda i: self._lc[i]), dtype=np.int64
        )
        self._sorted_lc = [self._lc[i] for i in self._sorted_rows.tolist()]
        self._catalog_names = sorted(set(self.catalogs))
        code = {c: i for i, c in enumerate(self._catalog_names)}
        self._cat_code = np.asarray([code[c] for c in self.catalogs], dtype=np.int64)
        self._by_name: dict[str, list[int]] = {}
        for i, key in enumerate(self._lc):
            self._by_name.setdefault(key, []).append(i)
        self._palette_cache: tuple[Any, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.names)

    # -- lookups ------------------------------------------------------------

    def catalog_keys(self) -> list[str]:
        """Return the sorted catalog keys present in the index."""
        return list(self._catalog_names)

    def catalogs_of(self, name: str) -> list[str]:
        """Return the catalogs holding a glass called ``name`` (any case)."""
        rows = self._by_name.get(name.lower(), [])
        return sorted({self.catalogs[i] for i in rows})

    def is_ambiguous(self, name: str) -> bool:
        """Return whether ``name`` exists in more than one catalog."""
        return len(self.catalogs_of(name)) > 1

    def lookup(self, name: str, catalog: str | None = None) -> list[int]:
        """Return the rows of ``name``, restricted to ``catalog`` if given."""
        rows = self._by_name.get(name.lower(), [])
        if catalog is None:
            return list(rows)
        return [i for i in rows if self.catalogs[i] == catalog.lower()]

    def ref_at(self, row: int) -> GlassRef:
        """Return the :class:`GlassRef` of a row."""
        return GlassRef(
            GlassKind.USER if self.is_user[row] else GlassKind.CATALOG,
            self.names[row],
            self.catalogs[row],
            _finite(self.nd[row]),
            _finite(self.vd[row]),
            _finite(self.dpgf[row]),
        )

    def status_of(self, row: int) -> GlassStatus | None:
        """Return the sidecar status of a row, or None."""
        return self.statuses.get((self.catalogs[row], self._lc[row]))

    def hit_at(self, row: int, tier: int, in_palette: bool) -> GlassHit:
        """Return the :class:`GlassHit` of a row."""
        return GlassHit(
            row,
            self.ref_at(row),
            tier,
            in_palette,
            _finite(self.lambda_min[row]),
            _finite(self.lambda_max[row]),
            self.status_of(row),
        )

    # -- palette ------------------------------------------------------------

    def _outside_palette(self, palette: Palette | None) -> np.ndarray:
        """Boolean per row: True when the glass is outside the palette."""
        if palette is None or not palette.catalogs and not palette.include:
            return np.zeros(len(self), dtype=bool)
        key = (palette.catalogs, palette.include, palette.exclude)
        if self._palette_cache is not None and self._palette_cache[0] == key:
            return self._palette_cache[1]
        inside = np.asarray(
            [c in palette.catalogs for c in self._catalog_names], dtype=bool
        )[self._cat_code]
        for name, catalog in palette.include:
            for i in self.lookup(name, catalog):
                inside[i] = True
        for name, catalog in palette.exclude:
            for i in self.lookup(name, catalog):
                inside[i] = False
        outside = ~inside
        self._palette_cache = (key, outside)
        return outside

    def _catalog_rank(self, palette: Palette | None) -> np.ndarray:
        """Per-row rank of the catalog in the palette order."""
        if palette is None:
            return np.zeros(len(self), dtype=np.int64)
        table = np.asarray(
            [palette.catalog_rank(c) for c in self._catalog_names], dtype=np.int64
        )
        return table[self._cat_code]

    # -- search -------------------------------------------------------------

    def search(
        self,
        query: str,
        *,
        palette: Palette | None = None,
        catalog: str | None = None,
        limit: int = RESULT_CAP,
        exact_name: bool = False,
    ) -> list[GlassHit]:
        """Rank glasses against a name query.

        Matching tiers: exact, prefix, substring, substring ignoring
        punctuation (``nbk7`` finds ``N-BK7``), then fuzzy subsequence.
        Palette glasses rank before the others; an exact name match always
        ranks first.

        Args:
            query: Text typed by the user.
            palette: Palette used to rank (None ranks nothing first).
            catalog: Only glasses of this catalog key, or None.
            limit: Maximum number of hits.
            exact_name: Return only glasses named exactly ``query``.

        Returns:
            Hits, best first.
        """
        q = query.strip().lower()
        if not q or not len(self):
            return []
        n = len(self)
        tier = np.full(n, 9, dtype=np.int8)
        if exact_name:
            for i in self._by_name.get(q, []):
                tier[i] = 0
        else:
            self._mark_tiers(q, tier)
        if catalog:
            code = (
                self._catalog_names.index(catalog.lower())
                if catalog.lower() in self._catalog_names
                else -1
            )
            tier[self._cat_code != code] = 9
        rows = np.nonzero(tier < 9)[0]
        if rows.size == 0:
            return []
        outside = self._outside_palette(palette)[rows]
        t = tier[rows].astype(np.int64)
        major = np.where(t == 0, 0, 1 + outside.astype(np.int64))
        key = (
            (major * 8 + t) * 1024 + np.minimum(self._catalog_rank(palette)[rows], 1023)
        ) * (n + 1) + self._lex[rows]
        if rows.size > limit:
            part = np.argpartition(key, limit - 1)[:limit]
            top = part[np.argsort(key[part])]
        else:
            top = np.argsort(key)
        return [self.hit_at(int(rows[k]), int(t[k]), not bool(outside[k])) for k in top]

    def _mark_tiers(self, q: str, tier: np.ndarray) -> None:
        """Fill ``tier`` with the best match tier per row (9 = no match)."""
        lc, sq = self._lc, self._squash
        qs = _squash(q)
        if qs:
            bits = np.uint64(_mask(qs))
            cand = np.nonzero((self._mask & bits) == bits)[0]
        else:
            cand = np.arange(len(lc))
        # Prefix range by bisection over the sorted names.
        import bisect

        lo = bisect.bisect_left(self._sorted_lc, q)
        hi = bisect.bisect_left(self._sorted_lc, q + "￿")
        for row in self._sorted_rows[lo:hi].tolist():
            tier[row] = 0 if lc[row] == q else 1
        # Substring, ignoring punctuation, then fuzzy for what is left.
        for row in cand.tolist():
            if tier[row] <= 3:
                continue
            if q in lc[row]:
                tier[row] = 2
            elif qs and qs in sq[row]:
                tier[row] = 3
        if qs and int((tier < 9).sum()) < RESULT_CAP:
            pattern = re.compile(".*?".join(re.escape(c) for c in qs))
            for row in cand.tolist():
                if tier[row] == 9 and pattern.search(sq[row]):
                    tier[row] = 4

    def nearest(
        self,
        nd: float,
        vd: float,
        *,
        k: int = 8,
        palette: Palette | None = None,
        exclude: tuple[str, str | None] | None = None,
    ) -> list[GlassHit]:
        """Return the glasses closest to ``(nd, vd)``, palette glasses only.

        Without a palette (or with an empty one) every glass is a candidate.

        Args:
            nd: Index at the d line.
            vd: Abbe number.
            k: Number of glasses.
            palette: Palette limiting the candidates.
            exclude: ``(name, catalog)`` of a glass to leave out.

        Returns:
            Hits sorted by distance in the normalized nd-Vd plane.
        """
        ok = np.isfinite(self.nd) & np.isfinite(self.vd)
        outside = self._outside_palette(palette)
        ok &= ~outside
        if exclude is not None:
            for i in self.lookup(exclude[0], exclude[1]):
                ok[i] = False
        rows = np.nonzero(ok)[0]
        if rows.size == 0:
            return []
        dist = np.hypot((self.nd[rows] - nd) / 0.05, (self.vd[rows] - vd) / 20.0)
        order = np.argsort(dist, kind="stable")[:k]
        return [self.hit_at(int(rows[i]), 0, True) for i in order]


class GlassIndexLoader:
    """Build the default :class:`GlassIndex` once, off the calling thread.

    Call :meth:`start`; ``on_ready(index)`` runs on the *loader thread*, so
    connect it to a Qt signal when the result must reach the GUI thread.

    Args:
        on_ready: Callback receiving the finished index.
        frame_loader: Function returning the glass frame.
        root: Library folder for sidecar statuses; defaults to the user's.
    """

    def __init__(
        self,
        on_ready: Callable[[GlassIndex], None],
        frame_loader: Callable[[], pd.DataFrame] = load_glass_frame,
        root: str | pathlib.Path | None = None,
    ) -> None:
        self._on_ready = on_ready
        self._frame_loader = frame_loader
        self._root = root
        self._thread: threading.Thread | None = None
        self.index: GlassIndex | None = None

    def start(self) -> None:
        """Start loading unless already started."""
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def join(self, timeout: float | None = None) -> None:
        """Wait for the loader thread (tests)."""
        if self._thread is not None:
            self._thread.join(timeout)

    def _run(self) -> None:
        frame = self._frame_loader()
        self.index = GlassIndex(frame, statuses=load_statuses(self._root))
        self._on_ready(self.index)


def is_legacy_bare_name(material: Any, index: GlassIndex) -> bool:
    """Return whether a material is a bare-name lookup that is ambiguous.

    True for a catalog ``Material`` created without ``catalog=`` whose name
    exists in more than one catalog of ``index``.

    Args:
        material: An optic material.
        index: The glass index.

    Returns:
        Whether the amber AMBIGUOUS badge applies.
    """
    from optiland.materials import Material

    if not isinstance(material, Material) or getattr(material, "_catalog", None):
        return False
    return index.is_ambiguous(str(material.name))


# ---------------------------------------------------------------------------
# Embedding in lens files
# ---------------------------------------------------------------------------


def definition_dict_from_file(path: str | pathlib.Path) -> dict[str, Any] | None:
    """Return ``definition_to_dict`` of a refractiveindex.info YAML file.

    Args:
        path: The material file.

    Returns:
        The native definition dict, or None when the file holds no supported
        dispersion.
    """
    from optiland.materials.definition import MaterialDefinition, definition_to_dict
    from optiland.materials.rii import decode_formula, decode_table

    data = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8")) or {}
    dispersion = extinction = None
    for block in data.get("DATA", []):
        kind = str(block.get("type", ""))
        if kind.startswith("formula ") and dispersion is None:
            dispersion = decode_formula(block)
        elif kind.startswith("tabulated"):
            index, ext = decode_table(block)
            dispersion = dispersion or index
            extinction = extinction or ext
    if dispersion is None:
        return None
    return definition_to_dict(MaterialDefinition(dispersion, extinction))


def _numbers(values: Iterable[float]) -> str:
    return " ".join(repr(float(v)) for v in values)


def definition_to_rii(definition: dict[str, Any], reference: str) -> dict[str, Any]:
    """Convert a native definition dict to refractiveindex.info YAML data.

    Args:
        definition: Output of ``definition_to_dict``.
        reference: Text for the ``REFERENCE`` field.

    Returns:
        A dict ready for ``yaml.safe_dump`` or ``MaterialRegistry.register``.
    """
    disp = definition["dispersion"]
    ext = definition.get("extinction")
    blocks: list[dict[str, Any]] = []
    if disp["kind"] == "tabulated":
        waves, idx = disp["wavelengths_um"], disp["indices"]
        if ext is not None and list(ext["wavelengths_um"]) == list(waves):
            rows = [
                f"{w!r} {n!r} {k!r}"
                for w, n, k in zip(waves, idx, ext["values"], strict=True)
            ]
            blocks.append({"type": "tabulated nk", "data": "\n".join(rows)})
            ext = None
        else:
            rows = [f"{w!r} {n!r}" for w, n in zip(waves, idx, strict=True)]
            blocks.append({"type": "tabulated n", "data": "\n".join(rows)})
    else:
        block: dict[str, Any] = {
            "type": disp["formula"],
            "coefficients": _numbers(disp["coefficients"]),
        }
        if disp.get("wavelength_range_um"):
            block["wavelength_range"] = _numbers(disp["wavelength_range_um"])
        blocks.append(block)
    if ext is not None:
        rows = [
            f"{w!r} {k!r}"
            for w, k in zip(ext["wavelengths_um"], ext["values"], strict=True)
        ]
        blocks.append({"type": "tabulated k", "data": "\n".join(rows)})
    return {"REFERENCE": reference, "DATA": blocks}


@dataclass
class EmbeddedGlass:
    """A glass definition embedded in a lens file.

    Attributes:
        name: Glass name.
        catalog: Catalog key.
        definition: ``definition_to_dict`` payload.
    """

    name: str
    catalog: str
    definition: dict[str, Any]

    @property
    def key(self) -> str:
        """``"catalog/name"`` key."""
        return f"{self.catalog}/{self.name}"

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON form stored under ``gui.materials.embedded``."""
        return {
            "name": self.name,
            "catalog": self.catalog,
            "definition": self.definition,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EmbeddedGlass:
        """Inverse of :meth:`to_dict`."""
        return cls(str(data["name"]), str(data["catalog"]), dict(data["definition"]))


def collect_embedded(optic: Any) -> list[EmbeddedGlass]:
    """Collect the non-builtin catalog glasses an optic uses.

    Args:
        optic: An ``Optic``.

    Returns:
        One entry per distinct ``(catalog, name)``, in surface order. Glasses
        without a readable definition are skipped.
    """
    from optiland.materials import Material

    found: dict[str, EmbeddedGlass] = {}
    surfaces = getattr(getattr(optic, "surface_group", None), "surfaces", None) or []
    for surface in surfaces:
        for attr in ("material_pre", "material_post"):
            material = getattr(surface, attr, None)
            if not isinstance(material, Material) or is_builtin_file(material):
                continue
            ref = GlassRef.from_material(material)
            if ref.catalog is None:
                continue
            key = f"{ref.catalog}/{ref.name}"
            if key in found:
                continue
            try:
                definition = definition_dict_from_file(material.filename)
            except Exception:
                logger.debug("Material has no definition file.", exc_info=True)
                definition = None
            if definition is not None:
                found[key] = EmbeddedGlass(ref.name, ref.catalog, definition)
    return list(found.values())


@dataclass
class EmbedReport:
    """Outcome of :func:`register_embedded`.

    Attributes:
        registered: Keys newly registered for this session.
        clashes: Keys whose local definition differs; the file's one won.
        present: Keys already available with the same definition.
        failed: ``(key, message)`` of entries that could not be registered.
    """

    registered: list[str] = field(default_factory=list)
    clashes: list[str] = field(default_factory=list)
    present: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)

    @property
    def loaded(self) -> int:
        """Number of custom glasses the file brought in."""
        return len(self.registered) + len(self.clashes)


def _registry_entries(registry: Any, name: str, catalog: str) -> list[dict]:
    df = registry._get_combined_df()
    mask = (df["filename_no_ext"].str.lower() == name.lower()) & (
        df["catalog_dir"].str.lower() == catalog.lower()
    )
    return df[mask].to_dict("records")


def _drop_user_entries(registry: Any, name: str, catalog: str) -> None:
    """Remove earlier user entries of ``(name, catalog)`` from a registry."""
    registry._user_entries = [
        e
        for e in registry._user_entries
        if not (
            str(e.get("filename_no_ext", "")).lower() == name.lower()
            and str(e.get("catalog_dir", "")).lower() == catalog.lower()
        )
    ]
    registry._combined_cache = None
    registry._match_cache.clear()


def register_embedded(
    entries: Iterable[dict[str, Any] | EmbeddedGlass], registry: Any = None
) -> EmbedReport:
    """Register embedded glasses for this session, never writing to disk.

    A glass that already exists locally with the same definition is left
    alone. One with a different local definition is replaced by the file's
    version (for the rest of the session) and reported as a clash.

    Args:
        entries: Embedded glasses (dicts of :meth:`EmbeddedGlass.to_dict`).
        registry: A ``MaterialRegistry``; defaults to the singleton.

    Returns:
        The report.
    """
    from optiland.materials.registry import MaterialRegistry

    reg = registry or MaterialRegistry.instance()
    report = EmbedReport()
    for raw in entries:
        try:
            entry = (
                raw if isinstance(raw, EmbeddedGlass) else EmbeddedGlass.from_dict(raw)
            )
            local = _registry_entries(reg, entry.name, entry.catalog)
            clash = False
            if local:
                same = False
                with contextlib.suppress(Exception):
                    path = reg.resolve(entry.name, entry.catalog)
                    same = definition_dict_from_file(path) == entry.definition
                if same:
                    report.present.append(entry.key)
                    continue
                clash = True
            _drop_user_entries(reg, entry.name, entry.catalog)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reg.register(
                    entry.name,
                    entry.catalog,
                    definition_to_rii(entry.definition, "Embedded in lens file"),
                )
            (report.clashes if clash else report.registered).append(entry.key)
        except Exception as exc:
            logger.debug("Could not register an embedded glass.", exc_info=True)
            name = raw.get("name", "?") if isinstance(raw, dict) else raw.name
            report.failed.append((str(name), str(exc)))
    return report


# ---------------------------------------------------------------------------
# Import and user catalogs
# ---------------------------------------------------------------------------


@dataclass
class ImportedGlass:
    """One glass parsed from an import file.

    Attributes:
        name: Glass name.
        data: refractiveindex.info YAML payload.
        nd: Index at the d line, or None.
        vd: Abbe number, or None.
        lambda_min: Short end of the data range in micrometres, or None.
        lambda_max: Long end of the data range in micrometres, or None.
        note: Short remark, e.g. that a formula was sampled.
    """

    name: str
    data: dict[str, Any]
    nd: float | None = None
    vd: float | None = None
    lambda_min: float | None = None
    lambda_max: float | None = None
    note: str = ""

    def curve(self, points: int = 80) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(wavelength_um, n)`` samples over the data range."""
        from optiland.materials.dispersion import evaluate_formula
        from optiland.materials.rii import decode_formula, decode_table

        for block in self.data.get("DATA", []):
            kind = str(block.get("type", ""))
            if kind.startswith("tabulated"):
                index, _ = decode_table(block)
                if index is not None:
                    return np.asarray(index.wavelengths_um), np.asarray(index.indices)
            elif kind.startswith("formula "):
                disp = decode_formula(block)
                low, high = disp.wavelength_range_um or (0.4, 0.8)
                w = np.linspace(low, high, points)
                with np.errstate(all="ignore"):
                    n = np.asarray(
                        evaluate_formula(disp.formula, list(disp.coefficients), w),
                        dtype=float,
                    )
                return w, n
        return np.zeros(0), np.zeros(0)


def _summarize(name: str, data: dict[str, Any], note: str = "") -> ImportedGlass:
    """Validate ``data`` and compute its nd, Vd and range."""
    tmp = _MemoryFile(data)
    result = tmp.evaluate()
    if result is None:
        raise ValueError(f"{name}: no supported dispersion data")
    n, span = result
    glass = ImportedGlass(name, data, note=note)
    if span is not None:
        glass.lambda_min, glass.lambda_max = float(span[0]), float(span[1])
    nd, nf, nc = float(n[2]), float(n[1]), float(n[3])
    if all(math.isfinite(v) for v in (nd, nf, nc)):
        glass.nd = nd
        if nf != nc:
            glass.vd = (nd - 1.0) / (nf - nc)
    return glass


class _MemoryFile:
    """Evaluate a YAML payload through the same path as a catalog file."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    def evaluate(self) -> tuple[np.ndarray, tuple[float, float] | None] | None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "g.yml"
            path.write_text(yaml.safe_dump(self.data), encoding="utf-8")
            return _evaluate_file(str(path))


def parse_rii_yaml(
    path: str | pathlib.Path, name: str | None = None
) -> list[ImportedGlass]:
    """Read a refractiveindex.info YAML file.

    Args:
        path: The file.
        name: Glass name; defaults to the file stem.

    Returns:
        One glass.

    Raises:
        ValueError: If the file holds no supported dispersion data.
    """
    p = pathlib.Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "DATA" not in data:
        raise ValueError(f"{p.name}: not a refractiveindex.info material file")
    return [_summarize(name or p.stem, data)]


def parse_csv(path: str | pathlib.Path, name: str | None = None) -> list[ImportedGlass]:
    """Read ``wavelength_um, n[, k]`` rows (optional header, comma or tab).

    Args:
        path: The file.
        name: Glass name; defaults to the file stem.

    Returns:
        One glass.

    Raises:
        ValueError: If fewer than two numeric rows are found.
    """
    p = pathlib.Path(path)
    rows: list[list[float]] = []
    text = p.read_text(encoding="utf-8-sig")
    for line in text.splitlines():
        cells = [c for c in re.split(r"[,\t;]", line.strip()) if c.strip() != ""]
        try:
            values = [float(c) for c in cells]
        except ValueError:
            continue
        if len(values) >= 2:
            rows.append(values[:3])
    if len(rows) < 2:
        raise ValueError(f"{p.name}: need at least two wavelength_um, n rows")
    width = min(len(r) for r in rows)
    arr = np.asarray([r[:width] for r in rows], dtype=float)
    arr = arr[np.argsort(arr[:, 0], kind="stable")]
    if np.any(np.diff(arr[:, 0]) <= 0):
        raise ValueError(f"{p.name}: wavelengths must be strictly increasing")
    lines = [" ".join(repr(float(v)) for v in r) for r in arr]
    kind = "tabulated nk" if width >= 3 else "tabulated n"
    data = {
        "REFERENCE": f"Imported from {p.name}",
        "DATA": [{"type": kind, "data": "\n".join(lines)}],
    }
    return [_summarize(name or p.stem, data)]


def parse_agf(path: str | pathlib.Path) -> list[ImportedGlass]:
    """Read every glass of an AGF catalog.

    Sellmeier 1 glasses (code 2) map exactly to refractiveindex.info
    ``formula 2``; other formulas are sampled into a dense table.

    Args:
        path: The AGF file.

    Returns:
        The glasses in file order. Glasses that cannot be evaluated are
        skipped.
    """
    import optiland.backend as be
    from optiland.materials.agf import AGFMaterial, read_agf

    out: list[ImportedGlass] = []
    for glass in read_agf(str(path)).values():
        try:
            low, high = glass.wavelength_range or (0.3, 2.5)
            if glass.formula == 2 and len(glass.coefficients) >= 6:
                c = glass.coefficients
                block: dict[str, Any] = {
                    "type": "formula 2",
                    "coefficients": _numbers([0.0, *c[:6]]),
                    "wavelength_range": _numbers([low, high]),
                }
                note = ""
            else:
                mat = AGFMaterial.from_glass(glass)
                w = np.geomspace(low, high, 256)
                n = np.asarray(
                    [float(be.to_numpy(mat.n(float(x)))) for x in w], dtype=float
                )
                block = {
                    "type": "tabulated n",
                    "data": "\n".join(
                        f"{a!r} {b!r}" for a, b in zip(w, n, strict=True)
                    ),
                }
                note = f"formula {glass.formula} sampled"
            data = {"REFERENCE": f"AGF {path}", "DATA": [block]}
            out.append(_summarize(glass.name, data, note))
        except Exception:
            logger.debug("Skipped an AGF glass.", exc_info=True)
            continue
    return out


def parse_import(
    path: str | pathlib.Path, fmt: str | None = None
) -> list[ImportedGlass]:
    """Parse an import file, choosing the format from ``fmt`` or the suffix.

    Args:
        path: The file.
        fmt: ``"agf"``, ``"yaml"`` or ``"csv"``; None guesses from the suffix.

    Returns:
        The parsed glasses.

    Raises:
        ValueError: For an unknown format.
    """
    p = pathlib.Path(path)
    kind = (fmt or p.suffix.lstrip(".")).lower()
    if kind == "agf":
        return parse_agf(p)
    if kind in ("yaml", "yml"):
        return parse_rii_yaml(p)
    if kind in ("csv", "tsv", "txt"):
        return parse_csv(p)
    raise ValueError(f"Unknown import format: {kind!r}")


def safe_name(text: str) -> str:
    """Return ``text`` made safe as a folder or file stem."""
    cleaned = _FILE_SAFE.sub("_", text.strip()).strip(" .")
    return cleaned or "unnamed"


@dataclass
class WriteReport:
    """Outcome of :func:`write_catalog`.

    Attributes:
        written: Paths written.
        skipped: Names skipped because they exist and overwrite was off.
    """

    written: list[pathlib.Path] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def write_catalog(
    root: str | pathlib.Path,
    catalog: str,
    glasses: Iterable[ImportedGlass],
    *,
    overwrite: bool = False,
    registry: Any = None,
) -> WriteReport:
    """Write glasses into ``root/<catalog>/`` and register them.

    Args:
        root: Library folder (``~/.optiland/catalogs`` for the real library).
        catalog: Target catalog name.
        glasses: The glasses to write.
        overwrite: Replace existing files.
        registry: ``MaterialRegistry`` to register into; defaults to the
            singleton. Pass None-safe objects only.

    Returns:
        The report.
    """
    from optiland.materials.registry import MaterialRegistry

    reg = registry or MaterialRegistry.instance()
    folder = pathlib.Path(root) / safe_name(catalog)
    folder.mkdir(parents=True, exist_ok=True)
    report = WriteReport()
    for glass in glasses:
        path = folder / f"{safe_name(glass.name)}.yml"
        if path.exists() and not overwrite:
            report.skipped.append(glass.name)
            continue
        path.write_text(yaml.safe_dump(glass.data, sort_keys=False), encoding="utf-8")
        _drop_user_entries(reg, path.stem, folder.name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg.register_file(path)
        report.written.append(path)
    reg.clear_cache()
    return report


# ---------------------------------------------------------------------------
# Lens-file glue
# ---------------------------------------------------------------------------


def embedded_entries(gui: Any) -> list[dict[str, Any]]:
    """Return the ``gui.materials.embedded`` list of a lens file, or ``[]``."""
    materials = gui.get("materials") if isinstance(gui, dict) else None
    entries = materials.get("embedded") if isinstance(materials, dict) else None
    return (
        [e for e in entries if isinstance(e, dict)] if isinstance(entries, list) else []
    )


def embed_in_gui(gui: dict[str, Any], optic: Any) -> int:
    """Store the optic's non-builtin glass definitions in a ``gui`` dict.

    Does nothing (and adds no key) when the optic uses only built-in glasses.

    Args:
        gui: The captured GUI state, modified in place.
        optic: The optic being saved.

    Returns:
        The number of glasses embedded.
    """
    found = collect_embedded(optic)
    if not found:
        return 0
    materials = gui.get("materials")
    if not isinstance(materials, dict):
        materials = {}
        gui["materials"] = materials
    materials["embedded"] = [e.to_dict() for e in found]
    return len(found)


def add_embedded_to_library(
    entries: Iterable[dict[str, Any]],
    root: str | pathlib.Path | None = None,
    catalog: str | None = None,
    registry: Any = None,
) -> WriteReport:
    """Write embedded glasses into the user library.

    Args:
        entries: Embedded glass dicts.
        root: Library folder; defaults to :func:`user_catalogs_root`.
        catalog: Target catalog; defaults to each glass's own catalog.
        registry: ``MaterialRegistry`` to register into.

    Returns:
        The combined write report.
    """
    base = pathlib.Path(root) if root is not None else user_catalogs_root()
    total = WriteReport()
    by_catalog: dict[str, list[ImportedGlass]] = {}
    for raw in entries:
        e = EmbeddedGlass.from_dict(raw)
        data = definition_to_rii(e.definition, "From lens file")
        by_catalog.setdefault(catalog or e.catalog, []).append(_summarize(e.name, data))
    for cat, glasses in by_catalog.items():
        rep = write_catalog(base, cat, glasses, registry=registry)
        total.written += rep.written
        total.skipped += rep.skipped
    return total
