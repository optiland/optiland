"""Commercial stock lens catalog model, loaders, and search index."""

from __future__ import annotations

import json
import math
import os
import tempfile
import warnings
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from optiland.fileio import _zmf
from optiland.fileio.codev import CodeVToOpticConverter
from optiland.fileio.optiland_handler import load_optiland_file
from optiland.fileio.oslo import OsloReader
from optiland.fileio.zemax import ZemaxToOpticConverter

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from optiland.optic import Optic

__all__ = [
    "LensCatalog",
    "LensCatalogEntry",
    "LensFilter",
    "load_lens_catalog",
]

_LENS_EXTENSIONS = frozenset({".zmx", ".seq", ".len", ".json"})
_ASPHERIC_TYPES = frozenset({"EVENASPH", "ODDASPHE"})
_IGNORED_MATERIALS = frozenset({"", "AIR", "MIRROR", "___BLANK", "BLANK"})
_UNREADABLE_ARCHIVE_ERRORS = (
    ValueError,
    zipfile.BadZipFile,
    zlib.error,
    NotImplementedError,
    RuntimeError,
    OSError,
)


def _decode_text(raw: bytes) -> str:
    """Decode bytes from UTF-16 (with BOM), UTF-8, or Latin-1."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin1", errors="replace")


def _parse_first_float(rest: str) -> float | None:
    """Parse the first whitespace-delimited token as a finite float."""
    if not rest:
        return None
    try:
        val = float(rest.split()[0])
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _is_optic_json(raw: bytes) -> bool:
    """Return True if *raw* decodes to a JSON object with an Optiland surface group."""
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and isinstance(data.get("surface_group"), dict)


def _extract_zmx_description(key: str, rest: str) -> str:
    """Extract a description string from a ``NAME`` or ``NOTE`` line."""
    if key == "NAME":
        return rest
    if key == "NOTE":
        tokens = rest.split(None, 1)
        if len(tokens) == 2:
            return tokens[1].strip()
    return ""


def _record_glass(rest: str, materials: list[str], seen: set[str]) -> bool:
    """Record a glass name from a ``GLAS`` line; return True if counted."""
    mat = rest.split()[0].strip()
    upper = mat.upper()
    if upper in _IGNORED_MATERIALS:
        return False
    if upper not in seen:
        seen.add(upper)
        materials.append(mat)
    return True


def _peek_zmx_metadata(raw: bytes) -> dict[str, Any]:
    """Extract lightweight metadata from raw ``.zmx`` bytes without full parsing."""
    description = ""
    diameter: float | None = None
    materials: list[str] = []
    seen_mats: set[str] = set()
    glass_count = 0
    is_aspheric = False
    surf_type = "STANDARD"

    for line in _decode_text(raw).splitlines():
        parts = line.strip().split(None, 1)
        if not parts:
            continue
        key = parts[0].upper()
        rest = parts[1].strip() if len(parts) > 1 else ""
        if key == "SURF":
            surf_type = "STANDARD"
        elif not description and rest:
            description = _extract_zmx_description(key, rest)
        if key == "ENPD" and diameter is None:
            val = _parse_first_float(rest)
            diameter = val if val is not None and val > 0.0 else None
        elif key == "GLAS" and rest:
            glass_count += int(_record_glass(rest, materials, seen_mats))
        elif key == "TYPE" and rest:
            surf_type = rest.split()[0].upper()
            is_aspheric = is_aspheric or surf_type in _ASPHERIC_TYPES
        elif key == "CONI" and surf_type == "STANDARD":
            val = _parse_first_float(rest)
            is_aspheric = is_aspheric or (val is not None and val != 0.0)

    return {
        "description": description,
        "diameter": diameter,
        "materials": tuple(materials),
        "num_elements": glass_count or None,
        "is_aspheric": is_aspheric,
    }


def _load_optic_from_path(path: str, ext: str, *, agf_dirs: Any = None) -> Optic:
    """Dispatch *path* to the matching Optiland file reader."""
    if ext == ".zmx":
        return ZemaxToOpticConverter({}, agf_dirs=agf_dirs).read(path)
    if ext == ".seq":
        return CodeVToOpticConverter({}).read(path)
    if ext == ".len":
        return OsloReader().read(path)
    if ext == ".json":
        return load_optiland_file(path)
    raise ValueError(f"Unsupported lens file extension: {ext!r}")


def _load_optic_from_bytes(data: bytes, ext: str, *, agf_dirs: Any = None) -> Optic:
    """Materialize *data* to a closed temp file and parse via Optiland readers."""
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        return _load_optic_from_path(tmp_path, ext, agf_dirs=agf_dirs)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def _in_range(
    value: float | None, bounds: tuple[float | None, float | None] | None
) -> bool:
    """Return True if *value* lies within optional ``(min, max)`` *bounds*."""
    if bounds is None or bounds == (None, None):
        return True
    low, high = bounds
    if value is None or not math.isfinite(value):
        return False
    return (low is None or value >= low) and (high is None or value <= high)


@dataclass(frozen=True)
class LensFilter:
    """Filter criteria for :meth:`LensCatalog.search`.

    Attributes:
        query: Case-insensitive substring matched against name, vendor,
            description, and material names.
        efl_range: Optional ``(min_efl, max_efl)`` inclusive bounds.
        diameter_range: Optional ``(min_dia, max_dia)`` inclusive bounds.
        num_elements: Optional exact element count filter.
        shape: Optional case-insensitive shape filter.
        is_aspheric: Optional aspheric flag filter.
        vendor: Optional case-insensitive vendor filter.
    """

    query: str = ""
    efl_range: tuple[float | None, float | None] | None = None
    diameter_range: tuple[float | None, float | None] | None = None
    num_elements: int | None = None
    shape: str | None = None
    is_aspheric: bool | None = None
    vendor: str | None = None


def _matches_filter(entry: LensCatalogEntry, criteria: LensFilter) -> bool:
    """Return True if *entry* satisfies every populated field of *criteria*."""
    want_vendor = criteria.vendor.strip().lower() if criteria.vendor else None
    if want_vendor and entry.vendor.lower() != want_vendor:
        return False
    if (
        criteria.num_elements is not None
        and entry.num_elements != criteria.num_elements
    ):
        return False
    want_shape = criteria.shape.strip().lower() if criteria.shape else None
    if want_shape and (entry.shape or "").lower() != want_shape:
        return False
    if criteria.is_aspheric is not None and entry.is_aspheric != criteria.is_aspheric:
        return False
    if not _in_range(entry.efl, criteria.efl_range) or not _in_range(
        entry.diameter, criteria.diameter_range
    ):
        return False
    q = criteria.query.strip().lower()
    if not q:
        return True
    haystack = " ".join(
        (entry.name, entry.vendor, entry.description, " ".join(entry.materials))
    ).lower()
    return q in haystack


@dataclass(frozen=True)
class LensCatalogEntry:
    """Metadata and lazy loader for a single stock lens catalog item.

    Attributes:
        name: Lens name or part number.
        vendor: Catalog or vendor label.
        source_format: Lowercase extension without leading dot (e.g. ``"zmx"``).
        source_path: Path to the backing file, archive, or ``.zmf`` catalog.
        description: Optional human-readable description.
        efl: Effective focal length if known from catalog metadata.
        diameter: Diameter / clear aperture if known from catalog metadata.
        num_elements: Number of elements if known.
        shape: Shape label (``"equi"``, ``"bi"``, ``"plano"``, ``"meniscus"``,
            or ``"unknown"``) if known.
        is_aspheric: Whether the lens contains aspheric surfaces, if known.
        materials: Unique glass names peeked from the prescription, if available.
        member_name: Archive member path for ``.zip`` entries, else ``None``.
    """

    name: str
    vendor: str
    source_format: str
    source_path: str
    description: str = ""
    efl: float | None = None
    diameter: float | None = None
    num_elements: int | None = None
    shape: str | None = None
    is_aspheric: bool | None = None
    materials: tuple[str, ...] = ()
    member_name: str | None = None

    def load_optic(self, *, agf_dirs: Any = None) -> Optic:
        """Load and return this catalog entry as an :class:`~optiland.optic.Optic`.

        Args:
            agf_dirs: Optional AGF catalog directory or list of directories for
                Zemax ``.zmx`` glass lookup.

        Returns:
            Parsed :class:`~optiland.optic.Optic` instance.
        """
        ext = f".{self.source_format.lstrip('.').lower()}"
        if self.member_name is not None:
            with zipfile.ZipFile(self.source_path, "r") as zf:
                raw = zf.read(self.member_name)
            optic = _load_optic_from_bytes(raw, ext, agf_dirs=agf_dirs)
        else:
            optic = _load_optic_from_path(self.source_path, ext, agf_dirs=agf_dirs)
        if not optic.name:
            optic.name = self.name
        return optic


@dataclass(frozen=True)
class _ZmfCatalogEntry(LensCatalogEntry):
    """Private ``LensCatalogEntry`` holding a lazily decoded ``.zmf`` payload."""

    _payload: bytes = field(default=b"", repr=False, compare=False)
    _zmf_seeds: tuple[float, float] = field(
        default=(0.0, 0.0), repr=False, compare=False
    )

    def load_optic(self, *, agf_dirs: Any = None) -> Optic:
        """Decode the embedded ``.zmx`` payload on demand and return an ``Optic``."""
        raw = _zmf.deobfuscate_zmf_payload(self._payload, *self._zmf_seeds)
        optic = _load_optic_from_bytes(raw, ".zmx", agf_dirs=agf_dirs)
        if not optic.name:
            optic.name = self.name
        return optic


class LensCatalog:
    """Collection of :class:`LensCatalogEntry` items with filtering and loading.

    Args:
        name: Display name for the catalog.
        source: Source path string from which the catalog was loaded.
        entries: Sequence of catalog entries.
    """

    def __init__(
        self,
        name: str,
        source: str,
        entries: Sequence[LensCatalogEntry],
    ) -> None:
        self.name = name
        self.source = source
        self.entries: tuple[LensCatalogEntry, ...] = tuple(entries)
        self._by_name: dict[str, LensCatalogEntry] = {}
        for entry in self.entries:
            self._by_name.setdefault(entry.name.lower(), entry)

    def __len__(self) -> int:
        """Return the number of entries in the catalog."""
        return len(self.entries)

    def __iter__(self) -> Iterator[LensCatalogEntry]:
        """Iterate over catalog entries."""
        return iter(self.entries)

    def __contains__(self, item: object) -> bool:
        """Return True if *item* (case-insensitive name or entry) is in the catalog."""
        if isinstance(item, str):
            return item.lower() in self._by_name
        return item in self.entries

    def __getitem__(self, key: int | str) -> LensCatalogEntry:
        """Look up an entry by integer index or case-insensitive name."""
        if isinstance(key, int) and not isinstance(key, bool):
            return self.entries[key]
        if not isinstance(key, str):
            raise TypeError(
                f"Catalog index must be int or str, got {type(key).__name__}"
            )
        entry = self._by_name.get(key.lower())
        if entry is None:
            raise KeyError(f"Lens {key!r} not found in catalog {self.name!r}")
        return entry

    def search(self, criteria: str | LensFilter = "") -> list[LensCatalogEntry]:
        """Filter catalog entries by text query or :class:`LensFilter`.

        Args:
            criteria: Substring query or structured :class:`LensFilter`.

        Returns:
            List of matching :class:`LensCatalogEntry` items.
        """
        filt = criteria if isinstance(criteria, LensFilter) else LensFilter(criteria)
        return [entry for entry in self.entries if _matches_filter(entry, filt)]

    def load_optic(
        self, entry_or_name: LensCatalogEntry | str, *, agf_dirs: Any = None
    ) -> Optic:
        """Load an :class:`~optiland.optic.Optic` by entry object or lens name."""
        entry = (
            entry_or_name
            if isinstance(entry_or_name, LensCatalogEntry)
            else self[entry_or_name]
        )
        return entry.load_optic(agf_dirs=agf_dirs)


def _entry_from_file(path: Path, vendor: str) -> LensCatalogEntry | None:
    """Create a catalog entry for a standalone lens file, or None if non-lens JSON."""
    ext = path.suffix.lower()
    if ext == ".json" and not _is_optic_json(path.read_bytes()):
        return None
    meta = _peek_zmx_metadata(path.read_bytes()) if ext == ".zmx" else {}
    return LensCatalogEntry(
        name=path.stem,
        vendor=vendor,
        source_format=ext.lstrip("."),
        source_path=str(path),
        description=meta.get("description", ""),
        diameter=meta.get("diameter"),
        num_elements=meta.get("num_elements"),
        is_aspheric=meta.get("is_aspheric"),
        materials=meta.get("materials", ()),
    )


def _entries_from_zmf_bytes(
    raw: bytes,
    *,
    source_path: str,
    vendor: str,
    member_name: str | None = None,
) -> list[LensCatalogEntry]:
    """Index a ``.zmf`` byte stream lazily using record headers only."""
    label = f"{source_path}!{member_name}" if member_name else source_path
    entries: list[LensCatalogEntry] = []
    for rec in _zmf.read_zmf_bytes(raw, source_name=label, decode_payloads=False):
        efl = rec.efl if math.isfinite(rec.efl) and rec.efl != 0.0 else None
        diameter = (
            rec.diameter if math.isfinite(rec.diameter) and rec.diameter > 0.0 else None
        )
        entries.append(
            _ZmfCatalogEntry(
                name=rec.name,
                vendor=vendor,
                source_format="zmx",
                source_path=source_path,
                efl=efl,
                diameter=diameter,
                num_elements=rec.num_elements or None,
                shape=rec.shape,
                is_aspheric=rec.is_aspheric,
                member_name=member_name,
                _payload=rec.payload,
                _zmf_seeds=(rec.efl, rec.diameter),
            )
        )
    return entries


def _entries_from_zip_member(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    path: Path,
    vendor: str | None,
) -> list[LensCatalogEntry]:
    """Read catalog entries for a single member inside a ``.zip`` archive."""
    member = Path(info.filename)
    ext = member.suffix.lower()
    source_path = str(path)
    if ext == ".zmf":
        zmf_vendor = vendor if vendor is not None else member.stem
        return _entries_from_zmf_bytes(
            zf.read(info.filename),
            source_path=source_path,
            vendor=zmf_vendor,
            member_name=info.filename,
        )
    if ext not in _LENS_EXTENSIONS:
        return []
    raw = zf.read(info.filename) if ext in {".zmx", ".json"} else b""
    if ext == ".json" and not _is_optic_json(raw):
        return []
    meta = _peek_zmx_metadata(raw) if ext == ".zmx" else {}
    return [
        LensCatalogEntry(
            name=member.stem,
            vendor=vendor if vendor is not None else path.stem,
            source_format=ext.lstrip("."),
            source_path=source_path,
            description=meta.get("description", ""),
            diameter=meta.get("diameter"),
            num_elements=meta.get("num_elements"),
            is_aspheric=meta.get("is_aspheric"),
            materials=meta.get("materials", ()),
            member_name=info.filename,
        )
    ]


def _entries_from_zip(path: Path, vendor: str | None) -> list[LensCatalogEntry]:
    """Create catalog entries from lens files and ``.zmf`` members in a ``.zip``."""
    entries: list[LensCatalogEntry] = []
    with zipfile.ZipFile(path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda i: i.filename):
            member = Path(info.filename)
            if info.is_dir() or "__MACOSX" in member.parts:
                continue
            try:
                entries.extend(_entries_from_zip_member(zf, info, path, vendor))
            except _UNREADABLE_ARCHIVE_ERRORS as exc:
                warnings.warn(
                    f"Skipping unreadable archive member {path}!{info.filename}: {exc}",
                    UserWarning,
                    stacklevel=3,
                )
    return entries


def _entries_from_dir(
    path: Path, vendor: str | None, *, recursive: bool
) -> list[LensCatalogEntry]:
    """Scan *path* for supported lens files, ``.zmf``, and ``.zip`` archives."""
    pattern = "**/*" if recursive else "*"
    entries: list[LensCatalogEntry] = []
    for child in sorted(path.glob(pattern)):
        if not child.is_file():
            continue
        ext = child.suffix.lower()
        try:
            if ext == ".zmf":
                zmf_vendor = child.stem if vendor is None else vendor
                entries.extend(
                    _entries_from_zmf_bytes(
                        child.read_bytes(), source_path=str(child), vendor=zmf_vendor
                    )
                )
            elif ext == ".zip":
                entries.extend(_entries_from_zip(child, vendor))
            elif ext in _LENS_EXTENSIONS:
                child_vendor = vendor if vendor is not None else child.parent.name
                entry = _entry_from_file(child, child_vendor)
                if entry is not None:
                    entries.append(entry)
        except _UNREADABLE_ARCHIVE_ERRORS as exc:
            warnings.warn(
                f"Skipping unreadable catalog file {child}: {exc}",
                UserWarning,
                stacklevel=3,
            )
    return entries


def load_lens_catalog(
    source: str | os.PathLike[str],
    *,
    vendor: str | None = None,
    recursive: bool = True,
) -> LensCatalog:
    """Load a stock lens catalog from a ``.zmf``, ``.zip``, directory, or file.

    Args:
        source: Path to a ``.zmf`` catalog, ``.zip`` archive, directory of lens
            files, or a single ``.zmx``/``.seq``/``.len``/``.json`` file.
        vendor: Optional vendor label overriding the default derived from the
            filename or folder name.
        recursive: When *source* is a directory, whether to scan subdirectories.

    Returns:
        A populated :class:`LensCatalog`.

    Raises:
        FileNotFoundError: If *source* does not exist.
        ValueError: If *source* has an unsupported file extension or is a
            non-optic ``.json`` file.
    """
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Lens catalog source not found: {path}")

    label = vendor if vendor is not None else path.stem
    if path.is_dir():
        return LensCatalog(
            name=path.name,
            source=str(path),
            entries=_entries_from_dir(path, vendor, recursive=recursive),
        )

    ext = path.suffix.lower()
    if ext == ".zmf":
        entries = _entries_from_zmf_bytes(
            path.read_bytes(), source_path=str(path), vendor=label
        )
        return LensCatalog(name=path.stem, source=str(path), entries=entries)
    if ext == ".zip":
        return LensCatalog(
            name=path.stem, source=str(path), entries=_entries_from_zip(path, vendor)
        )
    if ext in _LENS_EXTENSIONS:
        entry = _entry_from_file(path, label)
        if entry is None:
            raise ValueError(f"{path} is not an Optiland optic JSON file.")
        return LensCatalog(name=path.stem, source=str(path), entries=[entry])
    raise ValueError(
        f"Unsupported lens catalog format {ext!r} for {path}. "
        "Expected .zmf, .zip, directory, .zmx, .seq, .len, or .json."
    )
