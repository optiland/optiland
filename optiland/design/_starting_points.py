"""Adapter between Optiland and the optional ``protolens`` generator."""

from __future__ import annotations

import contextlib
import importlib
import warnings
from typing import TYPE_CHECKING, Any, Literal

import optiland.backend as be
from optiland.design._results import StartingPoint, StartingPointError, StartingPoints

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

SUPPORTED_CONTRACT = 1
_EFFORTS = ("auto", "fast", "standard")
_INSTALL_HINT = 'pip install "optiland[design]"'


def _load_protolens() -> Any:
    """Import protolens lazily and check its contract version."""
    try:
        module = importlib.import_module("protolens")
    except ImportError as exc:
        raise ImportError(
            "optiland.design needs the optional 'protolens' package. "
            f"Install it with: {_INSTALL_HINT}"
        ) from exc
    found = getattr(module, "__optiland_contract__", None)
    if found != SUPPORTED_CONTRACT:
        raise ImportError(
            f"protolens implements contract {found!r}, but this Optiland "
            f"supports contract {SUPPORTED_CONTRACT}. Upgrade the older of "
            f"the two packages ({_INSTALL_HINT})."
        )
    return module


@contextlib.contextmanager
def _preserve_backend_state() -> Iterator[None]:
    """Restore the global backend, precision and device after the block."""
    name = be.get_backend()
    precision = be.get_precision()
    try:
        device = be.get_device()
    except Exception:  # noqa: BLE001 - numpy backend has no device
        device = None
    try:
        yield
    finally:
        be.set_backend(name)
        be.set_precision(f"float{precision}")
        if device is not None:
            be.set_device(device)


def _validate(
    fno: float,
    hfov: float,
    efl: float,
    n: int,
    n_elements: int | tuple[int, int] | None,
    max_ttl: float | None,
    min_bfd: float | None,
    catalogs: Sequence[str] | None,
    effort: str,
) -> list[str] | None:
    """Validate the request; return catalog names in canonical spelling."""
    if not fno > 0:
        raise ValueError(f"fno must be positive, got {fno!r}.")
    if not 0 < hfov < 90:
        raise ValueError(f"hfov must be in (0, 90) degrees, got {hfov!r}.")
    if not efl > 0:
        raise ValueError(f"efl must be positive, got {efl!r}.")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}.")
    if n_elements is not None:
        lo, hi = (n_elements, n_elements) if isinstance(n_elements, int) else n_elements
        if not 1 <= lo <= hi:
            raise ValueError(
                f"n_elements must satisfy 1 <= lo <= hi, got {n_elements!r}."
            )
    if max_ttl is not None and not max_ttl > 0:
        raise ValueError(f"max_ttl must be positive, got {max_ttl!r}.")
    if min_bfd is not None and not min_bfd > 0:
        raise ValueError(f"min_bfd must be positive, got {min_bfd!r}.")
    if effort not in _EFFORTS:
        raise ValueError(f"effort must be one of {_EFFORTS}, got {effort!r}.")
    if catalogs is None:
        return None
    if isinstance(catalogs, str) or len(catalogs) == 0:
        raise ValueError("catalogs must be a non-empty sequence of catalog names.")
    from optiland.materials import MaterialRegistry

    # protolens draws glasses only from Optiland's glass catalogs.
    registry = MaterialRegistry.instance()
    known = {c.lower(): c for c in registry.list_catalogs(group="glass")}
    unknown = [c for c in catalogs if str(c).lower() not in known]
    if unknown:
        raise ValueError(
            f"Unknown glass catalog(s) {unknown}. Available: {sorted(known.values())}."
        )
    return [known[str(c).lower()] for c in catalogs]


def _constraint_warnings(
    points: list[StartingPoint], specs: dict[str, Any]
) -> list[str]:
    """Name the constraint that the most returned designs violate."""
    counts = {"max_ttl": 0, "min_bfd": 0, "n_elements": 0}
    tol = 1e-9
    ne = specs["n_elements"]
    for p in points:
        if (
            specs["max_ttl"] is not None
            and p.metrics["ttl_mm"] > specs["max_ttl"] + tol
        ):
            counts["max_ttl"] += 1
        if (
            specs["min_bfd"] is not None
            and p.metrics["bfd_mm"] < specs["min_bfd"] - tol
        ):
            counts["min_bfd"] += 1
        if ne is not None:
            lo, hi = (ne, ne) if isinstance(ne, int) else ne
            if not lo <= p.n_elements <= hi:
                counts["n_elements"] += 1
    violated = [p for p in points if p.flags.get("constraint_violated")]
    if not violated:
        return []
    worst = max(counts, key=counts.get)
    detail = f"mostly {worst}" if counts[worst] else "see each design's flags"
    return [
        f"{len(violated)} of {len(points)} designs violate a constraint ({detail})."
    ]


def starting_points(
    fno: float,
    hfov: float,
    efl: float,
    *,
    n: int = 8,
    n_elements: int | tuple[int, int] | None = None,
    max_ttl: float | None = None,
    min_bfd: float | None = None,
    catalogs: Sequence[str] | None = None,
    effort: Literal["auto", "fast", "standard"] = "auto",
    seed: int | None = None,
    device: str | None = None,
) -> StartingPoints:
    """Generate ranked lens starting points for a first-order specification.

    Requires the optional ``protolens`` package
    (``pip install "optiland[design]"``). Optiland's global backend,
    precision and device are restored after the call.

    Args:
        fno: Image-space working F/# at infinity.
        hfov: Half field of view in degrees.
        efl: Effective focal length in mm.
        n: Number of candidates requested.
        n_elements: Element count, or an inclusive ``(min, max)`` range.
        max_ttl: Maximum total track in mm.
        min_bfd: Minimum back focal distance in mm.
        catalogs: Glass catalog names known to Optiland (e.g. ``["schott"]``).
        effort: ``"fast"`` (short polish) or ``"standard"`` (longer polish
            with a Levenberg-Marquardt refinement); ``"auto"`` means
            ``"standard"``.
        seed: Random seed. The same seed, device and versions reproduce the
            same result.
        device: Torch device for generation, e.g. ``"cpu"`` or ``"cuda"``.

    Returns:
        The valid candidates, best first.

    Raises:
        ValueError: On an invalid argument or unknown catalog.
        ImportError: If protolens is missing or implements another contract.
        StartingPointError: If no valid design remains.
        RuntimeError: If the protolens weights are not cached and cannot be
            downloaded (run ``protolens download`` while online).

    Note:
        The weights are downloaded on first use and cached; run
        ``protolens download`` to fetch them ahead of time.
    """
    canonical = _validate(
        fno, hfov, efl, n, n_elements, max_ttl, min_bfd, catalogs, effort
    )
    protolens = _load_protolens()
    specs: dict[str, Any] = {
        "fno": fno,
        "hfov": hfov,
        "efl": efl,
        "n": n,
        "n_elements": n_elements,
        "max_ttl": max_ttl,
        "min_bfd": min_bfd,
        "catalogs": canonical,
        "effort": effort,
        "seed": seed,
        "device": device,
    }
    # protolens raises its own StartingPointError; re-raise Optiland's so
    # callers need not import protolens to catch it.
    upstream_error = getattr(protolens, "StartingPointError", None)
    catch = upstream_error if isinstance(upstream_error, type) else ()
    with _preserve_backend_state():
        try:
            raw = protolens.design(
                fno,
                hfov,
                efl,
                n=n,
                n_elements=n_elements,
                max_ttl=max_ttl,
                min_bfd=min_bfd,
                catalogs=canonical,
                effort=effort,
                seed=seed,
                device=device,
            )
        except catch as exc:
            raise StartingPointError(str(exc)) from exc

    points = [
        StartingPoint(
            optic=c.optic,
            metrics=dict(c.metrics),
            flags=dict(c.flags),
            n_elements=c.n_elements,
            glasses=list(c.glasses),
        )
        for c in raw
        if c.flags.get("valid", True)
    ]
    if not points:
        raise StartingPointError(
            "No valid starting point for "
            f"fno={fno}, hfov={hfov}, efl={efl}, n_elements={n_elements}, "
            f"max_ttl={max_ttl}, min_bfd={min_bfd}. Try relaxing the "
            "constraints, allowing more elements, or a slower F/#."
        )

    messages = _constraint_warnings(points, specs)
    if any(p.flags.get("out_of_domain") for p in points):
        messages.append(
            "Request lies outside the domain protolens was trained on; "
            "results are extrapolations (flag 'out_of_domain')."
        )
    if points[0].metrics.get("rms_wfe_waves", 0.0) > 1.0:
        messages.append(
            f"Best RMS wavefront error is {points[0].metrics['rms_wfe_waves']:.2f} "
            f"waves at EFL {efl} mm; wavefront error grows with EFL."
        )
    for message in messages:
        warnings.warn(message, UserWarning, stacklevel=2)
    return StartingPoints(points, specs, messages)
