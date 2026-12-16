"""Parsing and derivation helpers for the glass property table.

Shared by ``scripts/build_glass_table.py`` (built-in CSV generator) and
:class:`~optiland.materials.glass_table.GlassTable` (live parse of user
catalogs), so both paths interpret a refractiveindex.info material file
identically.

Kramer Harrison, 2026
"""

from __future__ import annotations

import re
from math import isfinite
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from pathlib import Path

try:  # pragma: no cover - depends on the libyaml build
    from yaml import CSafeLoader as _YamlLoader
except ImportError:  # pragma: no cover
    from yaml import SafeLoader as _YamlLoader

#: Fraunhofer d, e, F, C, F', C' and g lines in micrometers.
LINE_D = 0.5875618
LINE_E = 0.5460740
LINE_F = 0.4861327
LINE_C = 0.6562725
LINE_F_PRIME = 0.4799914
LINE_C_PRIME = 0.6438469
LINE_G = 0.4358343

#: Columns that carry a ``provenance_<field>`` companion.
PROVENANCE_FIELDS = ("nd", "ne", "vd", "ve", "pgf", "dpgf", "dn_dt", "density")

#: Output column order of the table.
TABLE_COLUMNS = (
    "name",
    "catalog",
    "nd",
    "ne",
    "vd",
    "ve",
    "pgf",
    "dpgf",
    "dn_dt",
    "density",
    "lambda_min",
    "lambda_max",
    "has_k",
    *(f"provenance_{f}" for f in PROVENANCE_FIELDS),
)

_NUMBER_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def strip_unit(value: object) -> float | None:
    """Parse the leading number of a unit-annotated value.

    Tolerates the HTML markup in the source data, e.g.
    ``"2.51 g/cm<sup>3</sup>"`` gives ``2.51``.

    Args:
        value: A number, a string starting with a number, or ``None``.

    Returns:
        The leading number, or ``None`` if there is none.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    match = _NUMBER_RE.match(str(value).strip())
    return float(match.group()) if match else None


def split_floats(value: object, count: int) -> list[float | None]:
    """Parse up to ``count`` leading whitespace-separated floats.

    Args:
        value: A string such as ``"1.0 2.0 3.0"``.
        count: Number of entries to return.

    Returns:
        A list of length ``count``; unparsable or missing entries are ``None``.
    """
    out: list[float | None] = []
    for tok in str(value or "").split()[:count]:
        try:
            out.append(float(tok))
        except ValueError:
            out.append(None)
    return out + [None] * (count - len(out))


def load_yaml(path: str | Path) -> dict:
    """Read a material YAML file (UTF-8) into a dict.

    Args:
        path: Path of the YAML file.

    Returns:
        The parsed document, or an empty dict if the file is empty.
    """
    with open(path, encoding="utf-8") as fh:
        return yaml.load(fh, Loader=_YamlLoader) or {}  # noqa: S506 (safe loader)


def has_k_data(data: dict) -> bool:
    """Return True if the document has tabulated extinction data.

    Args:
        data: Parsed material document.
    """
    for block in data.get("DATA", []) or []:
        kind = str((block or {}).get("type", "")).strip().lower()
        if kind.startswith("tabulated k") or kind.startswith("tabulated nk"):
            return True
    return False


def parse_specs(data: dict) -> dict[str, float | None]:
    """Extract the scalar catalog values the table stores from ``SPECS``.

    Args:
        data: Parsed material document.

    Returns:
        Dict with ``nd``, ``vd``, ``dpgf``, ``density`` and ``dn_dt`` (the
        Schott dn/dT evaluated at 20 C and the d line, 1/K; derived from the
        catalog thermal-dispersion coefficients). Missing values are ``None``.
    """
    specs = data.get("SPECS") or {}
    nd = strip_unit(specs.get("nd"))
    out: dict[str, float | None] = {
        "nd": nd,
        "vd": strip_unit(specs.get("Vd")),
        "dpgf": strip_unit(specs.get("dPgF")),
        "density": strip_unit(specs.get("density")),
        "dn_dt": None,
    }
    for entry in specs.get("thermal_dispersion") or []:
        if str((entry or {}).get("type", "")).startswith("Schott"):
            d0, _d1, _d2, e0, _e1, lam_tk = split_floats(entry.get("coefficients"), 6)
            denom = LINE_D**2 - (lam_tk or 0.0) ** 2
            if nd and None not in (d0, e0, lam_tk) and denom != 0:
                out["dn_dt"] = (nd**2 - 1) / (2 * nd) * (d0 + e0 / denom)
            break
    return out


def normal_line_pgf(vd: float) -> float:
    """Relative partial dispersion on the standard normal line.

    The normal line passes through the glasses K7 and F2 (Schott TIE-29):
    ``P_gF,normal = 0.6438 - 0.001682 * V_d``.

    Args:
        vd: Abbe number V_d.

    Returns:
        P_g,F of the normal line at ``vd``.
    """
    return 0.6438 - 0.001682 * vd


def index_at_lines(path: str | Path, lines: tuple[float, ...]) -> list[float] | None:
    """Evaluate a material file's refractive index at spectral lines.

    Args:
        path: Path of the material YAML file.
        lines: Wavelengths in micrometers.

    Returns:
        Indices at ``lines``, or ``None`` if evaluation fails, yields a
        non-finite value, or a line lies outside the material's n range.
    """
    # Imported here: ``material_file`` pulls the whole materials package.
    import optiland.backend as be
    from optiland.materials.material_file import MaterialFile

    try:
        material = MaterialFile(str(path))
        rng = material.spectral_range("n")
        if rng is not None and (min(lines) < rng[0] or max(lines) > rng[1]):
            return None
        values = [float(be.to_numpy(material.n(wl)).ravel()[0]) for wl in lines]
    except Exception:
        return None
    return values if all(isfinite(v) for v in values) else None


def build_row(
    path: str | Path,
    name: str,
    catalog: str,
    lambda_min: float | None,
    lambda_max: float | None,
    *,
    user: bool = False,
) -> dict[str, Any]:
    """Build one table row from a material file.

    Catalog values come from ``SPECS`` (provenance ``catalog``); values that
    are absent are evaluated from the material's dispersion formula at the
    standard lines (``derived``); values that cannot be evaluated are NaN
    (``missing``). With ``user=True`` every available value is labelled
    ``user`` instead.

    Args:
        path: Path of the material YAML file.
        name: Material name.
        catalog: Catalog key.
        lambda_min: Lower end of the n data range (um) or ``None``.
        lambda_max: Upper end of the n data range (um) or ``None``.
        user: Mark the row as coming from a user catalog.

    Returns:
        A dict keyed by :data:`TABLE_COLUMNS`.
    """
    data = load_yaml(path)
    spec = parse_specs(data)
    nan = float("nan")

    vals: dict[str, float] = {}
    prov: dict[str, str] = {}

    def put(field: str, value: float | None, source: str) -> None:
        if value is None or not isfinite(value):
            vals[field], prov[field] = nan, "missing"
        else:
            vals[field], prov[field] = float(value), "user" if user else source

    n_d = index_at_lines(path, (LINE_D, LINE_F, LINE_C))
    n_e = index_at_lines(path, (LINE_E, LINE_F_PRIME, LINE_C_PRIME))
    n_g = index_at_lines(path, (LINE_G, LINE_F, LINE_C))

    def abbe(n: list[float] | None) -> float | None:
        if n is None or n[1] == n[2]:
            return None
        return (n[0] - 1) / (n[1] - n[2])

    put("nd", spec["nd"], "catalog")
    if spec["nd"] is None:
        put("nd", n_d[0] if n_d else None, "derived")
    put("vd", spec["vd"], "catalog")
    if spec["vd"] is None:
        put("vd", abbe(n_d), "derived")
    put("ne", n_e[0] if n_e else None, "derived")
    put("ve", abbe(n_e), "derived")

    pgf = None
    if n_g is not None and n_g[1] != n_g[2]:
        pgf = (n_g[0] - n_g[1]) / (n_g[1] - n_g[2])
    put("pgf", pgf, "derived")

    if spec["dpgf"] is not None:
        put("dpgf", spec["dpgf"], "catalog")
    elif pgf is not None and isfinite(vals["vd"]):
        put("dpgf", pgf - normal_line_pgf(vals["vd"]), "derived")
    else:
        put("dpgf", None, "derived")

    put("dn_dt", spec["dn_dt"], "derived")
    put("density", spec["density"], "catalog")

    row: dict[str, Any] = {
        "name": name,
        "catalog": catalog,
        **vals,
        "lambda_min": nan if lambda_min is None else float(lambda_min),
        "lambda_max": nan if lambda_max is None else float(lambda_max),
        "has_k": has_k_data(data),
    }
    row.update({f"provenance_{f}": prov[f] for f in PROVENANCE_FIELDS})
    return row
