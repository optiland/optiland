"""Generate ``optiland/database/glass_properties.csv``.

Walks every glass in ``catalog_nk.csv`` (group ``glass``), builds one row per
material file with :func:`optiland.materials._glass_spec_parser.build_row`, and
writes a deterministic CSV (sorted by ``(catalog, name)``, floats rounded to 12
significant digits). Run it manually after the YAML database changes; the
drift test (``tests/test_glass_table_drift.py``) guards the artifact.

Usage:
    python scripts/build_glass_table.py [--output PATH]

Kramer Harrison, 2026
"""

from __future__ import annotations

import argparse
import sys
from math import floor, isfinite, log10
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from optiland.materials._glass_spec_parser import (  # noqa: E402
    TABLE_COLUMNS,
    build_row,
)

DATABASE_DIR = REPO_ROOT / "optiland" / "database"
DATA_NK_DIR = DATABASE_DIR / "data-nk"
CATALOG_CSV = DATABASE_DIR / "catalog_nk.csv"
DEFAULT_OUTPUT = DATABASE_DIR / "glass_properties.csv"
_SIGFIGS = 12
_FLOAT_COLUMNS = (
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
)


def round_sigfigs(value: float, sig: int = _SIGFIGS) -> float:
    """Round to ``sig`` significant digits (byte-stable regeneration).

    Args:
        value: Number to round; NaN, inf and 0 pass through.
        sig: Significant digits.

    Returns:
        The rounded value.
    """
    if not isfinite(value) or value == 0:
        return value
    return round(value, sig - int(floor(log10(abs(value)))) - 1)


def glass_entries() -> list[tuple[Path, str, str, float | None, float | None]]:
    """List built-in glasses as ``(path, name, catalog, lambda_min, lambda_max)``.

    Returns:
        One tuple per unique material file in the ``glass`` group, sorted by
        ``(catalog, name)``. The catalog is the directory directly below
        ``glass/``.
    """
    df = pd.read_csv(CATALOG_CSV)
    df = df[df["group"].str.lower() == "glass"]
    seen: dict[str, tuple] = {}
    for _, r in df.iterrows():
        rel = str(r["filename"]).replace("\\", "/")
        if rel in seen:
            continue
        catalog = rel.split("/")[1]
        lo, hi = r["min_wavelength"], r["max_wavelength"]
        seen[rel] = (
            DATA_NK_DIR / rel,
            str(r["filename_no_ext"]),
            catalog,
            None if pd.isna(lo) else float(lo),
            None if pd.isna(hi) else float(hi),
        )
    return sorted(seen.values(), key=lambda e: (e[2], e[1], str(e[0])))


def row_for(entry: tuple) -> dict:
    """Build the (rounded) row for one entry of :func:`glass_entries`.

    Args:
        entry: A tuple from :func:`glass_entries`.

    Returns:
        Row dict keyed by the table columns.
    """
    row = build_row(*entry)
    for col in _FLOAT_COLUMNS:
        row[col] = round_sigfigs(float(row[col]))
    return row


def build_table() -> pd.DataFrame:
    """Build the full table (slow: evaluates every material file).

    Returns:
        DataFrame with the columns :data:`TABLE_COLUMNS`.
    """
    rows = [row_for(e) for e in glass_entries()]
    return pd.DataFrame(rows, columns=list(TABLE_COLUMNS))


def main(argv: list[str] | None = None) -> None:
    """Build the table and write it.

    Args:
        argv: Command-line arguments (default ``sys.argv``).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    df = build_table()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False, lineterminator="\n")
    size = args.output.stat().st_size
    print(f"Wrote {len(df)} glasses to {args.output} ({size / 1e6:.2f} MB)")
    if size > 1_000_000:
        print("CSV exceeds 1 MB: consider gzip (GlassTable reads .csv only).")


if __name__ == "__main__":
    main()
