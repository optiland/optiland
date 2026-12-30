"""Material name resolution engine: filtering, scoring, and match_policy.

Split out of ``optiland.materials.registry`` — everything here is a pure
function of a candidate DataFrame and the caller's search parameters, with
no dependency on `MaterialRegistry` instance state.

Kramer Harrison, 2025
"""

from __future__ import annotations

import pathlib
import warnings
from importlib import resources

import pandas as pd

from optiland._suggest import did_you_mean
from optiland.materials._catalog_parsing import _levenshtein
from optiland.materials.material_spec import MatchPolicy
from optiland.materials.warnings import OptilandMaterialWarning

_DATA_NK_DIR = str(resources.files("optiland.database").joinpath("data-nk"))


def resolve_with_row(
    df: pd.DataFrame,
    name: str,
    catalog: str | None,
    reference: str | None,
    match_policy: MatchPolicy,
    min_wavelength: float | None,
    max_wavelength: float | None,
    *,
    match_cache: dict | None = None,
) -> tuple[str, dict]:
    """Resolve a material against ``df`` and return ``(path, metadata_row_dict)``.

    ``match_cache`` may hold the scored candidate frames from earlier calls.
    Only the filtering and scoring are cached; match-policy warnings are still
    emitted on every call.
    """
    key = (id(df), name, catalog, reference, min_wavelength, max_wavelength)
    if match_cache is not None and key in match_cache:
        filtered_df, search_df = match_cache[key]
    else:
        search_df = _prefilter_by_catalog(df, catalog)
        filtered_df = _find_matches(
            search_df, name, reference, min_wavelength, max_wavelength
        )
        if match_cache is not None:
            match_cache[key] = (filtered_df, search_df)
    _raise_if_no_matches(filtered_df, name, catalog, reference, search_df)

    _apply_match_policy(filtered_df, name, catalog, match_policy, search_df)

    row = filtered_df.iloc[0].to_dict()
    return _row_to_path(row), row


def _prefilter_by_catalog(df: pd.DataFrame, catalog: str | None) -> pd.DataFrame:
    """Restrict ``df`` to a single manufacturer catalog, if given."""
    if catalog is None:
        return df
    catalog_lower = catalog.lower()
    filtered = df[df["catalog_dir"].str.lower() == catalog_lower].copy()
    if filtered.empty:
        known = sorted(df["catalog_dir"].dropna().unique())
        raise ValueError(
            f"No catalog '{catalog}' found in the material database."
            f"{did_you_mean(catalog, known)} "
            "List the available catalogs with "
            "MaterialRegistry.instance().list_catalogs()."
        )
    return filtered


def _raise_if_no_matches(
    filtered_df: pd.DataFrame,
    name: str,
    catalog: str | None,
    reference: str | None,
    candidates: pd.DataFrame | None = None,
) -> None:
    """Raise ``ValueError`` if no candidate rows survived filtering.

    Args:
        filtered_df: The rows that survived name/reference filtering.
        name: The requested material name.
        catalog: The catalog the search was scoped to, if any.
        reference: The reference the search was scoped to, if any.
        candidates: The rows searched, used to build a "did you mean"
            suggestion from their ``name`` column.
    """
    if not filtered_df.empty:
        return
    msg = f"No matches found for material '{name}'"
    if catalog:
        msg += f" in catalog '{catalog}'"
    if reference:
        msg += f" with reference '{reference}'"
    msg += "."
    if candidates is not None and "name" in candidates:
        msg += did_you_mean(name, candidates["name"].dropna().unique())
    raise ValueError(msg)


def _apply_match_policy(
    filtered_df: pd.DataFrame,
    name: str,
    catalog: str | None,
    match_policy: MatchPolicy,
    search_df: pd.DataFrame,
) -> None:
    """Enforce ``match_policy`` for a non-exact or ambiguous top match."""
    best_score = filtered_df["similarity_score"].iloc[0]
    exact_mask = filtered_df["similarity_score"] == 0
    n_exact_files = (
        int(filtered_df.loc[exact_mask, "filename"].nunique())
        if exact_mask.any()
        else 0
    )
    ambiguous_exact = best_score == 0 and n_exact_files > 1

    if best_score <= 0 and not ambiguous_exact:
        return

    if ambiguous_exact and match_policy == MatchPolicy.STRICT:
        raise ValueError(
            _ambiguous_exact_message(filtered_df[exact_mask], name, search_df)
        )

    if catalog is not None:
        _apply_match_policy_with_catalog(
            filtered_df, name, catalog, match_policy, best_score
        )
    else:
        _apply_match_policy_without_catalog(
            filtered_df, name, match_policy, best_score, ambiguous_exact
        )


def _ambiguous_exact_message(
    exact_df: pd.DataFrame, name: str, search_df: pd.DataFrame
) -> str:
    """Explain how to choose between several files that all match exactly.

    Args:
        exact_df: The exact matches, from at least two files.
        name: The requested material name.
        search_df: All rows searched, before any reference was applied.

    Returns:
        A message that only suggests inputs which select a single file.
    """
    # A suggested reference replaces the caller's own, so it must also be
    # unique among the exact matches which that reference had filtered out.
    name_lower = name.lower()
    same_name = search_df[
        (search_df["category_name"].str.lower() == name_lower)
        | (search_df["name"].str.lower() == name_lower)
        | (search_df["filename_no_ext"].str.lower() == name_lower)
    ]
    # catalog= ignores case, so catalogs differing only in case are one catalog.
    catalog_keys = exact_df["catalog_dir"].str.lower()

    if catalog_keys.nunique() == 1:
        return (
            f"Material '{name}' matches {exact_df['filename'].nunique()} entries "
            f"exactly in catalog '{exact_df['catalog_dir'].iloc[0]}'. "
            "Pass reference=<value> to disambiguate, "
            f"one of: {_selecting_references(exact_df, same_name)}."
        )

    msg = (
        f"Material '{name}' matches exactly in multiple catalogs: "
        f"{sorted(exact_df['catalog_dir'].unique())}. "
        "Pass catalog=<name> to disambiguate."
    )
    for key, rows in exact_df.groupby(catalog_keys):
        if rows["filename"].nunique() > 1:
            in_catalog = same_name[same_name["catalog_dir"].str.lower() == key]
            msg += (
                f" For catalog '{rows['catalog_dir'].iloc[0]}', also pass "
                "reference=<value>, "
                f"one of: {_selecting_references(rows, in_catalog)}."
            )
    return msg


def _selecting_references(rows: pd.DataFrame, pool: pd.DataFrame) -> list[str]:
    """Return, for each file in ``rows``, a reference that selects only it.

    The reference filter is a substring search over several columns, so a short
    reference can select other files too ("Li" is found in "Malitson"). The
    file name, then the whole path, is used where the reference is not unique.
    """
    references = []
    for row in rows.drop_duplicates("filename").to_dict("records"):
        filename = row["filename"]
        for value in (row["reference"], pathlib.Path(filename).name, filename):
            if not isinstance(value, str):
                continue  # a user catalog may leave the reference blank
            selected = pool.loc[_reference_mask(pool, value), "filename"]
            if set(selected) == {filename}:
                references.append(value)
                break
    return references


def _apply_match_policy_with_catalog(
    filtered_df: pd.DataFrame,
    name: str,
    catalog: str,
    match_policy: MatchPolicy,
    best_score: float,
) -> None:
    """Apply ``match_policy`` when resolution was scoped to one catalog."""
    if match_policy == MatchPolicy.STRICT:
        raise ValueError(
            f"No exact match for '{name}' in catalog '{catalog}'. "
            "Use the exact name or a less strict match_policy."
        )
    if best_score > 0:
        resolved = filtered_df.iloc[0]["name"]
        warnings.warn(
            f"No exact match for '{name}' in catalog '{catalog}'; "
            f"resolved to '{resolved}'. Use exact name to silence.",
            OptilandMaterialWarning,
            stacklevel=6,
        )


def _apply_match_policy_without_catalog(
    filtered_df: pd.DataFrame,
    name: str,
    match_policy: MatchPolicy,
    best_score: float,
    ambiguous_exact: bool = False,
) -> None:
    """Apply ``match_policy`` when resolution spans all catalogs."""
    if match_policy == MatchPolicy.STRICT:
        top = filtered_df.head(5)["name"].tolist()
        raise ValueError(
            f"No exact match for material '{name}'. "
            f"Top candidates: {top}. "
            "Use match_policy='warn' or 'best' for fuzzy matching."
        )
    if match_policy == MatchPolicy.WARN:
        if best_score > 0:
            resolved = filtered_df.iloc[0]["name"]
            warnings.warn(
                f"Material '{name}' resolved to '{resolved}' via fuzzy match.",
                OptilandMaterialWarning,
                stacklevel=6,
            )
        elif ambiguous_exact:
            catalogs = sorted(
                filtered_df.loc[
                    filtered_df["similarity_score"] == 0, "catalog_dir"
                ].unique()
            )
            resolved_catalog = filtered_df.iloc[0]["catalog_dir"]
            warnings.warn(
                f"Material '{name}' matches exactly in multiple catalogs "
                f"{catalogs}; resolved to catalog '{resolved_catalog}'. "
                "Pass catalog=<name> to disambiguate and silence this "
                "warning.",
                OptilandMaterialWarning,
                stacklevel=6,
            )


def _row_to_path(row: dict) -> str:
    """Resolve a matched row's ``filename`` to an absolute path."""
    filename = row["filename"]
    if not pathlib.Path(filename).is_absolute():
        return str(pathlib.Path(_DATA_NK_DIR) / filename)
    return filename


def _reference_mask(df: pd.DataFrame, reference: str) -> pd.Series:
    """Return which rows of ``df`` the ``reference`` filter keeps."""
    ref_lower = reference.lower()
    return (
        df["category_name"].str.lower().str.contains(ref_lower, na=False, regex=False)
        | df["category_name_full"]
        .str.lower()
        .str.contains(ref_lower, na=False, regex=False)
        | df["reference"].str.lower().str.contains(ref_lower, na=False, regex=False)
        | df["name"].str.lower().str.contains(ref_lower, na=False, regex=False)
        | df["filename"].str.lower().str.contains(ref_lower, na=False, regex=False)
    )


def _find_matches(
    df: pd.DataFrame,
    name: str,
    reference: str | None,
    min_wavelength: float | None,
    max_wavelength: float | None,
) -> pd.DataFrame:
    """Find and score candidate rows for the given name."""
    name_lower = name.lower()

    dfi = df[
        df["category_name"].str.lower().str.contains(name_lower, na=False, regex=False)
        | df["name"].str.lower().str.contains(name_lower, na=False, regex=False)
        | df["filename_no_ext"]
        .str.lower()
        .str.contains(name_lower, na=False, regex=False)
    ].copy()

    if reference:
        dfi = dfi[_reference_mask(dfi, reference)]

    if min_wavelength is not None:
        dfi = dfi[
            (dfi["min_wavelength"] <= min_wavelength)
            & (dfi["max_wavelength"] >= min_wavelength)
        ]
    if max_wavelength is not None:
        dfi = dfi[
            (dfi["min_wavelength"] <= max_wavelength)
            & (dfi["max_wavelength"] >= max_wavelength)
        ]

    if dfi.empty:
        return pd.DataFrame()

    dfi["similarity_score"] = dfi.apply(
        lambda row: min(
            _levenshtein(name_lower, row["category_name"].lower()),
            _levenshtein(name_lower, row["name"].lower()),
            _levenshtein(name_lower, row["filename_no_ext"].lower()),
        ),
        axis=1,
    )

    return dfi.sort_values("similarity_score", kind="stable").reset_index(drop=True)
