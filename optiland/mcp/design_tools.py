"""Tools of the Optiland MCP server that edit, improve, judge, draw and save.

A tool that changes a lens returns a new handle and leaves the old lens as it
was, so that two versions can be compared. :meth:`DesignSession.save_lens` is
the only tool that writes a file. This module does not need the ``mcp``
package.

Kramer Harrison, 2026
"""

from __future__ import annotations

import copy
import difflib
import io
import itertools
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import matplotlib.pyplot as plt
import pandas as pd

from optiland.analysis import RayFan, SpotDiagram
from optiland.design import REQUIRED, LensSpec, metric_registry
from optiland.diagnostics import check_system
from optiland.fileio import save_optiland_file
from optiland.materials import IdealMaterial, Material
from optiland.materials.material_spec import MatchPolicy
from optiland.materials.registry import MaterialRegistry
from optiland.mcp._edit import (
    apply_changes,
    check_kept,
    check_removal,
    checked_changes,
    checked_insertion,
    remove,
    settle_thicknesses,
    surface_row,
)
from optiland.mcp._search import SearchToken, explore_spec, optimize_lens
from optiland.mcp._system import (
    apply_settings,
    check_settings,
    checked_settings,
    system_row,
)
from optiland.mcp.tools import LensSession, _json_safe
from optiland.mtf import FFTMTF
from optiland.optimization import CancelToken

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from optiland.materials import BaseMaterial
    from optiland.optic import Optic

_MATERIAL_HELP = (
    "Give 'material' as an exact glass name such as 'N-BK7', as 'air', or as "
    "{'name': ..., 'catalog': ...} (optionally with 'reference')."
)
# Looking up a candidate reads its file, so both numbers are bounded.
_MAX_TRIES = 40
_MAX_SUGGESTIONS = 5


# A client must not be able to ask for a calculation that exhausts memory. The
# MTF of a blurred image is calculated again with up to four times the rays, and
# each sampling of it is kept until the report is complete.
_MAX_REQUIREMENTS = 64
_MAX_EVALUATIONS = 2000
_MAX_CANDIDATES = 8
_MAX_SEED = 2**32 - 1
_MAX_MTF_SAMPLINGS = 2
_MAX_OPTIONS = {"num_rays": 256, "num_rings": 32, "num_points": 257, "num_fields": 64}

_PLOTS: dict[str, Callable[[Optic], tuple[Any, ...]]] = {
    "layout": lambda lens: lens.draw(show=False),
    "spot": lambda lens: SpotDiagram(lens).view(show=False),
    "rayfan": lambda lens: RayFan(lens).view(show=False),
    "mtf": lambda lens: FFTMTF(lens).view(),
}
_DPI = 100
_MAX_PIXELS = 1600


class DesignSession(LensSession):
    """A :class:`LensSession` that can also edit, improve, judge, draw and save.

    Attributes:
        cancel_token: Stops the search that runs. The server sets a new one for
            each call of optimize or explore.
    """

    def __init__(self, root: str | Path) -> None:
        """Start with no lenses loaded.

        Args:
            root: The only directory lens files may be loaded from or saved to.
        """
        super().__init__(root)
        self.cancel_token = CancelToken()

    def edit_surface(
        self, handle: str, surface: int, changes: dict[str, Any]
    ) -> dict[str, Any]:
        """Change one surface of a copy of a lens; return the new handle.

        The lens behind ``handle`` is not changed. Pickups and solves are
        applied to the new lens. Lengths are in mm.

        Args:
            handle: Handle of an open lens, such as "lens-1".
            surface: Surface index, 0 for the object surface. describe_lens
                lists the surfaces in order.
            changes: One or more of "radius" (number, or "Infinity" for a flat
                surface), "thickness" (distance to the next surface; "Infinity"
                only for the object), "conic" (number), "material" (glass
                after the surface: an exact name, "air", or
                {"name": ..., "catalog": ...}) and "stop" (true makes this
                surface the aperture stop).
        """
        lens = copy.deepcopy(self._get(handle))
        values = checked_changes(lens, surface, changes)
        if "material" in values:
            values["material"] = _named_material(values["material"])
        try:
            if "thickness" in values and surface:
                settle_thicknesses(lens)
            apply_changes(lens, surface, values)
            lens.updater.update()
        except ArithmeticError as error:
            raise ValueError(f"The edit cannot be applied: {error}") from error
        row = surface_row(lens, surface)
        check_kept(row, values)
        return {"handle": self._add(lens), "surface": _json_safe(row)}

    def insert_surface(
        self, handle: str, surface: int, values: dict[str, Any]
    ) -> dict[str, Any]:
        """Insert a surface into a copy of a lens; return the new handle.

        The gap in front stays, so the lens gets longer by the new thickness.
        A solve on the next surface, such as a quick focus on the image, sets
        the new thickness: read it in the answer, and change the gap before the
        new surface instead.

        Args:
            handle: Handle of an open lens, such as "lens-1".
            surface: The new surface's number, from 1 to that of the image; the
                surfaces from there on move up.
            values: As "changes" of edit_surface. "thickness" (mm) and "material"
                are required; "radius" is flat and "conic" 0 if not given.
        """
        lens = copy.deepcopy(self._get(handle))
        values = checked_insertion(lens, surface, values)
        values["material"] = _named_material(values["material"])
        try:
            settle_thicknesses(lens)
            lens.surfaces.add(index=surface, **values)
            lens.updater.update()
        except ArithmeticError as error:
            raise ValueError(f"The surface cannot be inserted: {error}") from error
        return self._resized(lens, surface_row(lens, surface), [])

    def remove_surface(self, handle: str, surface: int) -> dict[str, Any]:
        """Remove a surface and the gap after it from a copy of a lens.

        Returns the new handle; "dropped" lists the pickups and solves that
        referred to the surface. The medium in front then reaches the next
        surface; a solve on that surface then sets the gap in front.

        Args:
            handle: Handle of an open lens, such as "lens-1".
            surface: Surface number, not the object, the image or the stop.
        """
        lens = copy.deepcopy(self._get(handle))
        check_removal(lens, surface)
        try:
            settle_thicknesses(lens)
            row = surface_row(lens, surface)
            dropped = remove(lens, surface)
            lens.updater.update()
        except ArithmeticError as error:
            raise ValueError(f"The surface cannot be removed: {error}") from error
        return self._resized(lens, row, dropped)

    def _resized(
        self, lens: Optic, row: dict[str, Any], dropped: list[str]
    ) -> dict[str, Any]:
        """Store a lens that got or lost a surface; return the answer."""
        answer = _json_safe(
            {
                "surface": row,
                "stop": next(
                    (i for i, s in enumerate(lens.surfaces) if s.is_stop), None
                ),
                "surfaces": len(lens.surfaces),
                "dropped": dropped,
            }
        )
        return {"handle": self._add(lens)} | answer

    def edit_system(
        self,
        handle: str,
        aperture: dict[str, Any] | None = None,
        fields: dict[str, Any] | None = None,
        wavelengths: dict[str, Any] | None = None,
        ray_aiming: Literal["paraxial", "iterative", "robust"] | None = None,
    ) -> dict[str, Any]:
        """Change system settings of a lens copy; return the new handle.

        Give one or more; each replaces the old. The answer has all four;
        "dropped" lists lost vignetting factors and weights.

        Args:
            handle: Handle of an open lens, such as "lens-1".
            aperture: {"type", "value"}: "EPD" (mm), "imageFNO", "objectNA" or
                "float_by_stop_size" (stop diameter, mm).
            fields: {"type", "points"}: "angle" (deg), "object_height",
                "paraxial_image_height" or "real_image_height" (mm). A point is y
                or [x, y].
            wavelengths: {"values", "primary"}: in um; primary is an index from 0.
            ray_aiming: "paraxial", "iterative" or "robust".
        """
        original = self._get(handle)
        settings = checked_settings(aperture, fields, wavelengths, ray_aiming)
        lens = copy.deepcopy(original)
        dropped = apply_settings(lens, settings)
        try:
            check_settings(lens, settings)
            lens.updater.update()
        except ArithmeticError as error:
            raise ValueError(f"The change cannot be applied: {error}") from error
        answer = _json_safe(system_row(lens) | {"dropped": dropped})
        return {"handle": self._add(lens)} | answer

    def render(
        self, handle: str, kind: Literal["layout", "spot", "rayfan", "mtf"]
    ) -> bytes:
        """Draw a lens and return a PNG image.

        Args:
            handle: Handle of an open lens, such as "lens-1".
            kind: "layout" (cross section with rays), "spot" (spot diagram),
                "rayfan" (transverse ray errors) or "mtf" (FFT MTF of the
                primary wavelength).
        """
        lens = self._get(handle)
        if kind not in _PLOTS:
            raise ValueError(f"kind must be one of {', '.join(_PLOTS)}.")
        if not check_system(lens).ok:
            raise ValueError(
                "This lens cannot be drawn until it is complete. Call "
                "check_lens for what is missing and how to fix it."
            )
        # Tracing records ray data on the lens, so draw a copy.
        work = copy.deepcopy(lens)
        before = set(plt.get_fignums())
        try:
            figure = _PLOTS[kind](work)[0]
            width, height = figure.get_size_inches()
            buffer = io.BytesIO()
            figure.savefig(
                buffer,
                format="png",
                dpi=min(_DPI, _MAX_PIXELS / max(width, height)),
                bbox_inches="tight",
            )
        except (ArithmeticError, NotImplementedError) as error:
            raise ValueError(f"Cannot draw '{kind}': {error}") from error
        finally:
            for number in set(plt.get_fignums()) - before:
                plt.close(number)
        return buffer.getvalue()

    def save_lens(
        self, handle: str, path: str, overwrite: bool = False
    ) -> dict[str, Any]:
        """Save a lens as an Optiland JSON file in the server's root directory.

        Args:
            handle: Handle of an open lens, such as "lens-1".
            path: A .json file inside the root directory; relative paths start
                there. Its folder must exist.
            overwrite: Replace the file if it exists.
        """
        lens = self._get(handle)
        file = self._inside_root(path)
        if file.suffix.lower() != ".json":
            raise ValueError(f"save_lens writes only .json files, not '{path}'.")
        # On Windows, "name:stream" writes into another file.
        if any(":" in part for part in file.relative_to(self.root).parts):
            raise ValueError(f"Remove ':' from the file name in '{path}'.")
        if not file.parent.is_dir():
            raise ValueError(
                f"The folder of '{path}' does not exist. Save into an existing folder."
            )
        if file.is_dir():
            raise ValueError(f"'{path}' is a folder. Give a file name.")
        if file.exists() and not overwrite:
            raise ValueError(
                f"'{path}' exists. Choose another name or pass overwrite=True."
            )
        try:
            # Written aside and moved, so that a failure leaves no partial file.
            with tempfile.TemporaryDirectory(dir=file.parent) as folder:
                draft = Path(folder) / file.name
                save_optiland_file(lens, draft)
                os.replace(draft, file)
        except (OSError, TypeError, ValueError) as error:
            raise ValueError(f"Could not save '{path}': {error}") from error
        return {"path": str(file)}

    def close_lens(self, handle: str) -> dict[str, Any]:
        """Forget a lens to free its place; unsaved changes are lost.

        Args:
            handle: Handle of an open lens, such as "lens-1".
        """
        self._get(handle)
        del self._lenses[handle]
        return {"closed": handle, "open_lenses": len(self._lenses)}

    def evaluate_spec(self, handle: str, spec: dict[str, Any]) -> dict[str, Any]:
        """Judge a lens against a spec: pass, fail or error per requirement.

        Each result has the worst value, its limits, the margin (negative if
        violated) and where it occurs. The lens is not changed. MTF is
        monochromatic.

        Args:
            handle: Handle of an open lens, such as "lens-1".
            spec: {"efl": mm, "fno": number, "hfov": half field in degrees},
                optionally "max_ttl" and "min_bfd" (mm), "efl_tol" and
                "fno_tol" (relative), and "requirements", a list of
                {"metric": name, "min": x, "max": y, "options": {...}}.
                list_metrics gives the metric names, units and options. Do not
                repeat a metric the values above already bound. Example:
                {"efl": 50, "fno": 5, "hfov": 20, "requirements": [{"metric":
                "mtf", "min": 0.3, "options": {"frequency": 50}}]}
        """
        lens = self._get(handle)
        return _json_safe(_parse_spec(spec).evaluate(lens).to_dict())

    def optimize(
        self, handle: str, spec: dict[str, Any], max_evaluations: int = 400
    ) -> dict[str, Any]:
        """Optimize a copy of a lens towards a spec; return the new handle.

        The lens behind ``handle`` is not changed. Radii and thicknesses vary;
        glasses, aperture and fields stay. This is a local search: it improves
        a lens that is close to the spec and seldom rescues one that is not. A
        limit far out of reach can keep it from meeting the others, so tighten
        a hard one in steps. Mirror systems are not supported.
        The new lens can still fail the spec, so read "passed" and "message".
        "merit_before" and "merit_after" are the optimizer's error sum, lower
        is better. "stopped_by" is "evaluations" or "time" if a limit ended the
        search, else null; the lens is then the best one so far, and calling
        optimize on the new handle continues. "report" is that of
        evaluate_spec. A call may run for about 3 minutes.

        Args:
            handle: Handle of an open lens, such as "lens-1".
            spec: The spec, as for evaluate_spec.
            max_evaluations: Merit evaluations to spend, from 1 to 2000. The
                step that is running is finished, so a few more are possible.
        """
        lens = self._get(handle)
        parsed = _parse_spec(spec)
        budget = _whole("max_evaluations", max_evaluations, 1, _MAX_EVALUATIONS)
        self._require_room(1)
        better, result = optimize_lens(
            lens, parsed, budget, SearchToken(self.cancel_token)
        )
        return {"handle": self._add(better)} | _json_safe(result)

    def explore(
        self, spec: dict[str, Any], n: int = 4, seed: int | None = None
    ) -> dict[str, Any]:
        """Generate lenses for a spec, optimize them and rank them.

        Often no candidate meets a demanding spec. "passed" is then false, and
        "message" and the reports say what is missing. Each candidate has its
        own "handle", so the best can be edited, optimized or saved.
        "stopped_by" is "time" if the time limit ended the search, else null;
        some candidates are then not fully optimized. A call takes minutes.
        Needs the optional protolens package, whose first use downloads its
        model.

        Args:
            spec: The spec, as for evaluate_spec.
            n: Number of lenses to generate, from 1 to 8. More take longer.
            seed: Integer from 0, to repeat a search; random if left out.
        """
        parsed = _parse_spec(spec)
        count = _whole("n", n, 1, _MAX_CANDIDATES)
        if seed is not None:
            _whole("seed", seed, 0, _MAX_SEED)
        self._require_room(count)
        found, result = explore_spec(
            parsed, count, seed, SearchToken(self.cancel_token)
        )
        candidates = [
            {"rank": c.rank, "handle": self._add(c.optic), "source": c.source}
            | {"passed": c.report.passed, "report": c.report.to_dict()}
            for c in found
        ]
        return _json_safe(result | {"candidates": candidates})

    def list_metrics(self) -> dict[str, Any]:
        """List what a spec requirement can bound: name, unit and options.

        An option shown as "required" has no default. efl_mm, fno and hfov_deg
        are always bounded by the spec's "efl", "fno" and "hfov"; ttl_mm and
        bfd_mm are too if the spec sets "max_ttl" or "min_bfd".
        """
        return {
            "metrics": [
                {
                    "name": metric.name,
                    "label": metric.label,
                    "unit": metric.unit,
                    "options": {
                        name: "required" if default is REQUIRED else default
                        for name, default in metric.options.items()
                    },
                    "description": metric.description,
                }
                for metric in metric_registry
            ]
        }


def _whole(name: str, value: Any, low: int, high: int) -> int:
    """``value``, if it is an integer from ``low`` to ``high``."""
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not low <= value <= high
    ):
        raise ValueError(f"{name} must be an integer from {low} to {high}.")
    return value


def _named_material(value: Any) -> BaseMaterial:
    """The material a client named, without guessing at a near match.

    Raises:
        ValueError: If the value does not identify exactly one material.
    """
    spec = {"name": value} if isinstance(value, str) else value
    if (
        not isinstance(spec, Mapping)
        or not spec.get("name")
        or set(spec) - {"name", "catalog", "reference"}
        or not all(isinstance(item, str) for item in spec.values())
    ):
        raise ValueError(f"{value!r} does not name a material. {_MATERIAL_HELP}")
    name = spec["name"]
    if name.lower() == "air":
        return IdealMaterial(n=1.0)
    if name.lower() == "mirror":
        raise ValueError("This tool cannot turn a surface into a mirror.")
    try:
        return _strict_material(spec)
    except ValueError as error:
        # The library's message can name catalogs and candidates that a strict
        # lookup then refuses, so suggest only what has been tried.
        raise ValueError(
            f"{value!r} does not identify exactly one material. {_advice(name)}"
        ) from error


def _strict_material(spec: Mapping[str, str]) -> Material:
    return Material(
        spec["name"],
        reference=spec.get("reference"),
        catalog=spec.get("catalog"),
        match_policy=MatchPolicy.STRICT,
    )


def _advice(name: str) -> str:
    """Name the specs close to ``name`` that edit_surface accepts."""
    found: dict[str, str] = {}
    for spec in itertools.islice(_candidates(name), _MAX_TRIES):
        try:
            file = _strict_material(spec).filename
        except ValueError:
            continue
        found.setdefault(str(file), json.dumps(spec))
        if len(found) == _MAX_SUGGESTIONS:
            break
    if not found:
        return f"No close match was found. {_MATERIAL_HELP}"
    return f"Give 'material' as one of: {'; '.join(found.values())}."


def _candidates(name: str) -> Iterator[dict[str, str]]:
    """Specs that might identify a material like ``name``, likeliest first."""
    table = MaterialRegistry.instance().built_in_df
    columns = [
        table[key].fillna("").str.lower()
        for key in ("filename_no_ext", "category_name", "name")
    ]
    wanted = name.lower()
    exact = pd.concat(columns, axis=1).eq(wanted).any(axis=1)
    if exact.any():
        rows = table[exact].to_dict("records")
        catalogs = dict.fromkeys(Path(row["filename"]).parent.name for row in rows)
        yield from ({"name": name, "catalog": catalog} for catalog in catalogs)
        for row in rows:
            yield {"name": name, "reference": str(row["reference"])}
        return
    near = columns[0].str.contains(wanted, regex=False) | columns[2].str.contains(
        wanted, regex=False
    )
    rows = table[near]
    if rows.empty:
        pool = sorted(set(columns[0]) | set(columns[1]))
        order = {m: i for i, m in enumerate(difflib.get_close_matches(wanted, pool))}
        # Closest name first, so that the limit on suggestions keeps it.
        rank = columns[0].map(order).fillna(columns[1].map(order))
        rows = table.loc[rank.dropna().sort_values(kind="stable").index]
    for row in rows.to_dict("records"):
        short, catalog = str(row["filename_no_ext"]), Path(row["filename"]).parent.name
        yield {"name": short}
        yield {"name": short, "catalog": catalog}
        yield {"name": str(row["category_name"]), "reference": str(row["reference"])}


def _parse_spec(data: Mapping[str, Any]) -> LensSpec:
    try:
        spec = LensSpec.from_dict(data)
    except TypeError as error:
        raise ValueError(
            "The spec is malformed: 'requirements' must be a list of objects, and "
            f"each 'options' an object ({error})."
        ) from error
    if len(spec.requirements) > _MAX_REQUIREMENTS:
        raise ValueError(f"A spec may have at most {_MAX_REQUIREMENTS} requirements.")
    for requirement in spec.requirements:
        for name, value in requirement.options.items():
            if name in _MAX_OPTIONS and value > _MAX_OPTIONS[name]:
                raise ValueError(f"{name} must be at most {_MAX_OPTIONS[name]}.")
    samplings = {
        r.options.get("num_rays") for r in spec.requirements if r.metric == "mtf"
    }
    if len(samplings) > _MAX_MTF_SAMPLINGS:
        raise ValueError(
            "The MTF requirements of a spec may use at most "
            f"{_MAX_MTF_SAMPLINGS} different values of num_rays."
        )
    return spec
