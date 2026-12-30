"""Tools exposed by the Optiland MCP server.

Each tool is a thin wrapper over the public Optiland API that returns
JSON-serializable data. This module does not need the ``mcp`` package.

Kramer Harrison, 2026
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import optiland.backend as be
from optiland import samples
from optiland.analysis import Distortion, RayFan, SpotDiagram
from optiland.diagnostics import check_system
from optiland.fileio import (
    load_codev_file,
    load_optiland_file,
    load_oslo_file,
    load_zemax_file,
)

if TYPE_CHECKING:
    from optiland.optic import Optic

_LOADERS = {
    ".json": load_optiland_file,
    ".zmx": load_zemax_file,
    ".seq": load_codev_file,
    ".len": load_oslo_file,
}
_MAX_LENSES = 64


def _json_safe(value: Any) -> Any:
    """Convert nested backend values to strict JSON types.

    Args:
        value: A container, scalar, array or tensor.

    Returns:
        The same data as dicts, lists, strings, numbers and None. NaN and
        infinity become the strings "NaN", "Infinity" and "-Infinity", since
        an infinite radius or thickness is meaningful.
    """
    if value is None or isinstance(value, bool | str | int):
        return value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if not isinstance(value, float):
        return _json_safe(be.to_numpy(value).tolist())
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "Infinity" if value > 0 else "-Infinity"
    return float(value)


class LensSession:
    """Lenses held in memory, and the tools that act on them.

    Args:
        root: The only directory, including its subdirectories, that lens
            files may be loaded from.
    """

    def __init__(self, root: str | Path) -> None:
        """Start with no lenses loaded.

        Args:
            root: The only directory lens files may be loaded from.
        """
        self._given_root = Path(os.path.abspath(root))
        self.root = self._given_root.resolve()
        self._lenses: dict[str, Optic] = {}
        self._handles_given = 0

    def load_lens(
        self, path: str | None = None, sample: str | None = None
    ) -> dict[str, Any]:
        """Load a lens and return the handle used by the other tools.

        Give exactly one of the arguments.

        Args:
            path: An Optiland JSON, Zemax (.zmx), CODE V (.seq) or OSLO (.len)
                file inside the server's root directory.
            sample: The name of a sample lens, such as "CookeTriplet".
        """
        if (path is None) == (sample is None):
            raise ValueError("Give exactly one of 'path' or 'sample'.")
        if path is not None:
            file = self._resolve(path)
            loader = _LOADERS.get(file.suffix.lower())
            if loader is None:
                raise ValueError(
                    f"Unsupported file type '{file.suffix}'. "
                    f"Expected one of: {', '.join(_LOADERS)}."
                )
            lens = loader(str(file))
        else:
            if sample not in samples.__all__:
                raise ValueError(
                    f"Unknown sample '{sample}'. "
                    f"Available: {', '.join(samples.__all__)}."
                )
            lens = getattr(samples, sample)()
        return {"handle": self._add(lens), "num_surfaces": len(lens.surfaces)}

    def describe_lens(self, handle: str) -> dict[str, Any]:
        """Return the prescription, aperture, fields and wavelengths of a lens.

        Lengths are in mm and wavelengths in um.

        Args:
            handle: A handle returned by load_lens.
        """
        return _json_safe(self._get(handle).to_dict())

    def check_lens(self, handle: str) -> dict[str, Any]:
        """Check a lens for common setup problems and how to fix them.

        Args:
            handle: A handle returned by load_lens.
        """
        report = check_system(self._get(handle))
        return {
            "ok": report.ok,
            "diagnostics": [
                {**asdict(item), "severity": item.severity.value} for item in report
            ],
        }

    def first_order(self, handle: str) -> dict[str, Any]:
        """Return the first-order (paraxial) properties of a lens.

        Lengths are in mm. EPL is the entrance pupil location from the first
        surface; XPL (exit pupil) and F2 (back focal point) are relative to
        the image surface.

        Args:
            handle: A handle returned by load_lens.
        """
        paraxial = self._get(handle).paraxial
        quantities = {
            "EFL": paraxial.f2,
            "FNO": paraxial.FNO,
            "EPD": paraxial.EPD,
            "EPL": paraxial.EPL,
            "XPD": paraxial.XPD,
            "XPL": paraxial.XPL,
            "F2": paraxial.F2,
            "magnification": paraxial.magnification,
            "invariant": paraxial.invariant,
        }
        return {name: _json_safe(method()) for name, method in quantities.items()}

    def analyze(
        self,
        handle: str,
        kind: Literal["spot", "rayfan", "distortion"],
        num_rings: int = 6,
        num_points: int = 21,
        include_points: bool = False,
    ) -> dict[str, Any]:
        """Run an analysis on all fields and wavelengths of a lens.

        Args:
            handle: A handle returned by load_lens.
            kind: "spot" (spot radii), "rayfan" (transverse ray errors) or
                "distortion" (percent against field).
            num_rings: Pupil rings traced for "spot", from 1 to 32.
            num_points: Samples along each curve for "rayfan" and
                "distortion", from 3 to 257.
            include_points: For "spot", also return every ray intersection.
        """
        lens = self._get(handle)
        if not 1 <= num_rings <= 32:
            raise ValueError("num_rings must be between 1 and 32.")
        if not 3 <= num_points <= 257:
            raise ValueError("num_points must be between 3 and 257.")
        if kind == "spot":
            result = SpotDiagram(lens, num_rings=num_rings).to_dict()
            if not include_points:
                for field in result["results"]["spots"]:
                    for spot in field:
                        del spot["x"], spot["y"], spot["intensity"]
            return result
        if kind == "rayfan":
            return RayFan(lens, num_points=num_points).to_dict()
        if kind == "distortion":
            return Distortion(lens, num_points=num_points).to_dict()
        raise ValueError("kind must be 'spot', 'rayfan' or 'distortion'.")

    def _add(self, lens: Optic) -> str:
        """Keep a lens and return its handle. A closed handle is not reused."""
        self._require_room(1)
        self._handles_given += 1
        handle = f"lens-{self._handles_given}"
        self._lenses[handle] = lens
        return handle

    def _require_room(self, count: int) -> None:
        """Raise ValueError unless ``count`` more lenses can be kept."""
        if len(self._lenses) + count > _MAX_LENSES:
            raise ValueError(
                f"{len(self._lenses)} lenses are open and {_MAX_LENSES} are allowed, "
                f"but this call needs room for {count} more. Free some with "
                "close_lens(handle)."
            )

    def _get(self, handle: str) -> Optic:
        try:
            return self._lenses[handle]
        except KeyError:
            raise ValueError(
                f"Unknown handle '{handle}'. Open handles: "
                f"{', '.join(self._lenses) or 'none, call load_lens first'}."
            ) from None

    def _resolve(self, path: str) -> Path:
        """Return the file for ``path``, refusing anything outside the root."""
        resolved = self._inside_root(path)
        if not resolved.is_file():
            raise ValueError(f"No such file: {path}")
        return resolved

    def _inside_root(self, path: str) -> Path:
        """Resolve ``path``, which need not exist, and require it in the root."""
        outside = ValueError(f"'{path}' is outside the root directory {self.root}.")
        # Compare as text first, so that an outside path (such as a network
        # share) is refused without being accessed.
        lexical = Path(os.path.abspath(self.root / path))
        if not any(
            lexical.is_relative_to(root) for root in (self.root, self._given_root)
        ):
            raise outside
        # Then follow symbolic links.
        resolved = lexical.resolve()
        if not resolved.is_relative_to(self.root):
            raise outside
        return resolved
