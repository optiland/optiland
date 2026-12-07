"""Zemax surfaces set to "Ignore This Surface" are left out of the system.

The flag is the sixth number of a surface's ``HIDE`` line. The prescription is
written for these tests: a strong lens that is ignored, in front of a weak lens
that holds the stop.
"""

from __future__ import annotations

import pytest
from numpy.testing import assert_allclose

import optiland.backend as be
from optiland.fileio import load_zemax_file

_HEADER = """VERS 140730
MODE SEQ
UNIT MM
ENPD 10
GCAT SCHOTT
FTYP 0 0 1 1 0 0 0
YFLN 0
WAVM 1 0.5875618 1
PWAV 1
"""


def _surf(index: int, *lines: str) -> str:
    body = "".join(f"  {line}\n" for line in ("TYPE STANDARD", *lines))
    return f"SURF {index}\n{body}"


def _load(tmp_path, name: str, *surfaces: list[str]):
    """Write a file of the given surfaces, numbered in order, and load it."""
    path = tmp_path / f"{name}.zmx"
    body = "".join(_surf(i, *lines) for i, lines in enumerate(surfaces))
    path.write_text(_HEADER + body, encoding="utf-8")
    return load_zemax_file(str(path))


_OBJECT = ["CURV 0", "DISZ INFINITY"]
_FRONT = ["CURV 0.05", "DISZ 3", "GLAS N-BK7"]
_BACK = ["CURV -0.05", "DISZ 5"]
_LENS = [
    ["STOP", "CURV 0.01", "DISZ 4", "GLAS N-BK7"],
    ["CURV -0.01", "DISZ 90"],
    ["CURV 0", "DISZ 0"],
]


def _hide(flag: int) -> str:
    return f"HIDE 0 0 0 0 0 {flag} 0 0 0 0"


def _positions(optic) -> list[float]:
    return [float(surface.geometry.cs.z) for surface in optic.surfaces][1:]


def test_ignored_surfaces_and_thicknesses_are_left_out(set_test_backend, tmp_path):
    flagged = _load(
        tmp_path,
        "flagged",
        _OBJECT,
        [*_FRONT, _hide(1)],
        [*_BACK, _hide(1)],
        *_LENS,
    )
    removed = _load(tmp_path, "removed", _OBJECT, *_LENS)

    assert flagged.surfaces.num_surfaces == removed.surfaces.num_surfaces == 4
    assert flagged.surfaces.stop_index == removed.surfaces.stop_index
    assert_allclose(_positions(flagged), _positions(removed))
    assert_allclose(
        be.to_numpy(flagged.paraxial.f2()), be.to_numpy(removed.paraxial.f2())
    )


@pytest.mark.parametrize("hide_line", [_hide(0), "HIDE 0"])
def test_surfaces_without_the_flag_are_kept(set_test_backend, tmp_path, hide_line):
    optic = _load(
        tmp_path,
        "kept",
        _OBJECT,
        [*_FRONT, hide_line],
        [*_BACK, hide_line],
        *_LENS,
    )

    assert optic.surfaces.num_surfaces == 6


def test_ignored_coordinate_break_does_not_move_the_system(set_test_backend, tmp_path):
    path = tmp_path / "break.zmx"
    ignored_break = (
        "SURF 1\n  TYPE COORDBRK\n  CURV 0\n  PARM 2 7\n  HIDE 0 0 0 0 0 1\n  DISZ 3\n"
    )
    after = "".join(_surf(i + 2, *lines) for i, lines in enumerate(_LENS))
    path.write_text(_HEADER + _surf(0, *_OBJECT) + ignored_break + after, "utf-8")

    optic = load_zemax_file(str(path))
    removed = _load(tmp_path, "removed", _OBJECT, *_LENS)

    assert optic.surfaces.num_surfaces == 4
    assert_allclose(_positions(optic), _positions(removed))
    assert float(optic.surfaces[1].geometry.cs.rx) == 0
