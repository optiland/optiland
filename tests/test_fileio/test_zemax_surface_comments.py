"""Zemax surface comments (``COMM``) become the comments of the surfaces.

The prescriptions are written for these tests.
"""

from __future__ import annotations

from optiland.fileio import load_zemax_file

_HEADER = """VERS 140730
MODE SEQ
UNIT MM
ENPD 4
GCAT SCHOTT
FTYP 0 0 1 1 0 0 0
YFLN 0
WAVM 1 0.55 1
PWAV 1
"""

_OBJECT = ["TYPE STANDARD", "CURV 0", "DISZ INFINITY"]
_STOP = ["TYPE STANDARD", "STOP", "CURV 0", "DISZ 5"]
_LENS = ["TYPE STANDARD", "CURV 0.02", "DISZ 3", "GLAS N-BK7"]
_IMAGE = ["TYPE STANDARD", "CURV 0", "DISZ 0"]
_BREAK = ["TYPE COORDBRK", "CURV 0", "DISZ 0", "PARM 3 10"]


def _comments(tmp_path, *surfaces: list[str]) -> list[str]:
    """Write a file of the given surfaces, load it and return the comments."""
    body = "".join(
        f"SURF {index}\n" + "".join(f"  {line}\n" for line in lines)
        for index, lines in enumerate(surfaces)
    )
    path = tmp_path / "comments.zmx"
    path.write_text(_HEADER + body, encoding="utf-8")
    return [surface.comment for surface in load_zemax_file(str(path)).surfaces]


def test_comments_are_read(set_test_backend, tmp_path):
    comments = _comments(
        tmp_path,
        ["COMM far target", *_OBJECT],
        ["COMM my stop", *_STOP],
        ["COMM LJ1598L1", *_LENS],
        ["COMM image", *_IMAGE],
    )
    assert comments == ["far target", "my stop", "LJ1598L1", "image"]


def test_surface_without_a_comment_has_an_empty_one(set_test_backend, tmp_path):
    comments = _comments(
        tmp_path, _OBJECT, ["COMM my stop", *_STOP], _LENS, ["COMM", *_IMAGE]
    )
    assert comments == ["", "my stop", "", ""]


def test_comments_stay_on_their_surfaces_around_a_coordinate_break(
    set_test_backend, tmp_path
):
    """The break is not a surface of the optic, so its comment is dropped."""
    comments = _comments(
        tmp_path,
        _OBJECT,
        ["COMM my stop", *_STOP],
        ["COMM tilt", *_BREAK],
        ["COMM my lens", *_LENS],
        _IMAGE,
    )
    assert comments == ["", "my stop", "my lens", ""]
