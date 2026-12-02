"""Zemax tilt and decenter attached to a surface (``SCBD``).

``SCBD 1 ...`` tilts and decenters the axis in front of a surface and
``SCBD 2 ...`` after it, at the vertex and before its thickness, like
coordinate break surfaces placed around it. The prescriptions here are
written for these tests: a 45 degree plate, as in the dichroic of #1247.
"""

from __future__ import annotations

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file
from tests.utils import assert_allclose

_HEADER = """VERS 221026 46 20120530 20120530
MODE SEQ
NAME {name}
UNIT MM X W X CM MR CPMM
ENPD 10
GCAT SCHOTT
FTYP 0 0 1 1 0 0 0 1
XFLN 0
YFLN 0
FWGN 1
WAVM 1 0.5875618 1
PWAV 1
"""

_GLASS = "GLAS N-BK7 0 0 1.5168 64.17 0 0 0 0 0 0"


def _surf(index: int, *lines: str) -> str:
    body = "".join(f"  {line}\n" for line in lines)
    return f"SURF {index}\n{body}"


def _plane(index: int, thickness: str, *extra: str) -> str:
    return _surf(
        index, "TYPE STANDARD", 'CURV 0.0 0 0 0 0 ""', f"DISZ {thickness}", *extra
    )


def _break(index: int, thickness: str, dx=0.0, dy=0.0, tx=0.0, ty=0.0, tz=0.0) -> str:
    params = [f"PARM {i} {v}" for i, v in enumerate((dx, dy, tx, ty, tz, 0), start=1)]
    return _surf(index, "TYPE COORDBRK", *params, f"DISZ {thickness}")


def _write(tmp_path, name: str, *surfaces: str) -> str:
    path = tmp_path / f"{name}.zmx"
    path.write_text(_HEADER.format(name=name) + "".join(surfaces), encoding="utf-8")
    return str(path)


def _with_scbd(tmp_path, before: str, after: str) -> str:
    """A plate tilted by SCBD on its front, returned by SCBD after its back."""
    return _write(
        tmp_path,
        "scbd",
        _plane(0, "INFINITY"),
        _plane(1, "10", "STOP"),
        _plane(2, "5", _GLASS, before),
        _plane(3, "20", after),
        _plane(4, "0"),
    )


def _with_breaks(tmp_path, dx, dy, tx, ty, tz, back_tx) -> str:
    """The same plate, written with explicit coordinate break surfaces."""
    return _write(
        tmp_path,
        "coordbrk",
        _plane(0, "INFINITY"),
        _plane(1, "10", "STOP"),
        _break(2, "0", dx=dx, dy=dy, tx=tx, ty=ty, tz=tz),
        _plane(3, "5", _GLASS),
        _plane(4, "0"),
        _break(5, "20", tx=back_tx),
        _plane(6, "0"),
    )


def _image_points(optic) -> be.ndarray:
    """Where rays across the pupil land on the image surface."""
    points = []
    for px, py in [(0.0, 0.0), (0.0, 0.7), (0.0, -0.7), (0.7, 0.0), (-0.5, 0.5)]:
        rays = optic.trace_generic(0.0, 0.0, px, py, optic.primary_wavelength)
        points.append([be.to_numpy(v).ravel()[0] for v in (rays.x, rays.y, rays.z)])
    return be.array(points)


@pytest.mark.parametrize(
    "dx, dy, tx, ty, tz",
    [
        (0.0, -0.37, 45.0, 0.0, 0.0),  # the dichroic in #1247
        (0.5, 0.2, 10.0, -20.0, 5.0),
    ],
)
def test_scbd_traces_like_coordinate_breaks(
    tmp_path, set_test_backend, dx, dy, tx, ty, tz
):
    scbd = load_zemax_file(
        _with_scbd(
            tmp_path,
            f"SCBD 1 0 0 {dx} {dy} {tx} {ty} {tz}",
            f"SCBD 2 0 0 0 0 {-tx} 0 0",
        )
    )
    breaks = load_zemax_file(_with_breaks(tmp_path, dx, dy, tx, ty, tz, -tx))

    # Coordinate breaks fold into the next surface, so both load the same surfaces.
    assert scbd.surfaces.num_surfaces == breaks.surfaces.num_surfaces
    assert_allclose(_image_points(scbd), _image_points(breaks), atol=1e-9)


def test_scbd_is_not_ignored(tmp_path, set_test_backend):
    tilted = load_zemax_file(
        _with_scbd(tmp_path, "SCBD 1 0 0 0 -0.37 45 0 0", "SCBD 2 0 0 0 0 -45 0 0")
    )
    flat = load_zemax_file(
        _with_scbd(tmp_path, "SCBD 1 0 0 0 0 0 0 0", "SCBD 2 0 0 0 0 0 0 0")
    )

    # The tilted plate shifts the beam sideways; an untilted one does not.
    shift = _image_points(tilted)[:, 1] - _image_points(flat)[:, 1]
    assert float(be.max(be.abs(shift))) > 0.1
