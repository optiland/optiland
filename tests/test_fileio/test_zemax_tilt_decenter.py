"""Zemax tilt and decenter attached to a surface (``SCBD``).

``SCBD 1 ...`` tilts and decenters the axis in front of a surface and
``SCBD 2 ...`` after it, at the vertex and before its thickness, like
coordinate break surfaces placed around it. The prescriptions here are
written for these tests: a 45 degree plate, as in the dichroic of #1247.
"""

from __future__ import annotations

import warnings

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


def _scbd_warnings(path: str) -> list[str]:
    """Load a file and return the messages of the warnings about SCBD."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_zemax_file(path)
    return [str(w.message) for w in caught if "SCBD" in str(w.message)]


@pytest.mark.parametrize(
    "before, after",
    [
        # Explicit, decentered then tilted: the dichroic in #1247.
        ("SCBD 1 0 0 0 -0.37 45 0 0", "SCBD 2 0 0 0 0 -45 0 0"),
        # Tilted then decentered, but a single tilt: the order changes nothing.
        ("SCBD 1 1 0 0 0 45 0 0", "SCBD 2 1 0 0 0 -45 0 0"),
    ],
)
def test_scbd_that_is_read_as_written_does_not_warn(
    tmp_path, set_test_backend, before, after
):
    assert _scbd_warnings(_with_scbd(tmp_path, before, after)) == []


@pytest.mark.parametrize("status", [1, 2, 4])
def test_scbd_pickup_or_reverse_after_surface_warns(
    tmp_path, set_test_backend, status
):
    messages = _scbd_warnings(
        _with_scbd(tmp_path, "SCBD 1 0 0 0 0 45 0 0", f"SCBD 2 0 {status} 0 0 -45 0 0")
    )

    assert len(messages) == 1
    assert messages[0].startswith("Surface 3:")
    assert f"SCBD status {status}" in messages[0]


@pytest.mark.parametrize(
    "before, after, surface",
    [
        ("SCBD 1 1 0 0 -0.37 45 0 0", "SCBD 2 0 0 0 0 -45 0 0", 2),
        ("SCBD 1 0 0 0 0 45 0 0", "SCBD 2 1 0 0 0 -45 10 0", 3),
    ],
)
def test_scbd_tilt_then_decenter_warns(
    tmp_path, set_test_backend, before, after, surface
):
    messages = _scbd_warnings(_with_scbd(tmp_path, before, after))

    assert len(messages) == 1
    assert messages[0].startswith(f"Surface {surface}:")
    assert "SCBD order 1" in messages[0]


def test_scbd_line_of_another_kind_warns(tmp_path, set_test_backend):
    path = _write(
        tmp_path,
        "scbd3",
        _plane(0, "INFINITY"),
        _plane(1, "10", "STOP"),
        _surf(2, "TYPE COORDBRK", "SCBD 3 3 1", "DISZ 5"),
        _plane(3, "0"),
    )

    messages = _scbd_warnings(path)

    assert len(messages) == 1
    assert messages[0].startswith("Surface 2: SCBD 3 ")
