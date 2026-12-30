"""The order of the decenters and tilts of a Zemax coordinate break.

With order flag (``PARM 6``) 0, a break decenters, then tilts about X, the new Y and
the new Z. With any other value it tilts about Z, the new Y and the new X, then
decenters. A break that does one thing only is the same in both, so a chain of such
breaks says what one break with several must do.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import optiland.backend as be
from optiland.fileio import load_zemax_file, save_zemax_file
from optiland.fileio.zemax.writer.formatter import OpticToZemaxConverter
from optiland.optic import Optic
from optiland.rays import RealRays
from tests.utils import assert_allclose

_HEADER = """VERS 240000 3 0
MODE SEQ
UNIT MM X W X CM MR CPMM
ENPD 10
WAVM 1 0.55 1
PWAV 1
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
"""


def _surf(index: int, *lines: str) -> str:
    return f"SURF {index}\n" + "".join(f"  {line}\n" for line in lines)


def _plane(index: int, thickness: str) -> str:
    return _surf(index, "TYPE STANDARD", "CURV 0.0", f"DISZ {thickness}")


def _break(
    index: int, thickness: str, dx=0.0, dy=0.0, tx=0.0, ty=0.0, tz=0.0, order=0
) -> str:
    values = (dx, dy, tx, ty, tz, order)
    parms = [f"PARM {n} {value}" for n, value in enumerate(values, start=1)]
    return _surf(index, "TYPE COORDBRK", *parms, f"DISZ {thickness}")


def _write(tmp_path, name: str, *surfaces: str) -> str:
    path = tmp_path / f"{name}.zmx"
    path.write_text(_HEADER + "".join(surfaces), encoding="utf-8")
    return str(path)


def _frame(optic, index: int = -1):
    """Origin and axes (columns) of a surface, in global coordinates."""
    origin, axes = optic.surfaces[index].geometry.cs.get_effective_transform()
    return be.to_numpy(origin), be.to_numpy(axes)


def _assert_same_frame(first, second) -> None:
    assert_allclose(first[0], second[0], atol=1e-9)
    assert_allclose(first[1], second[1], atol=1e-9)


@pytest.mark.parametrize("order", [0, 1])
@pytest.mark.parametrize(
    "dx, dy, tx, ty, tz",
    [
        (1.0, 2.0, 30.0, 40.0, 50.0),
        (0.0, 0.0, -90.0, -90.0, 0.0),
        (1.0, 2.0, 90.0, -45.0, 90.0),
        (1.0, 2.0, 20.0, 0.0, 0.0),
    ],
)
def test_one_break_is_a_chain_of_single_steps(
    tmp_path, set_test_backend, order, dx, dy, tx, ty, tz
):
    one = _write(
        tmp_path,
        "one",
        _plane(0, "0"),
        _break(1, "7", dx=dx, dy=dy, tx=tx, ty=ty, tz=tz, order=order),
        _plane(2, "0"),
    )
    decenter = {"dx": dx, "dy": dy}
    tilts = [{"tx": tx}, {"ty": ty}, {"tz": tz}]
    steps = [decenter, *tilts] if order == 0 else [*tilts[::-1], decenter]
    chain = _write(
        tmp_path,
        "chain",
        _plane(0, "0"),
        *(
            _break(number, "7" if number == len(steps) else "0", **step)
            for number, step in enumerate(steps, start=1)
        ),
        _plane(len(steps) + 1, "0"),
    )

    _assert_same_frame(
        _frame(load_zemax_file(one)), _frame(load_zemax_file(chain))
    )


def test_break_of_order_1_with_negated_values_returns(tmp_path, set_test_backend):
    """The way back that OpticStudio's manual describes for a compound break."""
    values = {"dx": 1.0, "dy": 2.0, "tx": 30.0, "ty": 40.0, "tz": 50.0}
    path = _write(
        tmp_path,
        "return",
        _plane(0, "0"),
        _break(1, "0", **values),
        _break(2, "0", **{key: -value for key, value in values.items()}, order=1),
        _plane(3, "0"),
    )

    _assert_same_frame(_frame(load_zemax_file(path)), (np.zeros(3), np.eye(3)))


def test_collimating_off_axis_parabola_with_two_tilts(tmp_path, set_test_backend):
    """Light from the focus of a parabola leaves along its axis, as the file says.

    The parent paraboloid (focal length 25.4 mm, vertex at x = -25.4) has its axis
    along x. A point source at the focus, the origin, sends rays along +z to the mirror
    at (0, 0, 50.8). The mirror's axes are turned by -90 about x and then -90 about the
    new y, which points its z along -x. Every ray must leave along +x.
    """
    focal = 25.4
    path = _write(
        tmp_path,
        "oap",
        _plane(0, "0"),
        _break(1, "0", dx=-focal, tx=-90.0, ty=-90.0),
        _surf(
            2,
            "TYPE STANDARD",
            f"CURV {-1 / (2 * focal)!r}",
            "CONI -1",
            "GLAS MIRROR 0 0 1.5 40 0 0 0 0 0 0",
            f"DISZ {-focal}",
        ),
        _break(3, f"{-2 * focal}", dy=-2 * focal, tz=-90.0),
        _plane(4, "0"),
    )
    with warnings.catch_warnings():
        # The image frame is at gimbal lock, which the reader reports.
        warnings.simplefilter("ignore", UserWarning)
        optic = load_zemax_file(path)

    slopes = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [-0.12, -0.08]])
    direction = np.column_stack([slopes, np.ones(len(slopes))])
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    count = len(direction)
    rays = RealRays(
        *(be.zeros(count) for _ in range(3)),
        *(be.array(column) for column in direction.T),
        be.ones(count),
        be.full((count,), 0.55),
    )
    optic.surfaces.trace(rays)
    image = optic.surfaces[-1]
    outgoing = np.column_stack([be.to_numpy(v) for v in (image.L, image.M, image.N)])

    assert_allclose(outgoing, np.tile([1.0, 0.0, 0.0], (count, 1)), atol=1e-6)


def _tilted_optic(rx: float, ry: float, rz: float) -> Optic:
    """A tilted and decentred plane with no thickness, then the image."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(index=1, thickness=5.0, is_stop=True)
    optic.surfaces.add(index=2, thickness=0.0, dx=1.0, dy=2.0, rx=rx, ry=ry, rz=rz)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 2.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


@pytest.mark.parametrize("angles", [(0.3, 0.4, 0.2), (0.3, 0.0, 0.0)])
def test_writer_gives_the_tilts_in_zemax_order(set_test_backend, angles):
    model = OpticToZemaxConverter(_tilted_optic(*angles)).convert()
    before, after = (
        surface for surface in model.surfaces.values() if surface["TYPE"] == "COORDBRK"
    )
    tilts = [before[f"PARM_{n}"] for n in (3, 4, 5)]

    # Order 0 is about X, the new Y and the new Z; Optiland's angles are about
    # the fixed axes.
    assert before["PARM_6"] == 0
    assert_allclose(
        Rotation.from_euler("XYZ", tilts, degrees=True).as_matrix(),
        Rotation.from_euler("xyz", angles).as_matrix(),
        atol=1e-12,
    )
    assert after["PARM_6"] == 1
    assert_allclose([after[f"PARM_{n}"] for n in (3, 4, 5)], [-t for t in tilts])


def test_tilted_surface_survives_a_save_and_load(tmp_path, set_test_backend):
    optic = _tilted_optic(0.3, 0.4, 0.2)
    path = str(tmp_path / "tilted.zmx")
    save_zemax_file(optic, path)
    loaded = load_zemax_file(path)

    # The tilted surface, and the one after it, back on the first axis.
    for index in (2, 3):
        assert_allclose(_frame(loaded, index)[1], _frame(optic, index)[1], atol=1e-9)
        assert_allclose(
            _frame(loaded, index)[0][:2], _frame(optic, index)[0][:2], atol=1e-9
        )


def _tilted_singlet(**front) -> Optic:
    """A singlet whose front surface is tilted or decentered, and has a thickness."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=be.inf)
    optic.surfaces.add(
        index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True, **front
    )
    optic.surfaces.add(index=2, radius=-50.0, thickness=45.0)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=5.0)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


@pytest.mark.parametrize(
    "front",
    [
        {"rx": 0.05},
        {"dx": 1.0, "dy": -2.0},
        {"dx": 1.0, "dy": -2.0, "rx": 0.3, "ry": -0.4, "rz": 0.2},
    ],
)
def test_surfaces_after_a_tilted_one_keep_their_place(
    tmp_path, set_test_backend, front
):
    optic = _tilted_singlet(**front)
    path = str(tmp_path / "singlet.zmx")
    save_zemax_file(optic, path)
    loaded = load_zemax_file(path)

    for index in (1, 2, 3):
        _assert_same_frame(_frame(loaded, index), _frame(optic, index))
    ray, loaded_ray = (
        lens.trace_generic(0.0, 1.0, 0.3, 0.6, 0.55) for lens in (optic, loaded)
    )
    for name in ("x", "y", "z", "L", "M", "N", "opd"):
        assert_allclose(getattr(loaded_ray, name), getattr(ray, name), atol=1e-9)


def test_thickness_is_written_after_the_tilt_is_undone(set_test_backend):
    model = OpticToZemaxConverter(_tilted_singlet(rx=0.05)).convert()

    # Object, break, front surface, break back, back surface, image.
    kinds = [surface["TYPE"] for surface in model.surfaces.values()]
    assert kinds == [
        "STANDARD",
        "COORDBRK",
        "STANDARD",
        "COORDBRK",
        "STANDARD",
        "STANDARD",
    ]
    thicknesses = [surface["DISZ"] for surface in model.surfaces.values()]
    assert thicknesses == ["INFINITY", 0.0, 0.0, 5.0, 45.0, 0.0]


def test_infinite_thickness_stays_on_a_tilted_surface(set_test_backend):
    optic = _tilted_singlet()
    optic.surfaces[0].geometry.cs.rx = be.array(0.1)
    surfaces = list(OpticToZemaxConverter(optic).convert().surfaces.values())

    plane = next(surface for surface in surfaces if surface["TYPE"] == "STANDARD")
    breaks = [surface for surface in surfaces if surface["TYPE"] == "COORDBRK"]
    assert plane["DISZ"] == "INFINITY"
    assert breaks and all(surface["DISZ"] == 0.0 for surface in breaks)
