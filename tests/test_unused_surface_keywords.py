"""Tests for the warning about keywords of `surfaces.add` that have no effect."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, fields
from pathlib import Path

import pytest

import optiland.backend as be
from optiland.coatings import FresnelCoating, SimpleCoating
from optiland.fileio import load_codev_file, load_oslo_file, load_zemax_file
from optiland.geometries import StandardGeometry
from optiland.interactions.thin_lens_interaction_model import ThinLensInteractionModel
from optiland.materials import IdealMaterial
from optiland.optic import Optic
from optiland.phase import LinearGratingPhaseProfile
from optiland.physical_apertures import RadialAperture
from optiland.scatter import LambertianBSDF
from optiland.surfaces.factories import interaction_model_factory
from optiland.surfaces.factories.geometry_configs import config_registry
from optiland.surfaces.factories.geometry_factory import (
    GeometryFactory,
    geometry_mapper,
)
from optiland.surfaces.factories.interaction_model_factory import (
    InteractionModelFactory,
)

from .utils import assert_allclose

TESTS = Path(__file__).parent

_BASE = {"radius": 50.0, "conic": -0.5}
_SOLVER = {"tol": 1e-9, "max_iter": 50}
_GRID = [[0.0, 0.0, 0.0], [0.0, 1e-4, 0.0], [0.0, 0.0, 0.0]]
# Every keyword of the shape of each surface type, with a valid value.
SHAPES = {
    "standard": _BASE,
    "plane": {},
    "paraxial": {},
    "abbe_lens": {},
    "even_asphere": {**_BASE, **_SOLVER, "coefficients": [1e-5]},
    "odd_asphere": {**_BASE, **_SOLVER, "coefficients": [1e-5]},
    "polynomial": {**_BASE, **_SOLVER, "coefficients": _GRID},
    "chebyshev": {
        **_BASE,
        **_SOLVER,
        "coefficients": _GRID,
        "norm_x": 10.0,
        "norm_y": 10.0,
    },
    "zernike": {
        **_BASE,
        **_SOLVER,
        "coefficients": [0.0, 1e-4],
        "norm_radius": 10.0,
        "zernike_type": "fringe",
    },
    "grating": {
        **_BASE,
        "grating_order": 1,
        "grating_period": 5.0,
        "groove_orientation_angle": 0.1,
    },
    "biconic": {
        **_SOLVER,
        "radius_x": 50.0,
        "radius_y": 60.0,
        "conic_x": 0.1,
        "conic_y": 0.2,
    },
    "toroidal": {
        **_SOLVER,
        "radius_x": 50.0,
        "radius_y": 60.0,
        "conic": 0.1,
        "toroidal_coeffs_poly_y": [1e-5],
    },
    "forbes_qbfs": {
        **_BASE,
        **_SOLVER,
        "radial_terms": {0: 1e-4},
        "norm_radius": 10.0,
    },
    "forbes_q2d": {
        **_BASE,
        **_SOLVER,
        "freeform_coeffs": {("a", 0, 0): 1e-4},
        "norm_radius": 10.0,
    },
    "nurbs": {
        **_BASE,
        **_SOLVER,
        "control_points": [
            [[x, x, x] for x in (-5.0, 0.0, 5.0)],
            [[-5.0, 0.0, 5.0]] * 3,
            [[0.0, 0.0, 0.0]] * 3,
        ],
        "weights": [[1.0, 1.0, 1.0]] * 3,
        "u_knots": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        "v_knots": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        "nurbs_norm_x": 5.0,
        "nurbs_norm_y": 5.0,
        "nurbs_x_center": 0.0,
        "nurbs_y_center": 0.0,
        "u_degree": 2,
        "v_degree": 2,
        "n_points_u": 3,
        "n_points_v": 3,
        "max_stall": 5,
    },
    "grid_sag": {
        **_SOLVER,
        "x_coordinates": [-5.0, 0.0, 5.0],
        "y_coordinates": [-5.0, 0.0, 5.0],
        "sag_values": _GRID,
    },
}
POSITIONS = {
    "relative": {
        "thickness": 5.0,
        "dx": 0.1,
        "dy": 0.1,
        "rx": 0.1,
        "ry": 0.1,
        "rz": 0.1,
    },
    "absolute": {"x": 0.1, "y": 0.1, "z": 0.0, "rx": 0.1, "ry": 0.1, "rz": 0.1},
}


def _optic() -> Optic:
    optic = Optic()
    optic.surfaces.add(index=0, thickness=10.0)
    return optic


def _add(optic=None, index=1, **kwargs):
    """Add a surface and return it with the messages about unused keywords."""
    optic = optic or _optic()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        optic.surfaces.add(index=index, **kwargs)
    caught = [w for w in caught if "Keyword arguments ignored" in str(w.message)]
    for warning in caught:
        assert warning.category is UserWarning
        # The warning points at the line of the caller, not into the package.
        assert warning.filename == __file__
    return optic.surfaces[index], [str(w.message) for w in caught]


def test_misspelled_keywords_give_one_warning_with_suggestions(set_test_backend):
    _, messages = _add(radus=50.0, thicknes=5.0)

    assert messages == [
        "Keyword arguments ignored by surface type 'standard': radus, thicknes. "
        "Did you mean: radius? Did you mean: thickness?"
    ]


@pytest.mark.parametrize(
    ("typo", "suggestion"),
    [
        ("is_stp", "is_stop"),
        ("materal", "material"),
        ("semi_aperture", "aperture"),
        ("phase_profil", "phase_profile"),
    ],
)
def test_suggestion_covers_every_argument_of_add(set_test_backend, typo, suggestion):
    _, messages = _add(radius=50.0, **{typo: 1})

    assert len(messages) == 1
    assert messages[0].endswith(f"{typo}. Did you mean: {suggestion}?")


def test_deprecated_add_surface_points_at_the_caller(set_test_backend):
    with pytest.warns(UserWarning, match="radus") as caught:
        _optic().add_surface(index=1, radus=50.0)

    assert [w.filename for w in caught if w.category is UserWarning] == [__file__]


def test_keyword_of_another_type_names_the_types_that_use_it(set_test_backend):
    surface, messages = _add(radius=50.0, coefficients=[1e-4])

    assert type(surface.geometry) is StandardGeometry
    assert messages == [
        "Keyword arguments ignored by surface type 'standard': coefficients. "
        "Surface types that use coefficients: chebyshev, even_asphere, odd_asphere, "
        "polynomial, zernike."
    ]


def test_suggestion_fits_the_chosen_surface_type(set_test_backend):
    # Many other surface types use max_iter, but nothing on a sphere is like it.
    _, messages = _add(radius=50.0, max_iter=5)

    assert messages == [
        "Keyword arguments ignored by surface type 'standard': max_iter."
    ]


def test_radius_of_a_toroid_is_reported(set_test_backend):
    _, messages = _add(surface_type="toroidal", radius=50.0)

    assert messages == [
        "Keyword arguments ignored by surface type 'toroidal': radius. "
        "Did you mean: radius_y?"
    ]


@pytest.mark.parametrize(
    ("kwargs", "unused"),
    [
        ({"f": 50.0}, "f"),
        ({"phase_profile": "grating", "f": 50.0}, "f"),
        (
            {"surface_type": "paraxial", "f": 50.0, "phase_profile": "grating"},
            "phase_profile",
        ),
    ],
)
def test_keyword_of_another_interaction_is_reported(set_test_backend, kwargs, unused):
    if "phase_profile" in kwargs:
        kwargs = {**kwargs, "phase_profile": LinearGratingPhaseProfile(10.0)}
    _, messages = _add(**kwargs)

    assert len(messages) == 1
    assert messages[0].endswith(f": {unused}.")


def test_x_and_y_need_z(set_test_backend):
    surface, messages = _add(thickness=5.0, x=1.0)

    assert_allclose(surface.geometry.cs.x, 0.0)
    assert messages == [
        "Keyword arguments ignored by surface type 'standard': x. "
        "Use dx instead of x, or give z as well."
    ]


def test_none_counts_as_not_given(set_test_backend):
    _, messages = _add(
        radius=50.0, coefficients=None, coating=None, f=None, radus=None, aperture=None
    )

    assert messages == []


def test_the_shape_table_lists_every_keyword():
    for surface_type, shape in SHAPES.items():
        names = {f.name for f in fields(config_registry[surface_type])}
        assert set(shape) == names, surface_type


@pytest.mark.parametrize("position", POSITIONS)
@pytest.mark.parametrize("surface_type", SHAPES)
def test_keywords_that_have_an_effect_do_not_warn(
    set_test_backend, surface_type, position
):
    kwargs = {
        **SHAPES[surface_type],
        **POSITIONS[position],
        "aperture": RadialAperture(5.0),
        "bsdf": LambertianBSDF(),
        "coating": SimpleCoating(0.5, 0.5),
    }
    if surface_type in ("paraxial", "abbe_lens"):
        kwargs["f"] = 50.0
    if surface_type == "nurbs":
        for name in ("control_points", "weights", "u_knots", "v_knots"):
            kwargs[name] = be.array(kwargs[name])

    _, messages = _add(surface_type=surface_type, **kwargs)

    assert messages == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"material": "mirror", "mirror_thickness": 2.0},
        {"interaction_type": "refractive_reflective"},
        {"interaction_type": "thin_lens", "f": 50.0},
        {"surface_type": "paraxial", "interaction_type": "thin_lens", "f": 50.0},
    ],
)
def test_interaction_keywords_do_not_warn(set_test_backend, kwargs):
    _, messages = _add(**kwargs)

    assert messages == []


def test_phase_profile_does_not_warn(set_test_backend):
    profile = LinearGratingPhaseProfile(10.0)

    assert _add(phase_profile=profile)[1] == []
    assert _add(phase_profile=profile, interaction_type="phase")[1] == []


def test_registered_shape_knows_its_own_keywords(set_test_backend, monkeypatch):
    @dataclass
    class RippleConfig:
        radius: float = float("inf")
        ripple_height: float = 0.0

    for registry in (geometry_mapper, config_registry):
        monkeypatch.setitem(registry, "ripple", None)
    GeometryFactory.register(
        "ripple",
        lambda cs, config: StandardGeometry(cs, config.radius),
        RippleConfig,
        overwrite=True,
    )

    _, messages = _add(surface_type="ripple", radius=50.0, ripple_height=1.0)
    assert messages == []

    _, messages = _add(surface_type="ripple", radius=50.0, ripple_heigt=1.0)
    assert "Did you mean: ripple_height?" in messages[0]


def test_registered_interaction_may_read_every_option(set_test_backend, monkeypatch):
    def build(parent_surface, is_reflective, coating, bsdf, **kwargs):
        return ThinLensInteractionModel(
            parent_surface, kwargs["focal_length"], is_reflective, coating, bsdf
        )

    monkeypatch.setitem(interaction_model_factory._INTERACTION_REGISTRY, "mine", None)
    InteractionModelFactory.register("mine", build, overwrite=True)

    assert _add(interaction_type="mine", f=50.0)[1] == []


def test_rejected_surface_is_not_added(set_test_backend):
    # A filter can turn the warning into an error.
    optic = _optic()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="radus"):
            optic.surfaces.add(index=1, radus=50.0)

    assert optic.surfaces.num_surfaces == 1


@pytest.mark.parametrize("name", ["fresnel", "Fresnel", "FRESNEL"])
def test_fresnel_coating_in_any_case(set_test_backend, name):
    surface, messages = _add(material=IdealMaterial(1.5), coating=name)

    assert isinstance(surface.interaction_model.coating, FresnelCoating)
    assert messages == []


@pytest.mark.parametrize("name", ["fresnell", "AR", ""])
def test_unknown_coating_name_raises(set_test_backend, name):
    optic = _optic()
    with pytest.raises(ValueError, match="Valid options are: fresnel") as error:
        optic.surfaces.add(index=1, coating=name)

    assert f"Unknown coating, got {name!r}." in str(error.value)
    assert ("Did you mean: fresnel?" in str(error.value)) == (name == "fresnell")
    assert optic.surfaces.num_surfaces == 1


_FILES = [
    *((load_zemax_file, path) for path in TESTS.glob("zemax_files/*.zmx")),
    *((load_codev_file, path) for path in TESTS.glob("test_fileio/codev_files/*.seq")),
    *((load_oslo_file, path) for path in TESTS.glob("test_fileio/oslo/*.len")),
]


@pytest.mark.parametrize(
    ("load", "path"),
    # Optiland does not read diffraction gratings from Zemax files.
    [pytest.param(*f, id=f[1].name) for f in _FILES if "grating" not in f[1].name],
)
def test_file_readers_pass_no_unused_keywords(set_test_backend, load, path):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Keyword arguments ignored")
        load(str(path))


# Small SYNTHETIC lens files, written for these tests.
_ZEMAX = """MODE SEQ
UNIT MM X W X CM MR CPMM
ENPD 5
WAVM 1 0.55 1
PWAV 1
FTYP 0 0 1 1 0 0 0
XFLN 0
YFLN 0
SURF 0
  TYPE STANDARD
  CURV 0.0
  DISZ 10
{0}"""
_ZEMAX_BREAK = """SURF 1
  TYPE COORDBRK
  PARM 1 0.5
  PARM 3 5
  DISZ 0
"""
_ZEMAX_PARAXIAL = """SURF {0}
  TYPE PARAXIAL
  CURV 0.05
  PARM 1 50
  DISZ 10
"""
_ZEMAX_TOROIDAL = """SURF 2
  TYPE TOROIDAL
  CURV 0.01
  PARM 1 70
  PARM 2 1e-5
  DISZ 10
"""
_OSLO = """LEN NEW "x" 50 2
EBR 5
ANG 1
UNI 1.0
AIR
TH 1e20
NXT
AIR
RD 50
{0}
TH 5
NXT
AIR
WV 0.55
WW 1
END 2
"""
_CODEV = """RDM Y
LEN
EPD 5
WL 550
YAN 0
SO 0 1e13
{0}S 20 5
{1}  STO
SI 0 0
{2}GO
"""


def _load_text(load, text, tmp_path):
    path = tmp_path / "lens.txt"
    path.write_text(text, encoding="utf-8")
    return load(str(path))


@pytest.mark.parametrize(
    ("load", "text", "surface_type"),
    [
        pytest.param(
            load_zemax_file,
            _ZEMAX.format(_ZEMAX_PARAXIAL.format(1)),
            "paraxial",
            id="zemax-paraxial",
        ),
        pytest.param(
            load_zemax_file,
            _ZEMAX.format(_ZEMAX_BREAK + _ZEMAX_PARAXIAL.format(2)),
            "paraxial",
            id="zemax-paraxial-after-break",
        ),
        pytest.param(
            load_zemax_file,
            _ZEMAX.format(_ZEMAX_BREAK + _ZEMAX_TOROIDAL),
            "toroidal",
            id="zemax-toroidal-after-break",
        ),
        pytest.param(load_oslo_file, _OSLO.format("PFL 50"), "paraxial", id="oslo-pfl"),
        pytest.param(
            load_oslo_file,
            _OSLO.format("CVX 0.03\nAD 1e-5"),
            "toroidal",
            id="oslo-cvx",
        ),
        pytest.param(
            load_oslo_file,
            _OSLO.format("CVX 0.03\nPFL 50"),
            "paraxial",
            id="oslo-cvx-pfl",
        ),
        pytest.param(
            load_codev_file,
            _CODEV.format("", "  MFL 50\n", ""),
            "paraxial",
            id="codev-mfl",
        ),
        pytest.param(
            load_codev_file,
            _CODEV.format("  CIR 5\n", "", ""),
            "standard",
            id="codev-object-aperture",
        ),
    ],
)
def test_file_features_pass_no_unused_keywords(
    set_test_backend, tmp_path, load, text, surface_type
):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Keyword arguments ignored")
        optic = _load_text(load, text, tmp_path)

    assert optic.surfaces[1].surface_type == surface_type


@pytest.mark.parametrize(
    ("load", "text", "message"),
    [
        pytest.param(
            load_oslo_file,
            _OSLO.format("PFL 50\nGSP 0.01\nGOR 1"),
            r"OSLO grating \(GSP, GOR\) at surface 1 is ignored",
            id="oslo-grating-on-pfl",
        ),
        pytest.param(
            load_codev_file,
            _CODEV.format("  ASP\n  A 1e-5\n", "", ""),
            "CODE V object surface: its aspheric terms are ignored; "
            "its shape is only the radius and conic constant.",
            id="codev-object-asphere",
        ),
        pytest.param(
            load_codev_file,
            _CODEV.format("", "", "  ASP\n  A 1e-5\n"),
            "CODE V image surface: its aspheric terms are ignored; "
            "its shape is only the radius and conic constant.",
            id="codev-image-asphere",
        ),
    ],
)
def test_lost_file_values_are_reported(set_test_backend, tmp_path, load, text, message):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="Keyword arguments ignored")
        with pytest.warns(UserWarning, match=message):
            _load_text(load, text, tmp_path)
