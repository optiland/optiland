"""Every geometry in optiland must survive to_dict and from_dict."""

from __future__ import annotations

import inspect
import json

import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.fileio.optiland_handler import OptilandEncoder
from optiland.geometries import (
    BiconicGeometry,
    BSplineSagGeometry,
    ChebyshevPolynomialGeometry,
    EvenAsphere,
    ForbesQ2dGeometry,
    ForbesQbfsGeometry,
    ForbesQNormalSlopeGeometry,
    GridSagGeometry,
    NurbsGeometry,
    OddAsphere,
    Plane,
    PlaneGrating,
    PolynomialGeometry,
    SagErrorGeometry,
    StandardGeometry,
    StandardGratingGeometry,
    ToroidalGeometry,
    ZernikePolynomialGeometry,
)
from optiland.geometries.base import BaseGeometry
from optiland.geometries.forbes.geometry import (
    ForbesSolverConfig,
    ForbesSurfaceConfig,
)

from .utils import assert_allclose


def _cs():
    return CoordinateSystem(x=0.1, y=-0.2, z=3.0, rx=0.01)


def _forbes(cls, terms):
    return cls(
        _cs(),
        ForbesSurfaceConfig(radius=50.0, conic=-0.5, terms=terms, norm_radius=12.0),
        ForbesSolverConfig(tol=1e-9, max_iter=50),
    )


# Non-default parameters, so that a value lost on the way shows
BUILDERS = {
    "Plane": lambda: Plane(_cs()),
    "StandardGeometry": lambda: StandardGeometry(_cs(), 50.0, -0.5),
    "EvenAsphere": lambda: EvenAsphere(
        _cs(), 50.0, -0.5, 1e-9, 50, coefficients=[1e-4, 1e-6]
    ),
    "OddAsphere": lambda: OddAsphere(
        _cs(), 50.0, -0.5, 1e-9, 50, coefficients=[1e-4, 1e-5]
    ),
    "PolynomialGeometry": lambda: PolynomialGeometry(
        _cs(), 50.0, -0.5, 1e-9, 50, coefficients=[[0.0, 1e-3], [1e-4, 0.0]]
    ),
    "ChebyshevPolynomialGeometry": lambda: ChebyshevPolynomialGeometry(
        _cs(),
        50.0,
        -0.5,
        1e-9,
        50,
        coefficients=[[0.0, 1e-3], [1e-4, 0.0]],
        norm_x=12.0,
        norm_y=14.0,
    ),
    "ZernikePolynomialGeometry": lambda: ZernikePolynomialGeometry(
        _cs(),
        50.0,
        -0.5,
        1e-9,
        50,
        coefficients=[0.0, 1e-3, 2e-3, 1e-4],
        zernike_type="noll",
        norm_radius=12.0,
    ),
    "BiconicGeometry": lambda: BiconicGeometry(_cs(), 50.0, 60.0, -0.5, -0.2, 1e-9, 50),
    "ToroidalGeometry": lambda: ToroidalGeometry(
        _cs(), 50.0, 60.0, -0.5, [1e-4, 1e-6], 1e-9, 50
    ),
    "BSplineSagGeometry": lambda: BSplineSagGeometry(
        _cs(),
        50.0,
        (-12.0, 12.0, -12.0, 12.0),
        [[1e-3 * (i + j) for j in range(5)] for i in range(5)],
        conic=-0.5,
        tol=1e-9,
        max_iter=50,
        aperture_radius=11.0,
    ),
    "GridSagGeometry": lambda: GridSagGeometry(
        _cs(),
        [-10.0, 0.0, 10.0],
        [-10.0, 0.0, 10.0],
        [[0.3, 0.1, 0.3], [0.1, 0.0, 0.1], [0.3, 0.1, 0.3]],
        tol=1e-5,
        max_iter=50,
    ),
    "SagErrorGeometry": lambda: SagErrorGeometry(
        StandardGeometry(_cs(), 50.0, -0.5),
        [0.0, 1e-4, 2e-4, 1e-4],
        12.0,
        tol=1e-9,
        max_iter=50,
    ),
    "PlaneGrating": lambda: PlaneGrating(_cs(), 2, 3.0, 0.3),
    "StandardGratingGeometry": lambda: StandardGratingGeometry(
        _cs(), 50.0, 2, 3.0, 0.3, conic=-0.5
    ),
    "ForbesQNormalSlopeGeometry": lambda: _forbes(
        ForbesQNormalSlopeGeometry, {0: 1e-3, 1: 1e-4}
    ),
    "ForbesQbfsGeometry": lambda: _forbes(ForbesQbfsGeometry, {0: 1e-3, 1: 1e-4}),
    "ForbesQ2dGeometry": lambda: _forbes(
        ForbesQ2dGeometry, {("a", 0, 1): 1e-3, ("a", 1, 1): 1e-4}
    ),
    "NurbsGeometry": lambda: NurbsGeometry(
        _cs(), 50.0, -0.5, 12.0, 14.0, 0.5, -0.5, n_points_u=6, n_points_v=5
    ),
}


# The deprecated alias loads as the class that replaced it, on purpose
LOADS_AS = {"ForbesQbfsGeometry": "ForbesQNormalSlopeGeometry"}


def _saved(geometry):
    """What a file holds: some geometries keep arrays in their dictionary."""
    return json.dumps(geometry.to_dict(), cls=OptilandEncoder)


def _geometry_names():
    """Concrete geometries of the package; test and plugin classes are left out."""
    return sorted(
        name
        for name, cls in BaseGeometry._registry.items()
        if cls.__module__.startswith("optiland.")
        and not name.startswith("_")
        and not inspect.isabstract(cls)
    )


@pytest.mark.parametrize("name", _geometry_names())
def test_geometry_round_trip(set_test_backend, name):
    assert name in BUILDERS, f"Add a builder for {name} to BUILDERS in this file."
    geometry = BUILDERS[name]()
    if isinstance(geometry, NurbsGeometry):
        geometry.fit_surface()
    saved = _saved(geometry)

    loaded = BaseGeometry.from_dict(json.loads(saved))

    loaded_name = LOADS_AS.get(name, name)
    assert type(loaded).__name__ == loaded_name
    assert json.loads(_saved(loaded)) == json.loads(saved) | {"type": loaded_name}
    x = be.asarray([0.0, 1.5, -4.0])
    y = be.asarray([0.0, -2.0, 3.0])
    assert_allclose(loaded.sag(x, y), geometry.sag(x, y))


def test_class_without_from_dict_is_named(set_test_backend):
    class _NoFromDict(BaseGeometry):
        sag = distance = scale = surface_normal = flip = None

    try:
        data = _NoFromDict(CoordinateSystem()).to_dict()
        with pytest.raises(NotImplementedError, match="_NoFromDict.*own from_dict"):
            BaseGeometry.from_dict(data)
    finally:
        del BaseGeometry._registry["_NoFromDict"]
