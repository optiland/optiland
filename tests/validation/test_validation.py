"""Runs the validation cases, and checks that the validation itself is sound."""

from __future__ import annotations

import ast
import json
import math
from dataclasses import replace
from decimal import Decimal

import numpy as np
import pytest

import optiland.backend as be
from optiland.samples.objectives import CookeTriplet

from . import cases_diffraction, cases_published, cases_rays, references, report
from .case import CASES, Case

FNO = cases_diffraction.FNO
LAMBDA = cases_diffraction.LAMBDA


@pytest.mark.parametrize("item", CASES, ids=lambda c: c.name)
def test_case(set_test_backend, item: Case):
    if be.get_backend() not in item.backends:
        pytest.skip(f"applies to {item.backends}")
    error = item.error()
    # Written so that a NaN fails.
    assert error <= item.tolerance, f"{error:.3e} {item.unit}: {item.quantity}"


def test_references_do_not_use_optiland():
    """A reference that shares code with Optiland would prove nothing."""
    with open(references.__file__, encoding="utf-8") as file:
        tree = ast.parse(file.read())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in references.py"
            imported.add(node.module.split(".")[0])
    standard = {"__future__", "collections", "dataclasses", "decimal", "math", "typing"}
    allowed = standard | {"numpy", "scipy"}
    assert imported <= allowed


def test_documentation_tables_are_current():
    """The published tables list exactly these cases, sources and tolerances."""
    results = json.loads(report.RESULTS.read_text(encoding="utf-8"))
    assert set(results["errors"]) == {item.name for item in CASES}
    for item in CASES:
        assert results["errors"][item.name] <= item.tolerance, item.name
    hint = "run: python -m tests.validation.report"
    assert report.TABLES.read_text(encoding="utf-8") == report.render(results), hint


def test_newton_reference_agrees_with_the_quadratic():
    """The two intersection methods of the reference tracer check each other."""
    direction = (0.05, -0.1, 1.0)
    conic = references.Conic(1.0, 1 / Decimal(40), -0.7, 1.6)
    sphere = references.Conic(1.0, 1 / Decimal(40), 0.0, 1.6)
    pairs = [
        (conic, references.asphere(40.0, -0.7, {})),
        (sphere, references.toroid(40.0, 40.0, 0.0, {})),
    ]
    for exact, sag in pairs:
        for start in cases_rays.LENS_STARTS:
            newton = references.Sag(1.0, sag, 1.6)
            expected = references.trace_ray(start, direction, [exact])
            assert references.trace_ray(start, direction, [newton]) == expected


@pytest.mark.parametrize(
    "lens",
    [
        cases_rays.even_asphere_rays,
        cases_rays.odd_asphere_rays,
        cases_rays.toroid_rays,
        cases_rays.biconic_rays,
        cases_rays.xy_polynomial_rays,
        cases_rays.tilted_asphere_rays,
        cases_rays.tilted_biconic_rays,
    ],
)
def test_default_surface_tolerance(set_test_backend, monkeypatch, lens):
    """Without ``tol``, a surface is as accurate as its default of 1e-10 mm.

    The solver stops when the sag residual is below ``tol``. For these lenses,
    the error in position, direction and optical path is also below ``tol``.
    """
    monkeypatch.setattr(cases_rays, "SOLVER", {})
    actual, expected = lens()
    assert np.abs(np.subtract(actual, expected)).max() < 1e-10


def test_nan_fails_a_case():
    broken = replace(CASES[0], evaluate=lambda: ([math.nan, 0.0], [0.0, 0.0]))
    assert not broken.error() <= broken.tolerance


def _cooke_with_radius_error():
    optic = CookeTriplet()
    optic.updater.set_radius(22.01359 * (1 + 1e-7), 1)
    return optic


def test_ray_cases_detect_a_tiny_error(set_test_backend, monkeypatch):
    """One radius wrong by 0.1 parts per million must fail both ray checks."""
    monkeypatch.setattr(cases_rays, "CookeTriplet", _cooke_with_radius_error)
    actual, expected = cases_rays.cooke_skew_rays()
    assert np.abs(actual - expected).max() > 1e-8

    actual, expected = cases_published._commercial_rays(
        _cooke_with_radius_error, cases_published.COOKE_RAYS
    )
    assert np.abs(np.subtract(actual, expected)).max() > 1e-8


def test_diffraction_error_falls_with_sampling(set_test_backend):
    """The residual against the Airy pattern is sampling error, not a bias."""
    errors = []
    for num_rays in (32, 64, 128):
        radius, profile = cases_diffraction.fft_profile(num_rays)
        airy = references.airy(radius, LAMBDA, FNO)
        errors.append(np.abs(profile - airy).max())
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < errors[0] / 3
