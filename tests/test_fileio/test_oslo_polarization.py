"""OSLO local Cartesian Jones elements, with independent complex-field checks."""

from __future__ import annotations

import json

import numpy as np
import pytest

import optiland.backend as be
from optiland.fileio import (
    load_optiland_file,
    load_oslo_file,
    save_optiland_file,
    save_oslo_file,
)
from optiland.optic import Optic
from optiland.rays import PolarizationState, PolarizedRays, create_polarization
from tests.utils import assert_allclose


def polar_lens(tmp_path, commands, tilt=""):
    path = tmp_path / "polar.len"
    path.write_text(
        'LEN NEW "polarization" 1 2; EBR 1; TH 10; NXT; TH 3; '
        + commands
        + "; "
        + tilt
        + "; NXT; END 2"
    )
    return path


def axial_bundle():
    return PolarizedRays(*[be.array([v]) for v in (0, 0, -1, 0, 0, 1, 1, 0.55)])


def test_jones_reflection_uses_local_cartesian_matrix(tmp_path, set_test_backend):
    optic = load_oslo_file(polar_lens(tmp_path, "RFL; JAA .5; JAD .5"), strict=True)
    rays = axial_bundle()
    optic.surfaces[1].trace(rays)
    rays.update_intensity(PolarizationState())
    assert_allclose(rays.N, [-1])
    assert_allclose(rays.i, [0.25])


def test_jones_object_surface_is_rejected(lens_file):
    with pytest.raises(ValueError, match="on the object"):
        load_oslo_file(lens_file(system="JAA .5"), strict=True)


def test_jones_amplitude_phase_and_native_serialization(tmp_path, set_test_backend):
    path = polar_lens(
        tmp_path, "JAA .6; JPA 90; JAB .2; JPB -90; JAC .3; JPC 180; JAD .4; JPD 0"
    )
    optic = load_oslo_file(path, strict=True)
    restored = Optic.from_dict(json.loads(json.dumps(optic.to_dict())))
    expected = np.array([[0.6j, -0.2j, 0], [-0.3, 0.4, 0], [0, 0, 1]])
    for candidate in (optic, restored):
        rays = axial_bundle()
        candidate.surfaces[1].trace(rays)
        assert_allclose(rays.p[0], expected)
        rays.update_intensity(
            PolarizationState(is_polarized=True, Ex=1, Ey=0, phase_x=0, phase_y=0)
        )
        assert rays.i.item() == pytest.approx(0.6**2 + 0.3**2)
    output = tmp_path / "protected.len"
    output.write_text("keep")
    with pytest.raises(NotImplementedError, match="coating"):
        save_oslo_file(optic, output)
    assert output.read_text() == "keep"


@pytest.mark.parametrize(("roll", "expected_power"), [(0, 0.5**2), (90, 0.2**2)])
def test_jones_trace_preserves_source_and_roll_on_reload(
    tmp_path, set_test_backend, roll, expected_power
):
    path = polar_lens(tmp_path, "AST; JAA .5; JAD .2", f"TLC {roll}")
    optic = load_oslo_file(path, strict=True)
    optic.updater.set_polarization(create_polarization("H"))
    native = tmp_path / "polarized.json"
    save_optiland_file(optic, native)

    # Global H selects local X at zero roll and local Y after a quarter turn.
    for candidate in (optic, load_optiland_file(native)):
        rays = candidate.trace_generic(
            Hx=0, Hy=0, Px=be.array([0.0]), Py=be.array([0.0]), wavelength=0.55
        )
        rays.update_intensity(candidate.polarization_state)
        assert_allclose(rays.i, [expected_power])


def test_jones_identity_defaults_and_surface_axes(tmp_path, set_test_backend):
    optic = load_oslo_file(polar_lens(tmp_path, "JPA 90", "TLC 90"), strict=True)
    rays = axial_bundle()
    optic.surfaces[1].trace(rays)
    # The local X retarder acts on global Y after a 90-degree surface roll.
    assert_allclose(rays.p[0], np.diag([1, 1j, 1]))


@pytest.mark.parametrize("command", ["JAA", "JPA 0 1", "JAB -1", "JPC nan"])
def test_invalid_jones_commands_fail(tmp_path, command):
    with pytest.raises(ValueError, match="J[AP][ABCD]"):
        load_oslo_file(polar_lens(tmp_path, command), strict=True)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("replacement", ["", "JPA 90"])
def test_jones_delete_clears_all_coefficients_and_restores_defaults(
    tmp_path, strict, replacement, set_test_backend
):
    commands = (
        "JAA .2; JPA 30; JAB .3; JPB 40; JAC .4; JPC 50; JAD .5; JPD 60; "
        "JSD; JSD; " + replacement
    )
    optic = load_oslo_file(polar_lens(tmp_path, commands), strict=strict)
    rays = axial_bundle()
    optic.surfaces[1].trace(rays)
    expected = np.diag([1j if replacement else 1, 1, 1])
    assert_allclose(rays.p[0], expected, atol=1e-14)
    assert_allclose(optic.surfaces.get_thickness(1), 3)


def test_jones_delete_rejects_arguments(tmp_path):
    with pytest.raises(ValueError, match="JSD"):
        load_oslo_file(polar_lens(tmp_path, "JSD 1"), strict=True)
