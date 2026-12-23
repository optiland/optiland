"""Tests for the NSQ backend registry, IR versioning and ``backend="auto"``.

Kramer Harrison, 2026
"""

from __future__ import annotations

import sys
from dataclasses import replace

import pytest

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    CollimatedSourceConfig,
    IrradianceDetectorConfig,
    NSQScene,
    Spectrum,
)
from optiland.nonsequential.backends import (
    NumpyBackend,
    TracerBackend,
    Unsupported,
    UnsupportedSceneError,
    available_backends,
    get_backend,
    registry,
)
from optiland.nonsequential.ir import (
    IR_SCHEMA_VERSION,
    SceneIR,
    lower,
    scene_ir_from_dict,
    scene_ir_to_dict,
)


def _scene() -> NSQScene:
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(),
        CollimatedSourceConfig(
            spectrum=Spectrum.monochromatic(0.55), total_flux=1.0, aperture_radius=1.0
        ),
    )
    scene.add_detector(
        "D",
        CoordinateSystem(z=10),
        IrradianceDetectorConfig(width=10, height=10, num_pixels_x=8, num_pixels_y=8),
    )
    return scene


class _Plugin(NumpyBackend):
    """Fake plugin that records whether it traced."""

    priority = 10
    refuse: list[Unsupported] = []  # noqa: RUF012
    traced = False

    def unsupported(self, ir, *, requires_grad):
        return list(type(self).refuse)

    def trace(self, *args, **kwargs):
        type(self).traced = True
        return super().trace(*args, **kwargs)


@pytest.fixture
def plugin(monkeypatch):
    _Plugin.refuse, _Plugin.traced = [], False
    monkeypatch.setattr(registry, "_plugin_classes", {"fake": _Plugin})
    return _Plugin


def test_schema_version_defaults_and_round_trips():
    ir = lower(_scene())
    assert ir.schema_version == IR_SCHEMA_VERSION == 6
    assert scene_ir_from_dict(scene_ir_to_dict(ir)).schema_version == 6
    assert replace(ir, schema_version=7).schema_version == 7
    assert isinstance(ir, SceneIR)


def test_builtin_backends_listed_and_created():
    assert {"numpy", "torch"} <= set(available_backends())
    assert isinstance(get_backend("numpy", seed=1), NumpyBackend)


def test_unknown_backend_lists_names_and_install_hint():
    with pytest.raises(ValueError, match=r"numpy.*pip install optiland-drjit"):
        get_backend("drjit")
    with pytest.raises(ValueError, match="Unknown NSQ backend 'nope'"):
        _scene().trace(num_rays=10, backend="nope")


def test_default_subclass_contract():
    class Minimal(TracerBackend):
        def trace(self, *a, **k):  # pragma: no cover
            raise NotImplementedError

    b = Minimal()
    assert b.supported_ir_versions == (IR_SCHEMA_VERSION, IR_SCHEMA_VERSION)
    assert b.unsupported(lower(_scene()), requires_grad=False) == []


def test_string_backend_traces_and_reports_engine(set_test_backend):
    name = be.get_backend()
    result = _scene().trace(num_rays=200, seed=0, backend=name)
    assert result.num_rays_total == 200
    assert f"engine: {name} (requested)" in result.report()


def test_entry_point_loading_skips_broken_plugin_with_one_warning(monkeypatch):
    class BrokenEP:
        name = "broken"

        def load(self):
            raise ImportError("boom")

    monkeypatch.setattr(registry, "_plugin_classes", None)
    monkeypatch.setattr(registry, "_plugin_errors", {})
    monkeypatch.setattr(registry, "entry_points", lambda group: [BrokenEP()])
    with pytest.warns(UserWarning, match="broken.*skipped"):
        names = available_backends()
    assert "broken" not in names
    # Loaded once: no second warning.
    available_backends()
    with pytest.raises(ValueError, match="failed to load"):
        get_backend("broken")


def test_named_plugin_runs_when_supported(plugin):
    result = _scene().trace(num_rays=100, seed=0, backend="fake")
    assert plugin.traced
    assert "fake (requested)" in result.report()


def test_strict_mode_lists_every_unsupported_node(plugin):
    plugin.refuse = [Unsupported("primitives[0]", "a"), Unsupported("emitters[1]", "b")]
    with pytest.raises(UnsupportedSceneError) as err:
        _scene().trace(num_rays=100, backend="fake")
    assert not plugin.traced
    assert [u.node_path for u in err.value.unsupported] == [
        "primitives[0]",
        "emitters[1]",
    ]
    assert "primitives[0]: a" in str(err.value) and "emitters[1]: b" in str(err.value)


def test_ir_version_outside_range_is_refused(plugin, monkeypatch):
    monkeypatch.setattr(_Plugin, "supported_ir_versions", (99, 99))
    with pytest.raises(UnsupportedSceneError, match="schema_version"):
        _scene().trace(num_rays=100, backend="fake")


def test_auto_prefers_supporting_plugin(plugin):
    result = _scene().trace(num_rays=100, seed=0, backend="auto")
    assert plugin.traced
    assert "fake (auto)" in result.report()


def test_auto_falls_back_to_reference_and_says_why(plugin):
    plugin.refuse = [Unsupported("primitives[0]", "no freeform")]
    result = _scene().trace(num_rays=100, seed=0, backend="auto")
    assert not plugin.traced
    report = result.report()
    assert "skipped" in report and "fake: primitives[0]: no freeform" in report


def test_auto_without_plugins_uses_reference(monkeypatch, set_test_backend):
    monkeypatch.setattr(registry, "_plugin_classes", {})
    result = _scene().trace(num_rays=100, seed=0, backend="auto")
    assert "no plugin backends" in result.report()


def test_instance_backend_unchanged_and_no_engine_line():
    result = _scene().trace(num_rays=100, seed=0, backend=NumpyBackend(seed=0))
    assert "engine:" not in result.report()


@pytest.fixture
def lowered(monkeypatch):
    """The IRs that ``lower()`` returns to the registry, in call order."""
    from optiland.nonsequential.ir import lower as lower_module

    calls = []

    def counting(*args, **kwargs):
        calls.append(lower(*args, **kwargs))
        return calls[-1]

    monkeypatch.setattr(sys.modules[lower_module.__module__], "lower", counting)
    return calls


class _IRPlugin(_Plugin):
    """Fake plugin that opts in to the IR of the support check."""

    accepts_ir = True
    received: list = []  # noqa: RUF012

    def trace(self, *args, ir=None, **kwargs):
        type(self).received.append(ir)
        return super().trace(*args, **kwargs)


@pytest.fixture
def ir_plugin(monkeypatch):
    _IRPlugin.refuse, _IRPlugin.received = [], []
    monkeypatch.setattr(registry, "_plugin_classes", {"fake": _IRPlugin})
    return _IRPlugin


@pytest.mark.parametrize("request_as", ["name", "auto", "instance"])
def test_opted_in_backend_receives_the_checked_ir(ir_plugin, lowered, request_as):
    backend = {"name": "fake", "auto": "auto", "instance": ir_plugin()}[request_as]
    _scene().trace(num_rays=10, seed=0, backend=backend)
    assert len(lowered) == 1
    assert ir_plugin.received == [lowered[0]]


def test_ir_is_not_reused_after_the_scene_changes(ir_plugin):
    scene = _scene()
    scene.trace(num_rays=10, seed=0, backend="fake")
    scene.detectors[0].cs.z = 20.0
    scene.trace(num_rays=10, seed=0, backend="fake")
    assert [ir.sensors[0].to_world[2, 3] for ir in ir_plugin.received] == [10.0, 20.0]


def test_backend_without_the_flag_is_not_given_an_ir(plugin, monkeypatch):
    seen = {}

    def trace(self, *args, **kwargs):
        seen.update(kwargs)
        return NumpyBackend.trace(self, *args, **kwargs)

    monkeypatch.setattr(plugin, "trace", trace)
    _scene().trace(num_rays=10, seed=0, backend="fake")
    assert seen and "ir" not in seen
