"""IES LM-63 files: reading, the IES source, and far-field export."""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import integrate, stats

import optiland.backend as be
from optiland.coordinate_system import CoordinateSystem
from optiland.nonsequential import (
    FarFieldDetectorConfig,
    FarFieldPattern,
    IESSourceConfig,
    IrradianceDetectorConfig,
    NSQScene,
    Spectrum,
)
from optiland.nonsequential.ies_format import read_ies
from optiland.nonsequential.ir import lower, scene_ir_from_dict, scene_ir_to_dict
from optiland.nonsequential.rng import NSQRng
from optiland.nonsequential.serialization import scene_from_dict, scene_to_dict
from optiland.nonsequential.sources.ies import IntensityTable
from optiland.nonsequential.units import KM_PHOTOPIC, lumens_to_watts, v_lambda
from tests.utils import assert_allclose

WHITE = Spectrum(np.array([0.45, 0.55, 0.62]), np.array([1.0, 2.0, 1.5]))
V_ANGLES = [0.0, 10.0, 25.0, 45.0, 70.0, 90.0]
H_ANGLES = [0.0, 45.0, 90.0, 150.0, 210.0, 300.0, 360.0]


def _symmetric(vertical):
    return 1000.0 * np.cos(np.radians(vertical))[:, None] ** 2 + 20.0


def _asymmetric(vertical, horizontal):
    """No mirror symmetry in azimuth, one value on the axis."""
    v, h = np.meshgrid(np.radians(vertical), np.radians(horizontal), indexing="ij")
    return 500.0 * (1.0 + np.sin(v) * (0.6 * np.sin(h) + 0.3 * np.sin(2.0 * h + 0.4)))


def _write(
    path,
    vertical,
    horizontal,
    candela,
    *,
    version="IESNA:LM-63-2002",
    header=("[TEST] synthetic",),
    tilt="TILT=NONE",
    lamps="1 -1",
    multiplier="1",
    photometric="1",
    units="2",
    opening="0 0 0",
    ballast="1 1 0",
    tail=(),
):
    """Minimal LM-63 writer, independent of the one in the package."""
    lines = [version] if version else []
    lines += [*header, tilt]
    lines.append(
        f"{lamps} {multiplier} {len(vertical)} {len(horizontal)} "
        f"{photometric} {units} {opening}"
    )
    lines.append(ballast)
    lines.append(" ".join(map(str, vertical)))
    lines.append(" ".join(map(str, horizontal)))
    lines += [" ".join(repr(float(x)) for x in col) for col in np.asarray(candela).T]
    path.write_text("\n".join([*lines, *tail]) + "\n")
    return path


@pytest.fixture
def symmetric_file(tmp_path):
    return _write(tmp_path / "sym.ies", V_ANGLES, [0.0], _symmetric(V_ANGLES))


@pytest.fixture
def asymmetric_file(tmp_path):
    return _write(
        tmp_path / "asym.ies", V_ANGLES, H_ANGLES, _asymmetric(V_ANGLES, H_ANGLES)
    )


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("horizontal", "full"),
    [
        ([0.0], [0, 360]),
        ([0.0, 30.0, 90.0], [0, 30, 90, 150, 180, 210, 270, 330, 360]),
        ([0.0, 50.0, 180.0], [0, 50, 180, 310, 360]),
        ([0.0, 50.0, 200.0, 360.0], [0, 50, 200, 360]),
    ],
)
def test_horizontal_symmetry(tmp_path, horizontal, full):
    vertical = [0.0, 40.0, 90.0]
    candela = 1.0 + np.arange(3 * len(horizontal), dtype=float).reshape(3, -1)
    ies = read_ies(_write(tmp_path / "a.ies", vertical, horizontal, candela))
    assert_allclose(ies.candela, candela)
    angles, expanded = ies.expanded()
    assert_allclose(angles, full)
    end = horizontal[-1]
    for i, angle in enumerate(full):
        folded = {0.0: 0.0, 90.0: min(angle % 180, 180 - angle % 180)}.get(
            end, min(angle, 360 - angle) if end == 180.0 else angle
        )
        assert_allclose(expanded[:, i], candela[:, horizontal.index(folded)])


@pytest.mark.parametrize(
    ("version", "ballast", "factor"),
    [
        (None, "0.9 0.8 50", 0.72),
        ("IESNA91", "0.9 0.8 50", 0.72),
        ("IESNA:LM-63-1995", "0.9 1 50", 0.9),
        ("IESNA:LM-63-2002", "0.9 1 50", 0.9),
        # The 2019 value says how the file was made; it must not scale anything.
        ("IES:LM-63-2019", "0.9 1.11 50", 0.9),
    ],
)
def test_factors_by_version(tmp_path, version, ballast, factor):
    path = _write(
        tmp_path / "a.ies",
        V_ANGLES,
        [0.0],
        _symmetric(V_ANGLES),
        version=version,
        multiplier="2.5",
        ballast=ballast,
        lamps="2 1200",
    )
    ies = read_ies(path)
    assert_allclose(ies.candela, 2.5 * factor * _symmetric(V_ANGLES))
    assert ies.version == int((version or "1986")[-4:].replace("NA91", "1991"))
    assert ies.input_watts == 50.0


@pytest.mark.parametrize(("units", "mm"), [("1", 304.8), ("2", 1000.0)])
def test_units(tmp_path, units, mm):
    path = _write(
        tmp_path / "a.ies",
        [0, 90],
        [0],
        [[1], [1]],
        units=units,
        opening="-0.5 -0.5 0.1",
    )
    assert_allclose(read_ies(path).opening_mm, [-0.5 * mm, -0.5 * mm, 0.1 * mm])


def test_keywords_and_free_line_breaks(tmp_path):
    path = _write(
        tmp_path / "a.ies",
        [0, 45, 90],
        [0],
        [[3], [2], [1]],
        header=("[TEST] one", "[MORE] two", "[LAMP] LED"),
    )
    text = path.read_text()
    head, data = text.split("TILT=NONE\n")
    path.write_text(head + "TILT=NONE\n" + "\n".join(data.replace(" ", ",").split(",")))
    ies = read_ies(path)
    assert ies.keywords == {"TEST": "one\ntwo", "LAMP": "LED"}
    assert_allclose(ies.candela[:, 0], [3, 2, 1])


GOOD = {"vertical": [0, 45, 90], "horizontal": [0], "candela": [[3], [2], [1]]}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"tilt": "TILT=INCLUDE"}, "line 3: 'TILT=INCLUDE' is not supported"),
        ({"tilt": "TILT=lamp.tlt"}, "not supported"),
        ({"tilt": "nothing"}, "no 'TILT=' line"),
        ({"version": "IES:LM-63-2031"}, "unknown LM-63 version"),
        ({"photometric": "2"}, r"Type B\) is not supported"),
        ({"photometric": "3"}, r"Type A\) is not supported"),
        ({"units": "3"}, "line 4: the units type"),
        ({"multiplier": "abc"}, "line 4: candela multiplier must be a number"),
        ({"multiplier": "nan"}, "candela multiplier must be a number"),
        ({"multiplier": "0"}, "multiplier must be positive"),
        ({"lamps": "0 -1"}, "number of lamps"),
        ({"ballast": "0 1 0"}, "line 5: the ballast factor"),
        ({"ballast": "1 0.9 0"}, "must be 1 in LM-63-2002"),
        ({"vertical": [0, 90, 45]}, "vertical angles must increase"),
        ({"vertical": [0, 45, 85]}, "must span 0 to 90"),
        ({"vertical": [-90, 0, 90]}, "must span 0 to 90"),
        ({"horizontal": [90]}, "horizontal angles must be a single 0"),
        (
            {"horizontal": [90, 180, 270], "candela": np.ones((3, 3))},
            "horizontal angles must be a single 0",
        ),
        ({"candela": [[3], [-2], [1]]}, "must not be negative"),
        ({"candela": [[3], [2]]}, "ends before candela value 3 of 3"),
        ({"tail": ("7",)}, "unexpected '7' after the last"),
    ],
)
def test_rejected_files(tmp_path, change, message):
    path = _write(tmp_path / "bad.ies", **{**GOOD, **change})
    with pytest.raises(ValueError, match=message):
        read_ies(path)


def test_bad_lamp_factor_and_count(tmp_path):
    path = _write(tmp_path / "a.ies", **GOOD, version="IESNA91", ballast="1 0 0")
    with pytest.raises(ValueError, match="ballast-lamp photometric factor"):
        read_ies(path)
    path.write_text(path.read_text().replace("1 -1 1 3 1", "1 -1 1 3.5 1"))
    with pytest.raises(ValueError, match="number of vertical angles must be a whole"):
        read_ies(path)


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def _bilinear(ies, theta, phi_file):
    """Interpolate the file by hand, at angles in degrees."""
    angles, candela = ies.expanded()
    rows = np.array([np.interp(phi_file, angles, row) for row in candela])
    return np.array(
        [np.interp(t, ies.vertical_deg, rows[:, i]) for i, t in enumerate(theta)]
    )


@pytest.mark.parametrize("name", ["symmetric_file", "asymmetric_file"])
def test_flux_is_the_integral_of_the_bilinear_table(request, name):
    path = request.getfixturevalue(name)
    ies = read_ies(path)
    angles, _ = ies.expanded()

    def integrand(phi, theta):
        value = _bilinear(ies, [theta], np.array([phi]))[0]
        return value * np.sin(np.radians(theta))

    lumens = (
        sum(
            integrate.dblquad(integrand, t0, t1, p0, p1, epsabs=1e-3)[0]
            for t0, t1 in zip(V_ANGLES[:-1], V_ANGLES[1:], strict=True)
            for p0, p1 in zip(angles[:-1], angles[1:], strict=True)
        )
        * np.radians(1.0) ** 2
    )
    scene = NSQScene()
    scene.add_source("S", CoordinateSystem(), IESSourceConfig(path, spectrum=WHITE))
    weights = WHITE.weights / WHITE.weights.sum()
    efficacy = KM_PHOTOPIC * np.sum(weights * v_lambda(WHITE.wavelengths))
    assert_allclose(scene.sources[0].total_flux, lumens / efficacy, rtol=1e-6)


@pytest.mark.parametrize("name", ["symmetric_file", "asymmetric_file"])
def test_directions_follow_the_bilinear_table(set_test_backend, request, name):
    """Chi-square on bins finer than the grid cells, and a KS test in theta."""
    path = request.getfixturevalue(name)
    ies = read_ies(path)
    scene = NSQScene()
    scene.add_source("S", CoordinateSystem(), IESSourceConfig(path, spectrum=WHITE))
    source = scene.sources[0]
    num = 400_000
    rays = source.generate(np.arange(num), NSQRng(3))
    d = np.stack([be.to_numpy(getattr(rays, c)) for c in "LMN"], axis=1)
    assert_allclose(np.linalg.norm(d, axis=1), np.ones(num))
    assert_allclose(be.to_numpy(rays.flux).sum(), source.total_flux)
    theta = np.degrees(np.arccos(d[:, 2]))
    phi_file = np.degrees(np.arctan2(-d[:, 1], d[:, 0])) % 360.0

    fine = 8  # midpoint rule per bin
    t_edges, p_edges = np.linspace(0, 90, 46), np.linspace(0, 360, 25)
    t = (np.arange(45 * fine) + 0.5) * 2.0 / fine
    p = (np.arange(24 * fine) + 0.5) * 15.0 / fine
    grid = np.array([_bilinear(ies, np.full(p.size, x), p) for x in t])
    grid *= np.sin(np.radians(t))[:, None]
    expected = grid.reshape(45, fine, 24, fine).sum(axis=(1, 3))
    expected *= num / expected.sum()
    counts, _, _ = np.histogram2d(theta, phi_file, bins=(t_edges, p_edges))
    chi2 = np.sum((counts - expected) ** 2 / expected)
    assert 1e-4 < stats.chi2.sf(chi2, counts.size - 1) < 1 - 1e-4

    ring = grid.sum(axis=1)
    cdf = np.concatenate([[0.0], np.cumsum(ring) / ring.sum()])
    at = np.linspace(0.0, 90.0, t.size + 1)
    assert stats.kstest(theta, lambda x: np.interp(x, at, cdf)).pvalue > 1e-4


def test_inversion_is_exact_and_skips_dark_cells():
    """The cumulative distribution at each sample gives back the uniform."""
    theta = np.radians([0.0, 1.0, 40.0, 90.0, 135.0, 180.0])
    phi = np.radians([0.0, 20.0, 200.0, 360.0])
    value = np.array(
        [[0, 0, 0, 0], [0, 0, 0, 0], [0, 5, 0, 0], [0, 1, 9, 0], [0] * 4, [0] * 4],
        dtype=float,
    )
    table, _ = IntensityTable.build(theta, phi, value)
    u = np.concatenate([[0.0, 2.0**-32, 1.0 - 2.0**-32], np.linspace(1e-6, 0.999, 500)])
    t, p = table.sample(u, u[::-1])
    assert np.all((t >= theta[1]) & (t <= theta[4]))
    fine = np.linspace(theta[1], theta[4], 200_001)
    density = np.interp(fine, theta, table.phi_integral[:, -1]) * np.sin(fine)
    cdf = integrate.cumulative_trapezoid(density, fine, initial=0.0)
    assert_allclose(np.interp(t, fine, cdf), u, atol=1e-7)
    for x, y, target in zip(t[::50], p[::50], u[::-1][::50], strict=True):
        row = np.array([np.interp(x, theta, table.intensity[:, j]) for j in range(4)])
        knots = np.unique(np.concatenate([phi, [y]]))
        steps = integrate.cumulative_trapezoid(
            np.interp(knots, phi, row), knots, initial=0.0
        )
        got = steps[np.searchsorted(knots, y)] / steps[-1]
        assert_allclose(got, target, atol=1e-10)


@pytest.mark.parametrize(
    ("emitter", "size", "std"),
    [("point", None, (0, 0)), ("disk", 4.0, (1, 1)), ("rect", (6.0, 3.0), None)],
)
def test_emitting_area(symmetric_file, emitter, size, std):
    scene = NSQScene()
    config = IESSourceConfig(symmetric_file, emitter, size, WHITE)
    scene.add_source("S", CoordinateSystem(z=2.0), config)
    rays = scene.sources[0].generate(np.arange(200_000), NSQRng(1))
    std = (6 / np.sqrt(12), 3 / np.sqrt(12)) if std is None else std
    assert_allclose([rays.x.std(), rays.y.std()], std, rtol=1e-2)
    assert_allclose(rays.z, np.full(200_000, 2.0))


@pytest.mark.parametrize(
    ("emitter", "size"),
    [
        ("point", 1.0),
        ("disk", None),
        ("disk", (1.0, 2.0)),
        ("disk", -1.0),
        ("rect", 1.0),
        ("rect", None),
        ("sphere", 1.0),
    ],
)
def test_bad_size(symmetric_file, emitter, size):
    with pytest.raises(ValueError, match="emitter"):
        NSQScene().add_source(
            "S",
            CoordinateSystem(),
            IESSourceConfig(symmetric_file, emitter, size, WHITE),
        )


@pytest.mark.parametrize(
    ("spectrum", "message"),
    [(None, "needs a spectrum"), (Spectrum.monochromatic(1.5), "negligible overlap")],
)
def test_spectrum_is_required_and_visible(symmetric_file, spectrum, message):
    with pytest.raises(ValueError, match=message):
        NSQScene().add_source(
            "S", CoordinateSystem(), IESSourceConfig(symmetric_file, spectrum=spectrum)
        )


def test_dark_file_raises(tmp_path):
    path = _write(tmp_path / "a.ies", [0, 90], [0], [[0], [0]])
    with pytest.raises(ValueError, match="zero everywhere"):
        NSQScene().add_source(
            "S", CoordinateSystem(), IESSourceConfig(path, spectrum=WHITE)
        )


# ---------------------------------------------------------------------------
# Scene IR and serialization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("emitter", "size", "extents"),
    [
        ("point", None, (None, None, None)),
        ("disk", 4.0, (2.0, None, None)),
        ("rect", (6.0, 3.0), (None, 6.0, 3.0)),
    ],
)
def test_lowering_and_serialization(asymmetric_file, emitter, size, extents):
    scene = NSQScene()
    config = IESSourceConfig(asymmetric_file, emitter, size, WHITE)
    scene.add_source("S", CoordinateSystem(x=1.0, rx=0.2), config)
    data = json.loads(json.dumps(scene_to_dict(scene)))
    asymmetric_file.unlink()  # neither form may need the file

    (node,) = lower(scene).emitters
    assert node.kind == "ies"
    assert extents == tuple(
        node.params[k] for k in ("aperture_radius", "width", "height")
    )
    assert all(
        isinstance(node.params[k], np.ndarray)
        for k in ("theta", "phi", "intensity", "theta_cdf", "phi_integral")
    )
    back = scene_ir_from_dict(json.loads(json.dumps(scene_ir_to_dict(lower(scene)))))
    assert_allclose(
        np.asarray(back.emitters[0].params["intensity"]), node.params["intensity"]
    )

    loaded = scene_from_dict(data).sources[0]
    ids = np.arange(500)
    before = scene.sources[0].generate(ids, NSQRng(0))
    after = loaded.generate(ids, NSQRng(0))
    for name in ("x", "y", "z", "L", "M", "N", "flux", "wavelength"):
        assert_allclose(getattr(after, name), getattr(before, name))
    assert loaded.photometry.keywords == scene.sources[0].photometry.keywords


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _far_field(path, *, num_rays=1_000_000, bins=(90, 72), tilt=0.0, **config):
    """Trace an IES source onto a far-field detector with the same rotation."""
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(x=3.0, rx=tilt, ry=0.5 * tilt),
        IESSourceConfig(path, spectrum=WHITE, **config),
    )
    cs = CoordinateSystem(rx=tilt, ry=0.5 * tilt)
    axis = be.to_numpy(cs.get_rotation_matrix())[:, 2]
    x, y, z = np.array([3.0, 0.0, 0.0]) + 5.0 * axis
    scene.add_detector(
        "D",
        CoordinateSystem(x=x, y=y, z=z, rx=tilt, ry=0.5 * tilt),
        FarFieldDetectorConfig(num_theta=bins[0], num_phi=bins[1]),
    )
    result = scene.trace(num_rays=num_rays, seed=5, max_depth=2)
    return scene, result.detectors["D"]


@pytest.mark.parametrize("tilt", [0.0, 0.7])
@pytest.mark.parametrize("name", ["symmetric_file", "asymmetric_file"])
def test_round_trip(set_test_backend, request, tmp_path, name, tilt):
    path = request.getfixturevalue(name)
    num_rays = 1_000_000 if be.get_backend() == "numpy" else 300_000
    scene, pattern = _far_field(path, num_rays=num_rays, tilt=tilt)
    assert_allclose(pattern.total_flux, scene.sources[0].total_flux, rtol=1e-4)
    out = tmp_path / "out.ies"
    pattern.to_ies(out, spectrum_for_photometry=WHITE)
    original, back = read_ies(path), read_ies(out)
    assert back.version == 2019
    assert back.horizontal_deg.size == 73

    # Each candela value rests on at least the rays of about one bin.
    t, h = np.meshgrid(back.vertical_deg, back.horizontal_deg, indexing="ij")
    expected = _bilinear(original, t.ravel(), h.ravel()).reshape(t.shape)
    per_ray = lumens_of(scene) / num_rays
    solid = np.sin(np.radians(t)) * np.radians(1.0) * np.radians(5.0)
    solid[0] = solid[1]
    sigma = np.sqrt(np.maximum(expected, 1.0) * per_ray / solid)
    z = (back.candela - expected) / sigma
    # Averaging 4 bins lowers the noise; the two end rows are extrapolated.
    assert np.abs(z[1:-1]).max() < 5.0
    assert np.abs(np.mean(z[1:-1])) < 0.05
    assert np.sqrt(np.mean(z[1:-1] ** 2)) == pytest.approx(0.5, abs=0.1)
    assert np.abs(z[-1]).max() < 6.0
    assert np.ptp(back.candela[0]) == 0.0
    assert np.abs(z[0]).max() < 3.0


def lumens_of(scene):
    source = scene.sources[0]
    return source.total_flux / lumens_to_watts(1.0, source.spectrum)


def _pattern(bins=(90, 72), backward=0.0, theta_max=90.0):
    theta = (np.arange(bins[0]) + 0.5) * theta_max / bins[0]
    phi = (np.arange(bins[1]) + 0.5) * 360.0 / bins[1] - 180.0
    return FarFieldPattern(np.ones(bins), theta, phi, 1.0, 1, backward_flux=backward)


def test_export_of_a_known_pattern(tmp_path):
    """Light towards local -y is at horizontal angle 90; steps are honoured."""
    pattern = _pattern()
    pattern.intensity = np.broadcast_to(
        2.0 - np.sin(np.radians(pattern.phi)), (90, 72)
    ).copy()
    out = tmp_path / "a.ies"
    green = Spectrum.monochromatic(0.55)
    pattern.to_ies(out, spectrum_for_photometry=green, theta_step=10, phi_step=90)
    ies = read_ies(out)
    assert_allclose(ies.vertical_deg, np.arange(0, 91, 10))
    assert_allclose(ies.horizontal_deg, [0, 90, 180, 270, 360])
    lm_per_w = 1.0 / lumens_to_watts(1.0, green)
    assert_allclose(ies.candela[3], np.array([2, 3, 2, 1, 2]) * lm_per_w, rtol=2e-3)
    assert_allclose(ies.candela[0], np.full(5, 2 * lm_per_w), rtol=1e-4)
    assert max(map(len, out.read_text().splitlines())) <= 132

    single = _pattern(bins=(90, 1))
    single.to_ies(out, spectrum_for_photometry=green)
    assert_allclose(read_ies(out).horizontal_deg, [0.0])


@pytest.mark.parametrize(
    ("pattern", "options", "message"),
    [
        (_pattern(backward=0.1), {}, "against its local"),
        (_pattern(backward=None), {}, "cannot tell from which side"),
        (_pattern(theta_max=60.0), {}, "end at 90 deg"),
        (_pattern(), {"theta_step": 7.0}, "theta_step must divide 90"),
        (_pattern(), {"theta_step": -1.0}, "theta_step must divide 90"),
        (_pattern(), {"theta_step": 0.5}, "finer than the detector bins"),
        (_pattern(), {"phi_step": 7.0}, "phi_step must divide 360"),
        (_pattern(bins=(90, 1)), {"phi_step": 90.0}, "more than 1 azimuth bin"),
        (_pattern(), {"spectrum_for_photometry": None}, "needs the spectrum"),
        (
            _pattern(),
            {"spectrum_for_photometry": Spectrum.monochromatic(1.0)},
            "negligible overlap",
        ),
    ],
)
def test_export_refuses(tmp_path, pattern, options, message):
    out = tmp_path / "a.ies"
    with pytest.raises(ValueError, match=message):
        pattern.to_ies(out, **{"spectrum_for_photometry": WHITE, **options})
    assert not out.exists()


def test_detector_reports_light_from_behind(symmetric_file, tmp_path):
    scene = NSQScene()
    scene.add_source(
        "S", CoordinateSystem(rx=np.pi), IESSourceConfig(symmetric_file, spectrum=WHITE)
    )
    scene.add_detector("D", CoordinateSystem(z=-5.0), FarFieldDetectorConfig())
    pattern = scene.trace(num_rays=2_000, seed=0, max_depth=2).detectors["D"]
    assert pattern.backward_flux == pytest.approx(pattern.total_flux)
    with pytest.raises(ValueError, match="against its local"):
        pattern.to_ies(tmp_path / "a.ies", spectrum_for_photometry=WHITE)


def test_flux_gradient(set_test_backend, symmetric_file):
    if be.get_backend() != "torch":
        pytest.skip("gradients need Torch")
    import torch

    flux = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    scene = NSQScene()
    scene.add_source(
        "S",
        CoordinateSystem(),
        IESSourceConfig(symmetric_file, spectrum=WHITE, total_flux=flux),
    )
    scene.add_detector(
        "D", CoordinateSystem(z=5.0), IrradianceDetectorConfig(width=10.0, height=10.0)
    )
    total = scene.trace(num_rays=2_000, seed=0, max_depth=2).detectors["D"].total_flux
    total.backward()
    assert 0.0 < float(total) < 2.0
    assert float(flux.grad) == pytest.approx(float(total) / 2.0)
