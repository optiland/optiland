"""Tests for the Incident Angle vs. Height Plot Analysis module."""

from __future__ import annotations

from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import optiland.backend as be
from optiland.analysis.angle_vs_height import (
    BaseAngleVsHeightAnalysis,
    FieldIncidentAngleVsHeight,
    PupilIncidentAngleVsHeight,
)
from optiland.materials import GradientMaterial
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet

from .utils import assert_allclose

# Use a non-interactive backend for testing to prevent plots from being displayed.
matplotlib.use("Agg")


@pytest.fixture
def cooke_triplet():
    """Provides a CookeTriplet instance for testing."""
    return CookeTriplet()


class TestPupilIncidentAngleVsHeight:
    """Tests for the PupilIncidentAngleVsHeight analysis class."""

    def test_initialization(self, set_test_backend, cooke_triplet):
        """Verify that the class is initialized with the correct attributes."""
        analysis = PupilIncidentAngleVsHeight(
            optic=cooke_triplet,
            surface_idx=-2,
            axis=0,
            wavelength=0.55,
            field=(0.1, 0.2),
            num_points=64,
        )
        assert analysis.optic is cooke_triplet
        assert analysis.surface_idx == -2
        assert analysis.axis == 0
        assert [wp.value for wp in analysis.wavelengths] == [0.55]
        assert analysis.field == (0.1, 0.2)
        assert analysis.num_points == 64

    def test_get_trace_coordinates_axis_y(self, set_test_backend, cooke_triplet):
        """
        Verify the generated trace coordinates when scanning the pupil in the
        Y direction.
        """
        analysis = PupilIncidentAngleVsHeight(
            optic=cooke_triplet, axis=1, field=(0.5, 0.5), num_points=10
        )
        scan_range = be.linspace(-1, 1, 10)
        Hx, Hy, Px, Py, coord_label = analysis._get_trace_coordinates(scan_range)

        assert coord_label == "Field"
        assert_allclose(Hx, be.full_like(scan_range, 0.5))
        assert_allclose(Hy, be.full_like(scan_range, 0.5))
        assert_allclose(Px, be.zeros_like(scan_range))
        assert_allclose(Py, scan_range)

    def test_get_trace_coordinates_axis_x(self, set_test_backend, cooke_triplet):
        """
        Verify the generated trace coordinates when scanning the pupil in the
        X direction.
        """
        analysis = PupilIncidentAngleVsHeight(
            optic=cooke_triplet, axis=0, field=(0.3, 0.6), num_points=10
        )
        scan_range = be.linspace(-1, 1, 10)
        Hx, Hy, Px, Py, coord_label = analysis._get_trace_coordinates(scan_range)

        assert coord_label == "Field"
        assert_allclose(Hx, be.full_like(scan_range, 0.3))
        assert_allclose(Hy, be.full_like(scan_range, 0.6))
        assert_allclose(Px, scan_range)
        assert_allclose(Py, be.zeros_like(scan_range))

    def test_generate_data(self, set_test_backend, cooke_triplet):
        """Test the data generation process and the structure of the output."""
        analysis = PupilIncidentAngleVsHeight(
            optic=cooke_triplet,
            field=(0.0, 0.7),
            wavelength="primary",
            num_points=16,
        )
        # Data dictionary keys are (Hx, Hy, wavelength)
        data_key = (0.0, 0.7, cooke_triplet.primary_wavelength)
        assert data_key in analysis.data

        result = analysis.data[data_key]
        assert result["fixed_coordinates"] == "Field"
        assert "height" in result
        assert "angle" in result
        assert "scan_range" in result
        assert len(result["height"]) == 16
        assert len(result["angle"]) == 16
        assert len(result["scan_range"]) == 16

        # Check some values
        assert_allclose(result["height"][0], 12.3949823, atol=1e-5)
        assert_allclose(np.rad2deg(result["angle"][0]), 18.96203899, atol=1e-5)
        assert_allclose(result["height"][-1], 12.46054762, atol=1e-5)
        assert_allclose(np.rad2deg(result["angle"][-1]), 8.20666509, atol=1e-5)

    def test_view(self, set_test_backend, cooke_triplet):
        """Test that the view method executes and calls plt.show()."""
        analysis = PupilIncidentAngleVsHeight(cooke_triplet)
        fig, ax = analysis.view()
        assert fig is not None
        assert ax is not None
        assert isinstance(fig, matplotlib.figure.Figure)
        assert isinstance(ax, matplotlib.axes.Axes)
        plt.close(fig)


class TestFieldIncidentAngleVsHeight:
    """Tests for the FieldIncidentAngleVsHeight analysis class."""

    def test_initialization(self, set_test_backend, cooke_triplet):
        """Verify that the class is initialized with the correct attributes."""
        analysis = FieldIncidentAngleVsHeight(
            optic=cooke_triplet,
            surface_idx=-1,
            axis=1,
            wavelength="primary",
            pupil=(0.0, 0.0),
            num_points=128,
        )
        assert analysis.optic is cooke_triplet
        assert analysis.surface_idx == -1
        assert analysis.axis == 1
        assert [wp.value for wp in analysis.wavelengths] == [
            cooke_triplet.primary_wavelength
        ]
        assert analysis.pupil == (0.0, 0.0)
        assert analysis.num_points == 128

    def test_get_trace_coordinates_axis_y(self, set_test_backend, cooke_triplet):
        """
        Verify the generated trace coordinates when scanning the field in the
        Y direction.
        """
        analysis = FieldIncidentAngleVsHeight(
            optic=cooke_triplet, axis=1, pupil=(0.1, 0.8), num_points=10
        )
        scan_range = be.linspace(-1, 1, 10)
        Hx, Hy, Px, Py, coord_label = analysis._get_trace_coordinates(scan_range)

        assert coord_label == "Pupil"
        assert_allclose(Hx, be.zeros_like(scan_range))
        assert_allclose(Hy, scan_range)
        assert_allclose(Px, be.full_like(scan_range, 0.1))
        assert_allclose(Py, be.full_like(scan_range, 0.8))

    def test_get_trace_coordinates_axis_x(self, set_test_backend, cooke_triplet):
        """
        Verify the generated trace coordinates when scanning the field in the
        X direction.
        """
        analysis = FieldIncidentAngleVsHeight(
            optic=cooke_triplet, axis=0, pupil=(0.4, 0.2), num_points=10
        )
        scan_range = be.linspace(-1, 1, 10)
        Hx, Hy, Px, Py, coord_label = analysis._get_trace_coordinates(scan_range)

        assert coord_label == "Pupil"
        assert_allclose(Hx, scan_range)
        assert_allclose(Hy, be.zeros_like(scan_range))
        assert_allclose(Px, be.full_like(scan_range, 0.4))
        assert_allclose(Py, be.full_like(scan_range, 0.2))

    def test_generate_data(self, set_test_backend, cooke_triplet):
        """Test the data generation process and the structure of the output."""
        analysis = FieldIncidentAngleVsHeight(
            optic=cooke_triplet,
            pupil=(0.0, 0.0),
            wavelength="primary",
            num_points=16,
        )
        # Data dictionary keys are (Px, Py, wavelength)
        data_key = (0.0, 0.0, cooke_triplet.primary_wavelength)
        assert data_key in analysis.data

        result = analysis.data[data_key]
        assert result["fixed_coordinates"] == "Pupil"
        assert "height" in result
        assert "angle" in result
        assert "scan_range" in result
        assert len(result["height"]) == 16
        assert len(result["angle"]) == 16
        assert len(result["scan_range"]) == 16

        # Check some values (on-axis chief ray)
        assert_allclose(result["height"][8], 1.15905111, atol=1e-5)
        assert_allclose(np.rad2deg(result["angle"][8]), 1.3027495, atol=1e-5)
        assert_allclose(result["height"][-1], 18.13602593, atol=1e-5)
        assert_allclose(np.rad2deg(result["angle"][-1]), 18.98548523, atol=1e-5)

    def test_view(self, set_test_backend, cooke_triplet):
        """Test that the view method executes and calls plt.show()."""
        analysis = FieldIncidentAngleVsHeight(cooke_triplet)
        fig, ax = analysis.view()
        assert fig is not None
        assert ax is not None
        assert isinstance(fig, Figure)
        assert isinstance(ax, Axes)
        plt.close(fig)


def _singlet(fold: str | None = None, image_tilt: float = 0.0) -> Optic:
    """One lens and an image plane, 53 mm behind the lens.

    Args:
        fold: The axis along which a 45 degree mirror deflects the light, "x"
            or "y", or None for a straight system.
        image_tilt: The rotation of the image plane about x, in radians.
            Only used in the straight system.
    """
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(index=1, z=0, radius=60, material="N-BK7", is_stop=True)
    optic.surfaces.add(index=2, z=5, radius=-60)
    if fold == "x":
        optic.surfaces.add(index=3, z=30, ry=np.pi / 4, material="mirror")
        optic.surfaces.add(index=4, z=30, x=-28, ry=-np.pi / 2)
    elif fold == "y":
        optic.surfaces.add(index=3, z=30, rx=np.pi / 4, material="mirror")
        optic.surfaces.add(index=4, z=30, y=28, rx=-np.pi / 2)
    else:
        optic.surfaces.add(index=3, z=58, rx=image_tilt)
    optic.set_aperture("EPD", 10)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(y=3)
    optic.wavelengths.add(0.55, is_primary=True)
    return optic


class TestAngleVsHeightInTheFrameOfTheSurface:
    @pytest.mark.parametrize(
        "analysis_type", [PupilIncidentAngleVsHeight, FieldIncidentAngleVsHeight]
    )
    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("fold", ["x", "y"])
    def test_a_fold_mirror_only_reverses_the_axis_in_the_plane_of_the_fold(
        self, set_test_backend, analysis_type, axis, fold
    ):
        (plain,) = analysis_type(_singlet(), axis=axis, num_points=5).data.values()
        (folded,) = analysis_type(
            _singlet(fold=fold), axis=axis, num_points=5
        ).data.values()

        sign = -1 if "xy"[axis] == fold else 1
        for name in ("height", "angle"):
            assert_allclose(folded[name], sign * plain[name], atol=1e-9)

    def test_a_tilted_image_plane_changes_the_incident_angle_by_the_tilt(
        self, set_test_backend
    ):
        tilt = 0.1
        for lens, expected in ((_singlet(), 0.0), (_singlet(image_tilt=tilt), tilt)):
            (result,) = PupilIncidentAngleVsHeight(lens, num_points=3).data.values()
            # The middle ray runs along the optical axis.
            assert_allclose(np.abs(result["angle"][1]), expected, atol=1e-9)
            assert_allclose(result["height"][1], 0.0, atol=1e-9)

    def test_heights_are_measured_from_the_vertex_of_a_decentered_surface(
        self, set_test_backend
    ):
        lens = _singlet()
        (centered,) = PupilIncidentAngleVsHeight(lens, num_points=5).data.values()
        lens.image_surface.geometry.cs.y = be.array(1.5)
        (shifted,) = PupilIncidentAngleVsHeight(lens, num_points=5).data.values()
        assert_allclose(shifted["height"], centered["height"] - 1.5, atol=1e-9)
        assert_allclose(shifted["angle"], centered["angle"], atol=1e-9)


def _plate(material, thickness: float) -> Optic:
    """A plate with plane faces, the stop on its front face."""
    optic = Optic()
    optic.surfaces.add(index=0, thickness=np.inf)
    optic.surfaces.add(index=1, thickness=thickness, material=material, is_stop=True)
    optic.surfaces.add(index=2, thickness=20)
    optic.surfaces.add(index=3)
    optic.set_aperture("EPD", 5)
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.fields.add(x=20, y=20)
    optic.wavelengths.add(0.5876, is_primary=True)
    return optic


class TestAngleBeforeRefraction:
    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("surface_idx", [1, 2, 3, -3, -2, -1])
    def test_the_angle_at_each_face_of_a_plate_follows_from_snells_law(
        self, set_test_backend, surface_idx, axis
    ):
        optic = _plate("N-BK7", thickness=5)
        (result,) = FieldIncidentAngleVsHeight(
            optic, surface_idx=surface_idx, axis=axis, num_points=3
        ).data.values()

        # The light meets the back face inside the glass. The scan runs over one
        # field coordinate, so the other direction cosine is zero.
        inside = surface_idx in (2, -2)
        index = optic.surfaces[1].material_post.n(0.5876).item() if inside else 1.0
        optic.trace_generic(*((1, 0) if axis == 0 else (0, 1)), 0, 0, 0.5876)
        launch = optic.surfaces.L if axis == 0 else optic.surfaces.M
        expected = np.arcsin(be.to_numpy(launch)[0, 0] / index)
        assert_allclose(result["angle"], [-expected, 0.0, expected], atol=1e-9)

    def test_the_angle_behind_a_gradient_index_medium_is_that_at_its_end(
        self, set_test_backend
    ):
        n0, nr2 = 1.6, -0.01
        optic = _plate(GradientMaterial(n0=n0, nr2=nr2), thickness=4)
        (result,) = PupilIncidentAngleVsHeight(
            optic, surface_idx=2, axis=1, num_points=5
        ).data.values()

        # n cos(angle) is constant along a ray if the index depends on the radius
        # only, and all rays start parallel to the axis.
        start = np.linspace(-2.5, 2.5, 5)
        height = result["height"]
        cosine = (n0 + nr2 * start**2) / (n0 + nr2 * height**2)
        assert_allclose(result["angle"], -np.sign(start) * np.arccos(cosine), atol=1e-6)
        assert np.abs(result["angle"][0]) > 0.05

    def test_the_object_surface_reports_the_launched_rays(self, set_test_backend):
        optic = _plate("N-BK7", thickness=5)
        first, launched = (
            FieldIncidentAngleVsHeight(optic, surface_idx=k, num_points=3).data
            for k in (1, 0)
        )
        for a, b in zip(first.values(), launched.values(), strict=True):
            assert_allclose(a["angle"], b["angle"], atol=1e-12)


class TestAngleVsHeightErrors:
    """Tests for error handling in the angle vs. height analysis module."""

    def test_invalid_coord_label_raises_error(self, set_test_backend, cooke_triplet):
        """
        Verify that an invalid coordinate label from _get_trace_coordinates
        raises a ValueError during data generation.
        """

        # Create a dummy class that returns a bad coordinate label
        class BadAnalysis(BaseAngleVsHeightAnalysis):
            def _get_trace_coordinates(self, scan_range):
                return (
                    be.array([0]),
                    be.array([0]),
                    be.array([0]),
                    be.array([0]),
                    "InvalidLabel",
                )

        with pytest.raises(ValueError) as excinfo:
            BadAnalysis(cooke_triplet)
        assert "Coord. label must be 'Pupil' or 'Field'." in str(excinfo.value)

    @patch("matplotlib.pyplot.show")
    def test_view_with_different_color_labels(
        self, mock_show, set_test_backend, cooke_triplet
    ):
        """
        Ensure the colorbar label changes correctly based on whether the
        pupil or field is being scanned.
        """
        # Mock the helper plot function to inspect its arguments
        with patch(
            "optiland.analysis.angle_vs_height._plot_angle_vs_height"
        ) as mock_plot:
            # Case 1: Field is scanned (PupilIncidentAngleVsHeight)
            pupil_scan_analysis = PupilIncidentAngleVsHeight(cooke_triplet, axis=0)
            pupil_scan_analysis.view()
            # Get the plot spec passed to the last call to the mock
            plot_spec = mock_plot.call_args.args[0]
            assert "Normalized Pupil Coordinate (Px)" in plot_spec.color_label

            mock_plot.reset_mock()

            # Case 2: Pupil is scanned (FieldIncidentAngleVsHeight)
            field_scan_analysis = FieldIncidentAngleVsHeight(cooke_triplet, axis=1)
            field_scan_analysis.view()
            plot_spec = mock_plot.call_args.args[0]
            assert "Normalized Field Coordinate (Hy)" in plot_spec.color_label

        plt.close("all")
