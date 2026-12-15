"""Image marker sizing survives detached 2D and 3D layout preparation."""

from __future__ import annotations

import threading

import numpy as np

import optiland.backend as be
from optiland.physical_apertures import RadialAperture
from optiland_gui.services.job_records import OpticSnapshot
from optiland_gui.services.layout_tasks import prepare_2d, prepare_3d


def test_prepared_image_marker_retains_extent_and_provenance(
    set_test_backend, minimal_optic
):
    minimal_optic.surfaces[2].aperture = RadialAperture(3)
    snapshot = OpticSnapshot.capture(minimal_optic)

    def progress(*args):
        pass

    # With 3 rays only the axial ray passes the stop, so no ray sizes the image.
    for count, source in ((3, "schematic"), (9, "ray_samples")):
        data = prepare_2d(
            snapshot,
            {"num_rays": count, "distribution": "line_y"},
            progress,
            threading.Event(),
        )
        image = next(
            primitive
            for primitive in data["primitives"]
            if primitive["role"] == "surface" and primitive["surfaces"] == (3,)
        )
        assert data["extent_sources"][3] == source
        assert ("schematic image plane" in image["label"]) == (source == "schematic")
        y = image["xy"][:, 1][[0, -1]]
        if source == "schematic":
            np.testing.assert_allclose(y, [-3, 3])
        else:
            assert 0 < y[1] < 3
            np.testing.assert_allclose(y, [-y[1], y[1]])
        np.testing.assert_allclose(data["references"][3][1][[0, -1]], y)

    data = prepare_3d(snapshot, {}, progress, threading.Event())
    image = next(mesh for mesh in data["meshes"] if mesh["surfaces"] == (3,))
    # Mesh points are local; the matrix supplies the unchanged image vertex.
    np.testing.assert_allclose(
        [image["points"][:, 1].min(), image["points"][:, 1].max()], [-3, 3]
    )
    np.testing.assert_allclose(
        image["matrix"][:3, 3],
        be.to_numpy(
            minimal_optic.surfaces[-1].geometry.cs.get_effective_transform()[0]
        ).ravel(),
    )
    assert minimal_optic.surfaces[-1].aperture is None
