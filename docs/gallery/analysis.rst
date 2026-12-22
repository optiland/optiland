.. _gallery_analysis:

Analysis
========

One notebook per analysis. They all follow the same pattern: pass an ``Optic`` to the
analysis class, then call ``view()``. PSF, MTF and wavefront analyses are in
:doc:`opd_psf_mtf`, and :doc:`../api/api_analysis` lists every class.

Image Quality
-------------

.. nbgallery::
    analysis/spot
    analysis/through_focus_spot_diagram
    analysis/encircled_energy
    analysis/ray_fan
    analysis/ray_fan_best_fit
    analysis/image_simulation

Aberrations
-----------

.. nbgallery::
    analysis/seidel_diagram
    analysis/field_curvature
    analysis/distortion
    analysis/grid_distortion
    analysis/longitudinal_aberration
    analysis/chromatic_focal_shift
    analysis/lateral_color
    analysis/pupil_aberration

Performance Across the Field
----------------------------

.. nbgallery::
    analysis/rms_spot_size_vs_field
    analysis/rms_wavefront_error_vs_field
    analysis/field_map
    analysis/angle_vs_image_height_through_field
    analysis/angle_vs_image_height_through_pupil

Illumination, Ghosts and Polarization
-------------------------------------

.. nbgallery::
    analysis/relative_illumination
    analysis/irradiance
    analysis/radiant_intensity
    analysis/ghost_analysis
    analysis/jones_pupil

System and Surface Data
-----------------------

.. nbgallery::
    analysis/lens_info
    analysis/prescription
    analysis/y_ybar
    analysis/footprint
    analysis/sag_surface_analysis
    analysis/thermal_focus_shift
