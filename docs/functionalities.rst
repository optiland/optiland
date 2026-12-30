.. _functionalities:

.. meta::
   :description: What Optiland can do: sequential and non-sequential ray tracing, analysis, optimization, tolerancing, coatings, materials, file formats and drawings.

Capabilities
============

An overview of what Optiland can do, with a link to the page or notebook that
shows each part in use. Looking for one specific task? Try :doc:`how_do_i`.

NumPy is the default backend. Most of what follows also runs on PyTorch, where
ray traces are differentiable and can use a GPU.

Design Tools
------------

**Surfaces.** Spherical, conic, aspheric and freeform shapes (polynomial,
Chebyshev, Zernike, Forbes, NURBS), diffraction gratings and general phase
profiles. Surfaces can refract or reflect, and can be tilted and decentered
freely. See :doc:`gallery/freeforms` and :doc:`gallery/diffractive_and_phase`.

**System setup.** Apertures are given as entrance pupil diameter, f-number,
object-space NA or stop size, and fields as angles, object heights or image
heights. Ray aiming handles wide-angle systems with strong pupil aberration
(:doc:`notebook <gallery/miscellaneous/ray_aiming>`).

**Linked and multi-state systems.** Pickups and solves tie parameters together.
:doc:`Multi-configuration systems <examples/Tutorial_4c_Zoom_Lenses_and_Multi_Configuration>`
model zoom lenses and other designs with several states. Sequences
(``Optic.add_sequence``) trace the same surfaces in a different order, for ghost
paths, reverse traces or views of one sub-assembly. They share geometry and
materials with the base system, so an edit there shows up everywhere.

**Starting points.** :func:`optiland.design.starting_points` generates ranked
starting lenses from f-number, field and focal length, using the optional
`protolens <https://github.com/optiland/protolens>`_ model
(``pip install "optiland[design]"``). See :doc:`api/api_design`.

**Design requirements.** :class:`optiland.design.LensSpec` states what a lens
must achieve and judges any lens against it, with a margin and the worst field
for every requirement. :func:`~optiland.design.explore` searches for a lens that
meets it, and :func:`~optiland.design.as_built` estimates the yield with
tolerances. See :doc:`design_spec_guide`.

Analysis Tools
--------------

**Geometric analyses.** Spot diagrams, ray fans, distortion, field curvature,
lateral color, encircled energy, footprints, relative illumination, image
simulation and more, plus paraxial properties and Seidel coefficients. All of
them are in the :doc:`analysis gallery <gallery/analysis>`.

**Wavefront, PSF and MTF.** OPD fans and maps, Zernike decomposition (standard,
fringe and Noll), and PSF and MTF by FFT or by direct Huygens-Fresnel
integration. Afocal systems use a planar reference instead of a sphere. See
:doc:`gallery/opd_psf_mtf`.

**Polarization.** Polarization ray tracing through coatings, polarizers and
retarders, Jones pupils, and vectorial PSF and MTF. Birefringent materials are
not supported. Start with
:doc:`Tutorial 5b <examples/Tutorial_5b_Introduction_to_Polarization>`.

**Gaussian beams and physical optics.** Paraxial beams through lenses, mirrors
and resonators
(:doc:`Tutorial 1f <examples/Tutorial_1f_Paraxial_Gaussian_Beams>`), and
propagation of sampled scalar fields with diffraction
(:doc:`example <examples/gaussian_beam_propagation>`).

**Prescription reports.** System data, first-order properties, surfaces,
materials and Seidel aberrations, in the console, as text or as a PDF
(:doc:`notebook <gallery/analysis/prescription>`).

Optimization and Tolerancing
----------------------------

**Optimization.** A native damped least squares optimizer with bounds and hard
constraints, SciPy's local and global methods, and PyTorch optimizers that use
the gradients of the ray trace. Merit functions are built from operands, and you
can add your own. ``GlassExpert`` picks real glasses from a catalog while it
optimizes everything else. See the :doc:`optimization_guide`.

**Tolerancing.** Sensitivity, inverse sensitivity and Monte Carlo analyses with
compensators, yield and RSS estimates. Tolerances are given in the units used on
drawings: radius, fringes, irregularity, thickness, decenter, tilt, index and
Abbe number. See the :doc:`tolerancing_guide`.

**Fabrication drawings.** ISO 10110 drawings of each element as PDF, PNG or DXF,
which can also be turned into tolerances for an analysis
(:doc:`Tutorial 11a <examples/Tutorial_11a_ISO_10110_Drawings>`).

Extended Sources
----------------

``ExtendedSourceOptic`` traces a source with a spatial and an angular extent
through a sequential system and gives the irradiance on a surface. A single-mode
fiber source is built in. For others, subclass ``BaseSource``. See
:doc:`gallery/extended_sources`.

Non-Sequential Ray Tracing
--------------------------

A separate Monte Carlo engine for illumination, stray light and non-imaging
optics, where light can hit any surface in any order. It handles Fresnel
reflections, coatings, absorption and scatter, ranks ghosts by the path that
caused them, and records irradiance, spectra, far-field patterns or whole ray
databases.

It runs forward on NumPy (10 million rays and more) or on PyTorch (around
100,000 rays), where lens shapes, source flux and scatter parameters can be
optimized by gradient descent. The engine is pre-release: see its
:ref:`limitations and roadmap <nsq_limitations_and_roadmap>`. Start with
:doc:`Tutorial 10a <examples/Tutorial_10a_Non_Sequential_and_Illumination>`.

Materials, Coatings and Thin Films
----------------------------------

**Materials.** The refractiveindex.info database is included, with the major
glass catalogs. You can also define your own dispersion models, gradient-index
media and catalogs
(:doc:`Tutorial 1c <examples/Tutorial_1c_Material_Database_and_Catalogs>`).

**Thin films.** Multilayer stacks computed with the transfer matrix method,
layer optimization, needle synthesis (which inserts new layers where they help
the most), and tolerancing of layer thickness and index. See
:doc:`Tutorial 5c <examples/Tutorial_5c_Thin_Film_Optimization_and_Needle_Synthesis>`.

Visualization and GUI
---------------------

2D layouts use Matplotlib and show surface data when you hover over an element.
3D views use VTK. Colors and styles come from
:doc:`themes <gallery/miscellaneous/themes>`, including dark ones. The
:doc:`desktop GUI <gui_quickstart>` covers lens editing, analysis, optimization
and tolerancing without writing code.

File Formats
------------

Zemax (``.zmx``), CODE V (``.seq``) and OSLO (``.len``) files can be imported and
exported, and any system can be saved as JSON. These commercial formats are only
partly documented and change over time, so check an imported lens before you rely
on it, and please `report <https://github.com/optiland/optiland/issues>`_ what
does not come through correctly. :doc:`zemax_import` and :doc:`oslo_import` list
what is supported.

Performance
-----------

As a rough guide, the NumPy backend traces 5 to 10 million ray-surfaces per
second on a CPU, and the PyTorch backend 150 million or more on a GPU. The exact
number depends on your hardware, the surface types and the number of rays.
:doc:`developers_guide/performance_internals` explains which cases take the fast
paths, and :ref:`configurable_backend` covers threads, GPU memory and precision.
