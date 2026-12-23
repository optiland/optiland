API Reference
=============

Every public class, function and method in Optiland, generated from the
docstrings. If you are looking for a way to do something rather than for a
signature, :doc:`/how_do_i` is the faster route. For how the packages work
together, see :doc:`/developers_guide/codebase_tour`.

**The optical system.** Almost everything starts from an
:doc:`Optic <api_optic>`, which holds the :doc:`surfaces <api_surfaces>`,
:doc:`fields <api_fields>`, wavelengths and aperture (:doc:`api_core`). A
surface combines a :doc:`geometry <api_geometries>` with an optional
:doc:`physical aperture <api_physical_apertures>`.

**Materials and coatings.** :doc:`Materials <api_materials>`,
:doc:`coatings <api_coatings>` and :doc:`thin films <api_thin_film>`, plus the
:doc:`interaction <api_interactions>` and :doc:`phase <api_phase>` models that
decide what happens to a ray at a surface.

**Rays and propagation.** The :doc:`ray containers <api_rays>`, the
:doc:`sequential <api_raytrace>` and :doc:`paraxial <api_paraxial>` tracers, the
:doc:`non-sequential engine <api_nonsequential>`, extended
:doc:`sources <api_sources>` and :doc:`physical optics <api_physical_optics>`.

**Analysis.** :doc:`Ray-based analyses <api_analysis>`, and
:doc:`wavefront, PSF and MTF <api_wavefront>`.

**Design and tolerancing.** :doc:`Starting points <api_design>`,
:doc:`optimization <api_optimization>`, :doc:`tolerancing <api_tolerancing>` and
the :doc:`PyTorch module wrappers <api_ml>`.

**Files, drawings and infrastructure.** :doc:`File formats <api_fileio>`,
:doc:`ISO 10110 drawings <api_iso10110>`, :doc:`visualization <api_visualization>`
and the :doc:`NumPy/PyTorch backend <api_backend>`.

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Optical System

   api_optic
   api_core
   api_surfaces
   api_geometries
   api_physical_apertures
   api_fields
   api_solves
   api_multiconfig
   api_sequences
   api_environment

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Materials and Coatings

   api_materials
   api_coatings
   api_thin_film
   api_interactions
   api_phase

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Rays and Propagation

   api_rays
   api_raytrace
   api_paraxial
   api_sources
   api_physical_optics
   api_nonsequential

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Analysis

   api_analysis
   api_wavefront
   api_zernike
   api_colorimetry
   api_diagnostics
   api_prescription

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Design and Tolerancing

   api_design
   api_optimization
   api_tolerancing
   api_ml

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Files, Drawings and Infrastructure

   api_fileio
   api_iso10110
   api_visualization
   api_backend
