Architecture Overview
=====================

This page adds detail to :doc:`codebase_tour`, which maps the packages and
explains how they work together. Read that first.

The `Optic` Class
------------------

The architecture is centered around the `Optic` class, which acts as the primary container for optical system definitions and
coordinates interactions between key components. It encapsulates:

- **Field Group**: A collection of defined field points for ray tracing and analysis. These define the extent of the object.
- **Wavelength Group**: The set of wavelengths used in calculations and ray tracing.
- **Surface Group**: A collection of surfaces that define the optical system.
- **RealRayTracer**: A module for tracing real rays through the system.
- **Paraxial**: A helper class for performing paraxial calculations.
- **Aberrations**: A helper class for computing various aberration metrics.
- **Pickup and Solve Managers**: Tools for linking parameters between surfaces and solving specific system constraints.

Sequential vs Nonsequential Engines
-----------------------------------

Optiland provides two distinct ray tracing engines tailored for different optical modeling needs:

- **Sequential Engine**: Light propagates through a predefined, ordered sequence of surfaces. This is the standard model for most imaging systems (lenses, telescopes, etc.). It is extremely fast and supports differentiable optimization and wavefront-based analysis. The `Optic` class is the primary interface for this engine.
- **Nonsequential Engine**: Light can interact with any surface in any order, including multiple interactions with the same surface or escaping the system entirely. This model is essential for illumination design, stray light analysis, and systems with complex geometries (baffles, prisms, etc.). The `NSQScene` class is the primary interface for this engine.

Both engines share common underlying logic for geometry solvers, material models, and coordinate transformations, ensuring consistency across the entire package.

Extensibility
-------------

Optiland's design prioritizes extensibility:

- **New Components**: Developers can easily add new surface types, coating types, ray definitions, or analysis tools, etc. by following existing patterns.
- **Custom Optimizations**: The optimization framework supports user-defined variables and operands.
- **Visualization Customization**: Modular visualization classes allow for tailored rendering of components or results.

.. note::
   For details on the architecture of the PySide6-based Graphical User Interface (GUI), please refer to the :ref:`developers_guide_gui` section.

A Note on Circular References
------------------------------

``Optic`` holds a ``Paraxial``, an ``Aberrations`` helper, and a ``RealRayTracer``, and each of
those in turn keeps a back-reference to the owning ``Optic`` (e.g. ``Paraxial.optic``) so it can
read the current surfaces, fields, and wavelengths without every call site threading that state
through as arguments. This is a deliberate, accepted design choice, not an oversight:

- These helper classes are not meant to be used standalone — they exist to decompose ``Optic``'s
  behavior into focused pieces, and always operate against exactly one ``Optic`` instance for
  their whole lifetime.
- The back-reference avoids a much larger refactor (passing ``Optic`` state into every paraxial,
  aberration, and ray-tracing method call) for no practical benefit, since none of these helpers
  are ever detached from their owner or shared across systems.
- Python's garbage collector handles reference cycles like this without special-casing (there is
  no manual memory management concern here as there might be in a language without cyclic GC).

If you find yourself adding a new helper class of this shape, following the same pattern
(store the owning ``Optic`` once in ``__init__``, keep the helper single-purpose) is expected and
does not need to be redesigned away.

With this high-level understanding of Optiland's backend architecture, we can now dive deeper into individual components in their dedicated sections.
