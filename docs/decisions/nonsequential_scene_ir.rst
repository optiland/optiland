A Separate Non-Sequential Engine with a Plain-Data Scene
========================================================

Problem
-------

In illumination and stray light, a ray can hit any object in any order, split,
scatter or stop. The sequential trace assumes a fixed order. Fast ray tracing
libraries also cannot call Python code for each hit.

Decision
--------

``optiland.nonsequential`` is its own engine. It may use the core package, but no
other core package imports it.

Inside it, a scene is first translated into a ``SceneIR``: plain data that
describes shapes, surface behavior and media, with a version number. A backend
traces that data and never sees the Python scene classes. The NumPy and PyTorch
backends are the reference, and others can be installed as plugins.

Consequences
------------

- The sequential engine stays simple and does not pay for features it lacks.
- A new backend needs no change to the scene classes.
- What a scene can do is limited by what the ``SceneIR`` can describe.
- A change to its fields raises the version. A backend states which versions it
  supports and refuses the others.

Details and the version history are in
:doc:`/developers_guide/nonsequential_raytracing`.

Reconsider when
---------------

One trace must mix both engines, for example a sequential lens inside a
non-sequential housing.
