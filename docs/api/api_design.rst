Lens Design
===========

Requirements
------------

:class:`optiland.design.LensSpec` states what a lens must achieve and judges any
lens against it. :func:`optiland.design.explore` searches for a lens that meets
it, and :func:`optiland.design.as_built` estimates how many built lenses would.
They need no extra package, unless ``explore`` has to generate its own starting
lenses. See :doc:`/design_spec_guide`.

Starting points
---------------

:func:`optiland.design.starting_points` generates ranked lens starting points
from a first-order specification: F/#, half field of view and focal length.
Each candidate is an ordinary Optiland :class:`~optiland.optic.Optic` with
catalog glasses, scaled to the requested focal length and ready to analyze or
optimize.

The generator is `protolens <https://github.com/optiland/protolens>`_, a
generative model for rotationally symmetric refractive lenses, installed as an
optional extra:

.. code-block:: console

   pip install "optiland[design]"

The extra pulls in protolens and PyTorch. The model weights
(`optiland/protolens on Hugging Face <https://huggingface.co/optiland/protolens>`_)
are downloaded on first use and cached. To fetch them ahead of time, for
example before going offline, run:

.. code-block:: console

   protolens download

Usage of ``starting_points``
----------------------------

.. code-block:: python

   from optiland.design import starting_points

   # F/2.8, 20 deg half field, 50 mm focal length
   points = starting_points(2.8, 20.0, 50.0, n=4, effort="fast", seed=0)
   print(points.summary())  # one row per candidate, best first

   best = points[0]
   best.draw()                              # 2D layout
   lens = best.optic                        # an Optiland Optic
   problem = best.optimization_problem()    # variables and operands, ready to run

Optional constraints narrow the search: ``n_elements`` (an exact count or a
``(min, max)`` range), ``max_ttl`` and ``min_bfd`` in mm, and ``catalogs``
(Optiland glass catalog names, e.g. ``["schott", "ohara"]``).

``effort="fast"`` takes roughly 20 to 40 s on a laptop CPU for a few
candidates. ``"standard"`` (the default, via ``"auto"``) polishes longer and
gives better designs; a GPU helps there (``device="cuda"``). The same ``seed``,
device and package versions reproduce the same result.

Each candidate carries ``metrics`` (RMS spot, RMS wavefront error, estimated
Strehl, EFL, F/#, total track, back focal distance, maximum distortion) and
``flags`` (``out_of_domain``, ``near_known_design``, ``constraint_violated``).
Requests outside the range protolens was trained on (F/0.95 to F/16, 2 to 80
deg half field) still run, with a warning. When no valid design remains,
:class:`~optiland.design.StartingPointError` is raised. Optiland's backend and
precision are the same after the call as before it.

The `protolens documentation <https://github.com/optiland/protolens/tree/main/docs>`_
covers the model, its training domain and benchmarks.

API
---

.. autosummary::
   :toctree: design/
   :caption: Design Modules

   design
