Starting-Point Design
=====================

The design module generates ranked lens starting points from a first-order
specification (F/#, half field of view, focal length). The generator is the
optional ``protolens`` package:

.. code-block:: console

   pip install "optiland[design]"

The model weights are downloaded from Hugging Face on first use and cached.
To fetch them ahead of time, for example before going offline, run
``protolens download``.

.. code-block:: python

   from optiland.design import starting_points

   points = starting_points(2.8, 20.0, 50.0, n=4, effort="fast", seed=0)
   print(points.summary())
   best = points[0].optic                     # an Optiland Optic
   problem = points[0].optimization_problem()  # ready to optimize

``effort="fast"`` runs on a CPU in seconds to a minute; ``"standard"`` (the
default, via ``"auto"``) polishes longer. When no valid design remains,
:class:`~optiland.design.StartingPointError` is raised. Optiland's backend
and precision are the same after the call as before it.

.. autosummary::
   :toctree: design/
   :caption: Design Modules

   design
