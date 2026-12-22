Analysis Framework
==================

An analysis takes an ``Optic``, traces the rays it needs and turns them into
numbers and a plot. Spot diagrams, ray fans, distortion, encircled energy, PSF,
MTF and wavefront maps all work this way. The :doc:`API reference
</api/api_analysis>` lists every analysis, and the :ref:`example gallery
<gallery_analysis>` shows most of them in use.

How an analysis runs
--------------------

Each analysis follows a similar workflow:

1. An **Optic** instance is passed to an analysis class.
2. Ray tracing is performed as needed, with relevant rays being traced to specific surfaces or planes.
3. Results are computed based on the traced rays and the optical system configuration.
4. The computed results are stored in the analysis instance and can be visualized or exported.

Example: Spot Diagram Analysis
-------------------------------

For example, a spot diagram is computed as follows:

- The `SpotDiagram` class is instantiated with an **Optic** instance.
- Rays are traced to the image plane.
- The intersection points are recorded and visualized.

.. note::
   For details on the ray tracing framework and structure, see the :ref:`ray_overview` section.

Running an Analysis
-------------------

To run an analysis, follow these general steps:

1. **Select an Analysis Type**: Import the relevant analysis class for the desired evaluation. For example:

.. code:: python

   from optiland.analysis import SpotDiagram

2. **Create the Analysis Instance**: Pass your optical system (Optic instance) to the analysis class. When the instance is created, the required data is typically created. Optionally select specific parameters for the analysis.

.. code:: python

   spot_diagram = SpotDiagram(optic, fields='all', wavelengths='all', num_rings=6, distribution='hexapolar')

3. **Visualize the Result**: Use visualization tools to view the results.

.. code:: python

   spot_diagram.view()

How to Extend This
------------------

**Scenario:** Add a new analysis class to Optiland.

**Step 1:** Create a new file in ``optiland/analysis/my_analysis.py``.
**Step 2:** Subclass ``BaseAnalysis`` and implement ``_generate_data()`` (perform ray tracing and
store results on ``self``) and ``view()`` (plot or print the results).
**Step 3:** Register in ``optiland/analysis/__init__.py``.
**Step 4:** Add tests in ``tests/test_analysis/test_my_analysis.py``.

For step-by-step guidance, see :ref:`extension_recipes`.
