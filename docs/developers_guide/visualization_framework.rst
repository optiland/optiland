Visualization Framework
=======================

Optiland draws systems in 2D with Matplotlib and in 3D with VTK. The main
classes are:

- **OpticViewer**: Draws an `Optic` in 2D. This is what ``Optic.draw`` uses.
- **OpticViewer3D**: Draws an `Optic` in an interactive 3D window. This is what ``Optic.draw3D`` uses.
- **OpticalSystem**: Finds the lenses, mirrors and other elements of a system and hands each one to the component class that can draw it.
- **Rays2D** and **Rays3D**: Trace and draw the ray paths.
- **InteractionManager**: Shows a tooltip when you hover over a component in a 2D plot.
- **themes** and **palettes**: Define the colors and styles of 2D plots.

Theming and Palettes
--------------------

The look of 2D plots is controlled by two modules:

- **palettes.py**: Defines various color palettes (e.g., 'light', 'dark', 'solarized_light'). Each palette is a dictionary specifying colors for different plot elements like lenses, rays, and backgrounds.
- **themes.py**: Contains the `set_theme()` and `theme_context()` functions that apply a chosen palette to the Matplotlib rcParams, ensuring all subsequent plots follow the specified style.

The :doc:`themes notebook </gallery/miscellaneous/themes>` shows how to switch themes and register your own.

Interactive Pop-Up Info
-----------------------

``InteractionManager`` listens to the mouse events of the Matplotlib figure. When the cursor is over a surface or a ray bundle, it finds the matching optical component and shows its properties in a pop-up. This is enabled by default in `OpticViewer`.

Component Classes
-----------------

Each optical component, such as lenses or mirrors, has specialized classes for 2D and 3D visualization:

- **Lens2D** and **Lens3D**: Deal with rendering lenses in their respective projections, taking into account geometry, thickness, and positioning, etc.

- **Surface2D** and **Surface3D**: Handle rendering of surfaces or mirrors, accounting for their orientations and coordinate systems.

Coloring Components and Rays
----------------------------

Lens elements, mirrors, standalone surfaces and ray bundles can be colored by a pluggable strategy
from ``optiland.visualization.coloring``. Pass a strategy to ``Optic.draw``, ``Optic.draw3D`` or the
``view`` method of either viewer:

- ``component_colorizer``: a ``ComponentColorizer`` that returns the face color of a ``ComponentRef``.
  A ``ComponentRef`` holds a ``kind`` (``"lens_element"``, ``"mirror"`` or ``"surface"``) and the
  ``surface_indices`` it spans. A lens element is one glass body bounded by surfaces ``(k, k + 1)``,
  so a cemented doublet has two. Returning ``None`` keeps the default color.
- ``ray_colorizer``: a ``RayColorizer`` that returns an ``(num_rays, 4)`` RGBA array for each traced
  bundle (``None`` or NaN rows keep the default color).
- ``show_colorbar``: show a colorbar (2D) or scalar bar (3D) for each strategy that exposes a ``scale``.

Renderers never import concrete strategies. They only receive resolved colors, so a new "color by X"
feature is a new ``ComponentColorizer`` or ``RayColorizer`` subclass and needs no renderer changes.
In 3D the alpha channel is ignored and the element opacity stays fixed.

``PropertyColorizer`` colors components by any scalar function of the system and a ``ComponentRef``.
Values may be floats, NumPy scalars or Torch tensors:

.. code-block:: python

   from optiland.samples.objectives import CookeTriplet
   from optiland.visualization.coloring import ColorScale, PropertyColorizer

   def center_thickness(optic, ref):
       first, last = ref.surface_indices
       return optic.surfaces[first].thickness

   lens = CookeTriplet()
   colorizer = PropertyColorizer(
       center_thickness, scale=ColorScale(cmap="plasma", label="Thickness (mm)")
   )
   lens.draw(component_colorizer=colorizer)

Dark Mode for VTK
-----------------

The `OpticViewer3D` class includes an optional dark mode: pass ``dark_mode=True`` to ``view``.

.. note::
   The image in the :ref:`developers_guide` shows an example of the dark mode 3D visualization output for a lithographic lens system.

Camera Presets and Headless PNG Export
--------------------------------------

Both ``OpticViewer3D`` and ``NSQViewer3D`` accept a ``camera`` argument on
``view`` and ``save_image``. The presets are:

- ``"default"``: historical look (azimuth 150°, view-up along +y).
- ``"side"``: looks from +x with view-up +y, matching the 2D ``YZ`` layout.
- ``"top"``: looks from +y with view-up −x, matching the 2D ``XZ`` layout.
- ``"front"``: looks from −z (looking down +z) with view-up +y.
- ``"iso"``: looks from the ``(+1, +1, −1)`` direction with view-up +y.

``save_image`` builds the same scene as ``view`` but never starts the VTK
interactor, so it can run on headless machines, in notebooks, and in CI.
The output size is ``figsize`` multiplied by the integer ``scale``. Pass
``transparent=True`` for an RGBA PNG with a transparent background.

.. code-block:: python

   from optiland.samples.objectives import CookeTriplet
   from optiland.visualization.system import OpticViewer3D

   lens = CookeTriplet()
   viewer = OpticViewer3D(lens)
   viewer.save_image("triplet_iso.png", camera="iso", figsize=(1200, 800))

Export to glTF
--------------

Call ``export_gltf`` on an ``OpticViewer3D`` (sequential) or ``NSQViewer3D``
(non-sequential) to write the scene as glTF 2.0:

.. code-block:: python

   viewer = OpticViewer3D(CookeTriplet())
   viewer.export_gltf("cooke.gltf")  # "cooke" also works

The method returns the written path and appends a ``.gltf`` suffix when missing.
The output is one self-contained file with base64-inlined vertex data (no sidecar
``.bin``; binary ``.glb`` is unsupported), rendered offscreen. Lens elements,
mirrors and surfaces keep their viewer colors as triangle meshes, and rays are
written as line geometry. It accepts ``dark_mode``, ``camera``, ``figsize`` and
the same scene options as ``view``; for ``NSQViewer3D`` these are ``result``,
``num_rays`` and ``color_by``.

How to Extend This
------------------

**Scenario:** Add a new 2D or 3D renderer component to Optiland.

**For 2D (Matplotlib):**

**Step 1:** Create a component class in ``optiland/visualization/`` that accepts an ``Optic``
instance and a Matplotlib ``Axes`` object.
**Step 2:** Implement a ``draw()`` method that adds Matplotlib artists to the axes.
**Step 3:** Integrate with ``OpticViewer`` in ``optiland/visualization/system/optic_viewer.py`` if
the component should appear in the standard ``lens.draw()`` output.

**For 3D (VTK):**

**Step 1:** Create a component class that generates VTK actors (``vtkActor`` or ``vtkAssembly``).
**Step 2:** Integrate with ``OpticViewer3D`` in ``optiland/visualization/system/optic_viewer_3d.py``.

**Step 3:** Add tests in ``tests/test_visualization/``.

For step-by-step guidance, see :ref:`extension_recipes`.
