.. _getting_started:

Getting Started with the Codebase
=================================

This section helps you find your way around the Optiland codebase and run your first simulation.

Exploring the Codebase
----------------------

:doc:`codebase_tour` explains the packages, how they work together and in which
order to read them.

The code is thoroughly documented, so use the inline comments and function/class docstrings to understand how
each module works.

Running Your First Simulation
-----------------------------

Here’s a simple example to get you started. This script simulates a basic singlet lens,
visualizes the system, and traces some rays.

.. code-block:: python

    import matplotlib.pyplot as plt
    import numpy as np
    from optiland import optic

    # Initialize an optic system
    system = optic.Optic()

    # add surfaces to the system
    system.surfaces.add(index=0, thickness=np.inf)
    system.surfaces.add(index=1, thickness=7, radius=20.0, is_stop=True, material='N-SF11')
    system.surfaces.add(index=2, thickness=23.0)
    system.surfaces.add(index=3)

    # add aperture
    system.set_aperture(aperture_type='EPD', value=20)

    # add field
    system.fields.set_type(field_type='angle')
    system.fields.add(y=0)

    # add wavelength
    system.wavelengths.add(value=0.587, is_primary=True)

    # draw the system in 2D
    system.draw(num_rays=5)

    # trace some rays (~32x32 rays total)
    rays = system.trace(Hx=0, Hy=0, wavelength=0.587, num_rays=32, distribution='uniform')

    # print the first 10 ray y intersection points on the image plane
    print(rays.y[:10])

    plt.show()  # display the plot when running as a script

This script demonstrates three important aspects of Optiland:

1. **Defining an optical system**: The `Optic` object is the starting point for all simulations. The aperture, fields and wavelengths are set with ``set_aperture``, ``fields.set_type``, ``fields.add`` and ``wavelengths.add``.
2. **Visualization**: Calling the `draw` method generates a 2D plot of the system.
3. **Tracing rays**: Calling the `trace` method generates rays and traces them through the system. This returns the rays at the image plane.

Save this script as `example_simulation.py` and run it using:

.. code-block:: bash

   python example_simulation.py

Alternatively, you can run the script in an interactive Python environment like Jupyter Notebook.

You should see a 2D plot of rays passing through the lens. Experiment with different parameters (e.g., radius of curvature, conic) to observe how the system behaves.

Next Steps
----------

Once you’ve run the example simulation, explore the following areas:

- **Modify optical systems**: Add more lenses or mirrors to build complex systems.
- **Use the analysis tools**: Evaluate system performance with tools like spot diagrams or wavefront analysis.
- **Experiment with optimization**: Learn how to optimize lens thickness, curvature, and other parameters for specific design goals.

For more examples, see the :ref:`example_gallery` or learn Optiland step-by-step with the :ref:`learning_guide`.
