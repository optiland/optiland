.. _developers_guide:

Developer Guide
===============

.. image:: ../images/developers_guide.png
   :align: center
   :alt: A lithographic projection lens with traced rays, drawn by Optiland in 3D

|br|

This guide explains how Optiland works under the hood. It is written for
contributors, for engineers and scientists who want to add a feature their own
work needs, and for anyone curious about how an optical design package is put
together. We assume you know some Python, object-oriented programming and basic
optics, but you do not need to be an expert in any of them.

.. |br| raw:: html

      <br>

Where to start
--------------

1. :doc:`getting_started` sets up a development environment and runs the tests.
2. :doc:`codebase_tour` explains the packages, what happens when you trace a
   ray, and which source files to read first. If you read only one page, read
   this one.
3. :doc:`extension_recipes` gives step-by-step instructions for the most common
   additions: a geometry, a material, an analysis, an operand and so on.

The remaining pages each cover one part of the package in detail. You do not
need to read them in order: open the one for the part you are changing.

- **Architecture** covers the NumPy/PyTorch backend, where the speed comes from,
  and the :doc:`decisions </decisions/index>` behind the design.
- **System Model** covers what a surface is made of, and systems with several
  configurations or sequences.
- **Ray Tracing** covers the sequential and non-sequential engines and implicit
  differentiation.
- **Frameworks** covers analysis, optimization, tolerancing, visualization, the
  file format and the GUI.
- **Extending Optiland** covers recipes, installable plugins and how old API is
  deprecated.

To contribute your changes back, see :doc:`/contributing`.

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Getting Started

   getting_started
   codebase_tour

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Architecture

   configurable_backend
   performance_internals
   ../decisions/index

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: System Model

   surface_overview
   geometry_overview
   materials
   interaction_models
   propagation_models
   folded_systems
   multiconfig_framework
   sequences_framework

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Ray Tracing

   ray_overview
   nonsequential_raytracing
   implicit_differentiation

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Frameworks

   analysis_framework
   optimization_framework
   tolerancing_framework
   visualization_framework
   optiland_file_format
   gui

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Extending Optiland

   extension_recipes
   plugin_packages
   deprecations

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Maintaining the Docs

   documentation_operations
