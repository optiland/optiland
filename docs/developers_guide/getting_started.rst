.. _getting_started:

Development Setup
=================

This page takes you from a fresh clone to a passing test run. To use Optiland
without changing it, :doc:`/installation` is all you need.

Install from source
-------------------

Optiland supports Python 3.11 through 3.14 on Windows, macOS and Linux. Clone
the repository (or your fork of it) and install it in editable mode with the
development tools:

.. code-block:: bash

   git clone https://github.com/optiland/optiland.git
   cd optiland
   uv sync --group dev                  # with uv
   pip install -e . --group dev         # or with pip 25.1 or newer

Add ``--extra torch`` (uv) or ``-e ".[torch]"`` (pip) to run the PyTorch half of
the test suite as well. A GPU is optional: the PyTorch backend also runs on the
CPU. The runtime dependencies are listed in ``pyproject.toml``.

Run the tests and the linter
----------------------------

The full test suite is slow, so run the part you are working on and let CI run
the rest:

.. code-block:: bash

   pytest -v tests/<area_you_touched>/
   ruff check .
   ruff format --check .

Most tests run once per backend. If PyTorch is not installed, they run on NumPy
only.

Next steps
----------

- :doc:`codebase_tour`: how the packages fit together, and a reading order for
  the source.
- :doc:`/contributing`: how to claim an issue, what CI checks, and what we look
  for in a pull request.
- :doc:`/quickstart`: if you have not built a lens with Optiland yet, do that
  first. The internals make much more sense afterwards.
