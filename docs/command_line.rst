.. _command_line:

.. meta::
   :description: The headless Optiland command line: show version and backends, check a saved lens file and install the agent skill.

Command Line
============

``python -m optiland`` answers common questions about an installation or a saved
lens without opening the GUI, for use in a shell, a script, a CI job or by an
AI coding assistant. The ``optiland`` command, which launches the GUI, is a
separate entry point.

Add ``--json`` to any command below to get machine-readable output.

Installation information
------------------------

.. code-block:: bash

   python -m optiland info

This prints the Optiland and Python versions, the available backends (NumPy,
and PyTorch with its CUDA and MPS support) and the installed plugins.

Checking a lens file
--------------------

.. code-block:: bash

   python -m optiland check my_lens.json

This loads a file written by ``save_optiland_file`` and runs
``optiland.diagnostics.check_system`` on it. The exit code is:

* ``0``: no errors (there may be warnings),
* ``1``: at least one error,
* ``2``: the file could not be loaded.

The agent skill
---------------

.. code-block:: bash

   python -m optiland skill path
   python -m optiland skill install --dest ~/.claude/skills

``skill path`` prints the folder of the :doc:`agent skill <ai_assistants>` that
ships with your installed version. ``skill install`` copies it to
``<dest>/optiland``. It does not replace an existing copy unless you add
``--force``.
