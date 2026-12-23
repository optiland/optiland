.. _command_line:

.. meta::
   :description: The headless Optiland command line: show version and backends, check a saved lens file, judge it against a spec and install the agent skill.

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

Judging a lens against a spec
-----------------------------

.. code-block:: bash

   python -m optiland evaluate LENS SPEC

``LENS`` is an Optiland JSON file and ``SPEC`` is a JSON file of requirements,
written by ``optiland.design.LensSpec.save`` or by hand. This feature is
experimental.

A spec for a 50 mm F/5 lens with a 20 degree half field, saved as
``spec.json``:

.. code-block:: json

   {
     "schema": 1,
     "efl": 50,
     "fno": 5,
     "hfov": 20,
     "max_ttl": 65,
     "min_bfd": 40,
     "requirements": [
       {"metric": "rms_spot_um", "max": 20},
       {"metric": "max_distortion_pct", "max": 0.5},
       {"metric": "mtf", "min": 0.3, "options": {"frequency": 50}}
     ]
   }

Here ``efl`` and ``max_ttl`` are in mm, ``hfov`` in degrees, and the ``mtf``
frequency in cycles/mm. Judging the Cooke triplet sample, saved as
``triplet.json``:

.. code-block:: bash

   python -m optiland evaluate triplet.json spec.json

.. code-block:: text

   triplet.json
   The lens does not meet the spec (7 pass, 1 fail)
   +------------------------------+-----------------+-----------+----------+-------------------------------------+----------+
   | Requirement                  |           Limit |     Value |   Margin | Worst at                            | Status   |
   +==============================+=================+===========+==========+=====================================+==========+
   | Focal length                 | 49.5 to 50.5 mm |     50 mm |  +0.5 mm | -                                   | PASS     |
   | F-number                     |      4.9 to 5.1 |         5 |     +0.1 | -                                   | PASS     |
   | Half field of view           | at least 20 deg |    20 deg |    0 deg | field (0, 1), 0.55 um               | PASS     |
   | Total track length           |   at most 65 mm |  60.18 mm | +4.82 mm | -                                   | PASS     |
   | Back focal distance          |  at least 40 mm |  42.21 mm | +2.21 mm | -                                   | PASS     |
   | RMS spot radius              |   at most 20 um |  16.79 um | +3.21 um | field (0, 0.7), 0.55 um             | PASS     |
   | Maximum distortion           |   at most 0.5 % | 0.06202 % | +0.438 % | field (0, 1), 0.55 um               | PASS     |
   | MTF at 50 cycles/mm, 0.55 um |    at least 0.3 |   0.06176 |   -0.238 | field (0, 0.7), 0.55 um, tangential | FAIL     |
   +------------------------------+-----------------+-----------+----------+-------------------------------------+----------+
   Evaluated at fields (Hx, Hy) (0, 0), (0, 0.7), (0, 1) and wavelengths 0.48, 0.55, 0.65 um.

The exit code is:

* ``0``: every requirement passed,
* ``1``: not passed. A requirement failed or could not be measured (``ERROR``),
  or the lens loaded but could not be evaluated,
* ``2``: a file could not be read, or could not be loaded as a lens or spec.

With ``--json``, the output holds ``passed``, the ``spec``, the lens ``fields``
and ``wavelengths``, the ``diagnostics`` and one entry in ``results`` per
requirement. If no verdict was reached, it holds ``error`` instead of
``results``.

The exit code makes this a check for a repository of lenses. For example, as
a GitHub Actions job:

.. code-block:: yaml

   jobs:
     lens-spec:
       runs-on: ubuntu-latest
       steps:
         - uses: actions/checkout@v4
         - uses: actions/setup-python@v5
           with:
             python-version: "3.12"
         - run: pip install optiland
         - run: python -m optiland evaluate triplet.json spec.json

The agent skill
---------------

.. code-block:: bash

   python -m optiland skill path
   python -m optiland skill install --dest ~/.claude/skills

``skill path`` prints the folder of the :doc:`agent skill <ai_assistants>` that
ships with your installed version. ``skill install`` copies it to
``<dest>/optiland``. It does not replace an existing copy unless you add
``--force``.
