.. _ai_assistants:

.. meta::
   :description: Use Optiland with AI assistants: install the Optiland agent skill, point assistants at llms.txt, or connect them to the Optiland MCP server.

Using Optiland with AI Coding Assistants
========================================

AI coding assistants such as Claude Code, Codex or Cursor can write Optiland
scripts for you, but they often remember an older version of the API or guess
names that do not exist. Optiland provides three things that help them get it
right:

* an **agent skill**, a small set of instructions and reference files that an
  assistant loads when you ask it to work with Optiland,
* **llms.txt** files, plain-text versions of this documentation that an
  assistant can read in one request, and
* an experimental **MCP server** (:ref:`mcp_server`) that lets any MCP client
  load, analyze, change, optimize and save a lens through tool calls, without
  writing code.

Whatever an assistant writes, review it before you rely on the numbers: check
the system with ``optiland.diagnostics.check_system(lens)``, draw it, and
compare a few results against what you expect.

The agent skill
---------------

The skill lives in the Optiland repository under
`skills/optiland <https://github.com/optiland/optiland/tree/master/skills/optiland>`_.
It follows the open ``SKILL.md`` format that most current coding assistants
read. It covers:

* the core workflow: build an ``Optic``, check it, analyze, optimize and
  tolerance it;
* the conventions that cause most mistakes, such as units, the "after" rule
  for ``thickness`` and ``material``, and sign conventions;
* reference files for building systems, analysis, design to requirements,
  optimization, tolerancing and the PyTorch backend, which the assistant reads
  only when it needs them.

Every code example in the skill runs in Optiland's test suite, so it stays in
step with the API.

Installing the skill
~~~~~~~~~~~~~~~~~~~~

Copy the skill into the skills directory of your assistant. For Claude Code,
the personal skills directory is ``~/.claude/skills/``; a project's
``.claude/skills/`` directory works too. The :doc:`command line <command_line>`
copies the skill that matches your installed version:

.. code-block:: bash

   python -m optiland skill install --dest ~/.claude/skills

If your release does not have that command, copy the ``skills/optiland`` folder
from the repository:

.. code-block:: bash

   git clone --depth 1 https://github.com/optiland/optiland.git optiland-src
   mkdir -p ~/.claude/skills
   cp -r optiland-src/skills/optiland ~/.claude/skills/

On Windows (PowerShell):

.. code-block:: powershell

   git clone --depth 1 https://github.com/optiland/optiland.git optiland-src
   New-Item -ItemType Directory -Force "$HOME\.claude\skills"
   Copy-Item -Recurse optiland-src\skills\optiland "$HOME\.claude\skills\"

For other assistants that support skills, copy the same folder into the
skills directory their documentation names. Assistants without skill support
can still use it: ask them to read ``skills/optiland/SKILL.md`` before they
start.

The skill tracks the current documentation. If you use an older Optiland
release and the assistant reports a missing name, upgrade Optiland or take the
skill from the matching release tag.

llms.txt
--------

Every build of this documentation publishes two plain-text files following the
`llms.txt <https://llmstxt.org>`__ convention:

* `llms.txt <https://docs.optiland.org/llms.txt>`__: a short description of
  Optiland and a list of every documentation page with its URL.
* `llms-full.txt <https://docs.optiland.org/llms-full.txt>`__: the guides,
  tutorials and gallery examples in a single file, with notebook code but
  without outputs.

Give an assistant the ``llms.txt`` URL when it needs to find something in the
documentation, or ``llms-full.txt`` when you want it to read everything at
once.

.. _mcp_server:

MCP server (experimental)
-------------------------

Assistants that speak the `Model Context Protocol
<https://modelcontextprotocol.io>`__ (MCP), such as Claude Desktop, Claude
Code, Cursor or VS Code, can call Optiland directly. The assistant loads a
lens, inspects and changes it, optimizes it towards your requirements and saves
the result. It gets structured numbers and pictures back, without writing or
running any Python. This also works in chat clients that have no Python
sandbox.

The server is **experimental**: its tools may change or be removed in any
release.

Install
~~~~~~~

The server is an optional extra:

.. code-block:: bash

   pip install "optiland[mcp]"

One tool, ``explore``, generates new lenses and also needs the ``protolens``
package. The other tools work without it:

.. code-block:: bash

   pip install "optiland[mcp,design]"

The server runs over stdio. Your MCP client starts it for you; you do not run it by
hand. To check that it is installed, run:

.. code-block:: bash

   python -m optiland.mcp --help

The only option is ``--root``, the directory lens files may be loaded from and
saved to. It defaults to the directory the server starts in.

Connect a client
~~~~~~~~~~~~~~~~

**Claude Code:**

.. code-block:: bash

   claude mcp add optiland -- python -m optiland.mcp --root /path/to/lenses

**Claude Desktop, Cursor and other clients that read a JSON configuration**
(for Claude Desktop, *Settings > Developer > Edit Config*):

.. code-block:: json

   {
     "mcpServers": {
       "optiland": {
         "command": "python",
         "args": ["-m", "optiland.mcp", "--root", "/path/to/lenses"]
       }
     }
   }

``python`` must be the interpreter Optiland is installed in. Clients usually
do not activate your virtual or conda environment, so give the full path, for
example ``/home/me/.venvs/optics/bin/python`` or
``C:\Users\me\.venvs\optics\Scripts\python.exe`` (in JSON, double each
backslash). Restart the client after editing its configuration.

Tools
~~~~~

A tool that changes a lens returns a **new handle** and leaves the old lens as
it was. The assistant can compare two versions and go back.

**Load and inspect**

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Tool
     - Arguments
     - Returns
   * - ``load_lens``
     - ``sample``: a sample name such as ``"CookeTriplet"``, **or** ``path``:
       an Optiland ``.json``, Zemax ``.zmx``, CODE V ``.seq`` or OSLO
       ``.len`` file under ``--root``.
     - ``handle`` (for example ``"lens-1"``), used by every other tool, and
       ``num_surfaces``.
   * - ``describe_lens``
     - ``handle``
     - The full system as saved by Optiland: surfaces, materials, aperture,
       fields and wavelengths. Lengths in mm, wavelengths in µm. An infinite
       radius or thickness is the string ``"Infinity"``.
   * - ``check_lens``
     - ``handle``
     - ``ok`` and the findings of
       :func:`~optiland.diagnostics.check_system`, each with a code, message
       and suggested fix.
   * - ``first_order``
     - ``handle``
     - ``EFL``, ``FNO``, ``EPD``, ``EPL`` (from the first surface), ``XPD``,
       ``XPL`` and ``F2`` (back focal point, both from the image surface),
       ``magnification`` and ``invariant``.
   * - ``analyze``
     - ``handle``; ``kind``: ``"spot"``, ``"rayfan"`` or ``"distortion"``;
       ``num_rings`` (spot, 1 to 32, default 6); ``num_points`` (ray fan and
       distortion, 3 to 257, default 21); ``include_points`` (spot, default
       false).
     - The analysis's ``to_dict()`` over all fields and wavelengths: RMS and
       geometric spot radii, transverse ray errors, or distortion in percent
       against field. Units are given in the result.
   * - ``render``
     - ``handle``; ``kind``: ``"layout"``, ``"spot"``, ``"rayfan"`` or
       ``"mtf"``.
     - A PNG picture: the cross section with rays, the spot diagram, the ray
       errors, or the FFT MTF at the primary wavelength.

**Judge against requirements**

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Tool
     - Arguments
     - Returns
   * - ``list_metrics``
     - none
     - What a requirement can bound: the name, plain-English label, unit,
       options and description of each metric.
   * - ``evaluate_spec``
     - ``handle``; ``spec``: the requirements, see below.
     - ``passed``, and for each requirement the worst value, the limits, the
       margin (negative if violated) and where in the field it occurs. The
       verdict is the same as that of
       :meth:`LensSpec.evaluate <optiland.design.LensSpec.evaluate>` in Python
       and of ``python -m optiland evaluate`` on the
       :doc:`command line <command_line>`.

**Change, search and save**

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Tool
     - Arguments
     - Returns
   * - ``edit_surface``
     - ``handle``; ``surface``: its index, 0 for the object; ``changes``: one
       or more of ``radius``, ``thickness``, ``conic``, ``material`` and
       ``stop``.
     - A new ``handle`` and the changed surface.
   * - ``insert_surface``
     - ``handle``; ``surface``: the number the new surface gets; ``values``: as
       ``changes``, with ``thickness`` and ``material`` required.
     - A new ``handle``, the new surface, the number of the ``stop``, the number
       of ``surfaces``, and ``dropped``, which is empty.
   * - ``remove_surface``
     - ``handle``; ``surface``: not the object, the image or the stop.
     - As ``insert_surface``, with the removed surface; ``dropped``: the pickups
       and solves that referred to it.
   * - ``edit_system``
     - ``handle``; one or more of ``aperture``, ``fields``, ``wavelengths``
       (in um) and ``ray_aiming``; each replaces the old setting.
     - A new ``handle``, the four settings of the new lens, and ``dropped``:
       vignetting factors and weights that were not kept.
   * - ``optimize``
     - ``handle``; ``spec``; ``max_evaluations`` (1 to 2000, default 400).
     - A new ``handle``, ``passed``, the merit before and after, a ``message``
       that says what is missing, and the full ``report``. Radii and
       thicknesses change. Glasses, aperture and fields do not.
   * - ``explore``
     - ``spec``; ``n``: how many lenses to generate (1 to 8, default 4);
       ``seed``: a number that repeats a search.
     - ``passed``, a ``message``, and the candidates, best first, each with its
       own ``handle`` and ``report``. Needs ``protolens``.
   * - ``save_lens``
     - ``handle``; ``path``: a ``.json`` file under ``--root``; ``overwrite``
       (default false).
     - The ``path`` of the file. This is the only tool that writes a file.
   * - ``close_lens``
     - ``handle``
     - The number of lenses still open. Unsaved changes are lost.

A ``spec`` is the JSON form of a :class:`~optiland.design.LensSpec`. It has the
focal length in mm, the F-number and the half field of view in degrees, and as
many further requirements as you need:

.. code-block:: json

   {
     "efl": 50,
     "fno": 5,
     "hfov": 20,
     "requirements": [
       {"metric": "rms_spot_um", "max": 20},
       {"metric": "mtf", "min": 0.3, "options": {"frequency": 50}}
     ]
   }

The :doc:`design_spec_guide` explains the metrics and how to read a report.

Example session
~~~~~~~~~~~~~~~

Ask the assistant, for example, *"Load the Cooke triplet sample and tell me
its focal length, f-number and on-axis RMS spot size."* It will make calls
like these (results shortened):

.. code-block:: text

   load_lens(sample="CookeTriplet")
   -> {"handle": "lens-1", "num_surfaces": 8}

   first_order(handle="lens-1")
   -> {"EFL": 49.9998, "FNO": 5.0, "EPD": 10, "EPL": 11.5122,
       "XPD": 10.2337, "XPL": -50.9613, "F2": 0.2071, ...}

   analyze(handle="lens-1", kind="spot")
   -> {"analysis": "SpotDiagram",
       "fields": [[0.0, 0.0], [0.0, 0.7], ...],
       "wavelengths": [0.48, 0.55, 0.65],
       "units": {"rms_radius": "mm", ...},
       "results": {"spots": [[{"rms_radius": 0.00379,
                               "geometric_radius": 0.00597}, ...], ...]}}

``spots`` is ordered by field, then wavelength. Other useful prompts:

* *"Load* ``designs/doublet.zmx`` *and check it for setup problems."*
* *"Compare the distortion of two of the sample lenses."*
* *"List the transverse ray errors at full field."*
* *"Draw the layout and the MTF of this lens."*

If a call fails, the tool returns the reason, for example an unknown sample
name together with the list of available samples, and the assistant can
correct itself.

Example: design to requirements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

*"Start from the Cooke triplet sample. I need a focal length of 52 mm at F/5.2,
a half field of 20 degrees, and an RMS spot radius of at most 25 µm. Save the
result."* The assistant makes these calls (results shortened, ``spec`` written
once; the numbers of a search differ a little between computers):

.. code-block:: text

   spec = {"efl": 52, "fno": 5.2, "hfov": 20,
           "requirements": [{"metric": "rms_spot_um", "max": 25}]}

   load_lens(sample="CookeTriplet")
   -> {"handle": "lens-1", "num_surfaces": 8}

   evaluate_spec(handle="lens-1", spec=spec)
   -> {"passed": false, "results": [
        {"metric": "efl_mm", "status": "fail", "value": 50.0, "margin": -1.48},
        {"metric": "fno", "status": "fail", "value": 5.0, "margin": -0.096},
        {"metric": "hfov_deg", "status": "pass", "value": 20.0, ...},
        {"metric": "rms_spot_um", "status": "pass", "value": 16.8, ...}]}

   optimize(handle="lens-1", spec=spec)
   -> {"handle": "lens-2", "passed": true,
       "merit_before": 4.004, "merit_after": 0.002, "stopped_by": "evaluations",
       "message": "The lens meets the spec. The limit of 400 evaluations
                   ended the search before it converged.", ...}

   save_lens(handle="lens-2", path="triplet-52mm.json")
   -> {"path": "/path/to/lenses/triplet-52mm.json"}

*"Can the spot be 10 µm?"* The assistant changes the limit in ``spec`` and
continues from the new lens:

.. code-block:: text

   optimize(handle="lens-2", spec=spec)
   -> {"handle": "lens-3", "passed": false,
       "message": "The lens does not meet the spec: RMS spot radius
                   (rms_spot_um) is 15 um, needs at most 10 um.", ...}

The call worked, but the lens does not do what was asked. Check that the
assistant tells you so. ``lens-2`` is still there, unchanged.

What to expect from a search
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **explore often finds no lens that meets a demanding spec.** The result then
  has ``"passed": false``. Its message and reports show what is missing and by
  how much. Try more lenses, relax a requirement, or continue with ``optimize``
  on the best candidate.
* ``optimize`` is a local search. It improves a lens that is close to the
  requirements and seldom rescues one that is not. One limit far out of reach
  can keep it from meeting the others, so tighten a hard limit in steps.
* ``optimize`` and ``explore`` take from seconds to minutes. MTF requirements
  are the slowest. After 3 minutes the search ends and returns the best result
  so far, with ``"stopped_by": "time"``. The step that is running is finished
  first and the lenses are judged afterwards, so a call can take longer. If your
  client gives up earlier, raise its time limit for tools, or ask for fewer
  evaluations or lenses.
* If the client cancels a search, it stops after the running step and keeps no
  lens. Other calls wait until then.

What the server can and cannot do
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* No tool runs code you give it.
* ``save_lens`` is the only tool that writes a lens or any other file you name.
  It writes only ``.json`` files inside ``--root``, and replaces an existing
  file only if it is asked to.
* ``explore`` is the only tool that uses the network. Its first use downloads
  the ``protolens`` model into the cache folder of that package. Your
  requirements are not sent anywhere.
* Lens files can only be loaded from ``--root`` or below it. A lens file may
  itself name material data files elsewhere, so load only files you trust.
* Lenses live in memory for as long as the client keeps the server running.
  What you do not save is then lost. At most 64 lenses can be open.
* The tools cannot add or remove surfaces, change the aperture, fields or
  wavelengths, optimize mirror systems, or tolerance a lens. For that, have the
  assistant write Python with the agent skill above.

Troubleshooting
~~~~~~~~~~~~~~~

* **The client shows no Optiland tools:** run the configured command yourself
  in a terminal, for example ``/full/path/to/python -m optiland.mcp --help``.
  If it reports that the server needs an extra, install ``optiland[mcp]`` into
  that interpreter.
* **explore reports that protolens is missing:** install ``optiland[design]``
  into the same interpreter and restart the client.
* **"outside the root directory":** start the server with ``--root`` set to a
  directory that contains your lens files.
* **To try the tools without an assistant,** use the `MCP Inspector
  <https://modelcontextprotocol.io/docs/tools/inspector>`__:
  ``npx @modelcontextprotocol/inspector python -m optiland.mcp``.
* The server writes log messages to stderr; most clients show them in their
  MCP log.
