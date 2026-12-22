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
  load a lens and run analyses through tool calls, without writing code.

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
* reference files for building systems, analysis, optimization, tolerancing
  and the PyTorch backend, which the assistant reads only when it needs them.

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
lens, inspects it and runs analyses through tools, and gets structured numbers
back, without writing or running any Python. This also works in chat clients
that have no Python sandbox.

The server is **experimental**: its tools may change or be removed in any
release.

Install
~~~~~~~

The server is an optional extra:

.. code-block:: bash

   pip install "optiland[mcp]"

It runs over stdio. Your MCP client starts it for you; you do not run it by
hand. To check that it is installed, run:

.. code-block:: bash

   python -m optiland.mcp --help

The only option is ``--root``, the directory lens files may be loaded from. It
defaults to the directory the server starts in.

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

If a call fails, the tool returns the reason, for example an unknown sample
name together with the list of available samples, and the assistant can
correct itself.

What the server can and cannot do
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* No tool runs code you give it, writes files, or uses the network.
* Lens files can only be loaded from ``--root`` or below it. A lens file may
  itself name material data files elsewhere, so load only files you trust.
* Lenses live in memory for as long as the client keeps the server running.
  Nothing is saved.
* There are no tools yet to edit, optimize, save or plot a lens. For that,
  have the assistant write Python with the agent skill above.

Troubleshooting
~~~~~~~~~~~~~~~

* **The client shows no Optiland tools:** run the configured command yourself
  in a terminal, for example ``/full/path/to/python -m optiland.mcp --help``.
  If it reports that the server needs an extra, install ``optiland[mcp]`` into
  that interpreter.
* **"outside the root directory":** start the server with ``--root`` set to a
  directory that contains your lens files.
* **To try the tools without an assistant,** use the `MCP Inspector
  <https://modelcontextprotocol.io/docs/tools/inspector>`__:
  ``npx @modelcontextprotocol/inspector python -m optiland.mcp``.
* The server writes log messages to stderr; most clients show them in their
  MCP log.
