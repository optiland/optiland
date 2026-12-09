.. _ai_assistants:

.. meta::
   :description: Use Optiland with AI coding assistants: install the Optiland agent skill and point assistants at llms.txt.

Using Optiland with AI Coding Assistants
========================================

AI coding assistants such as Claude Code, Codex or Cursor can write Optiland
scripts for you, but they often remember an older version of the API or guess
names that do not exist. Optiland provides two things that help them get it
right:

* an **agent skill**, a small set of instructions and reference files that an
  assistant loads when you ask it to work with Optiland, and
* **llms.txt** files, plain-text versions of this documentation that an
  assistant can read in one request.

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

Copy the ``skills/optiland`` folder into the skills directory of your
assistant. For Claude Code, the personal skills directory is
``~/.claude/skills/``; a project's ``.claude/skills/`` directory works too.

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

MCP server (experimental)
-------------------------

Assistants that speak the `Model Context Protocol
<https://modelcontextprotocol.io>`__ can call Optiland directly, without
writing or running code. The server is **experimental**: its tools may change
or be removed in any release.

It is an optional extra:

.. code-block:: bash

   pip install "optiland[mcp]"

and runs over stdio with ``python -m optiland.mcp``. It offers these tools:

* ``load_lens``: load a sample lens, or an Optiland JSON, Zemax, CODE V or
  OSLO file;
* ``describe_lens``: prescription, aperture, fields and wavelengths;
* ``check_lens``: the findings of ``check_system`` with their fixes;
* ``first_order``: focal length, f-number, pupils and magnification;
* ``analyze``: spot diagram, ray fan or distortion results.

No tool runs code you give it or writes files, and lens files can only be
loaded from the ``--root`` directory (by default, the directory the server
starts in) or below it. A lens file may itself name material data files
elsewhere, so load only files you trust.

For Claude Code:

.. code-block:: bash

   claude mcp add optiland -- python -m optiland.mcp --root /path/to/lenses

For Claude Desktop and other clients that read a JSON configuration:

.. code-block:: json

   {
     "mcpServers": {
       "optiland": {
         "command": "python",
         "args": ["-m", "optiland.mcp", "--root", "/path/to/lenses"]
       }
     }
   }

``python`` must be the interpreter Optiland is installed in. Give its full path
if your client does not start in that environment.
