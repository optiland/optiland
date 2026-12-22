Quality Checks Work as a Ratchet
================================

Problem
-------

The project has existing debt: large files, private access between classes, a
few imports in the wrong direction. A strict limit would block every pull request
until all of it is fixed. No limit lets it grow.

Decision
--------

CI compares each file with a recorded baseline. Existing debt passes. A change
that makes a file worse fails, apart from a small allowance for the length of
files and classes. New files start at zero. The same idea applies to
the import contracts: today's violations are listed, and new ones fail.

Consequences
------------

- A contributor is never asked to clean up code that they did not break.
- The numbers only go down. Raising one needs an entry with a reason, which the
  reviewer sees in the diff.
- The counts are signs, not goals. Do not split a function only to pass. A long
  function that reads from top to bottom can be better than many small ones.

The checks are ``scripts/quality/ratchet.py`` and ``[tool.importlinter]`` in
``pyproject.toml``.

Reconsider when
---------------

The baseline is close to empty. Fixed limits are then simpler.
