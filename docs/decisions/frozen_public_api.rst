The Public API Is Frozen
========================

Problem
-------

People use Optiland in scripts, notebooks and other packages that we never see.
A renamed argument breaks them, and they find out only after an update.

Decision
--------

A public class, function, method or argument is not renamed or removed, and its
signature does not change. A new optional parameter with a default is allowed.
To replace something, keep the old path working, mark it with
``optiland._deprecation.deprecated``, and add it to :doc:`/developers_guide/deprecations`.
Only the release named there may remove it.

``nonsequential`` is excluded while it is in beta.

Consequences
------------

- Moved code keeps an import at its old path.
- Some signatures stay longer than we would write them today.
- ``tests/test_public_api.py`` compares the public names, parameters and
  defaults with ``tests/public_api.txt``. A change fails until the file is
  updated, which makes it visible in the review.

Reconsider when
---------------

A major version is planned that may break callers on purpose.
