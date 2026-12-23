Long GUI Calculations Run in Another Process
============================================

Problem
-------

A Qt window freezes while its main thread calculates. A second thread helps only
partly, because Python threads share one interpreter lock. A thread also cannot
be stopped safely, and it shares the active backend with the window.

Decision
--------

Long calculations are jobs for a worker process (``CalculationJobs`` in
``optiland_gui/services/calculation_jobs.py``). A job gets a snapshot of the
lens, never the live ``Optic``. Tolerancing runs have a second worker, so that a
long run does not block the analyses.

Consequences
------------

- The window stays usable, and a stuck job can be ended with its process.
- Everything sent to or from a worker must be picklable.
- The lens can change while a job runs. The receiver must call ``is_current``
  before it shows a result or writes it into the lens.
- The first job waits for the worker to start and import the package.
- Threads remain in use for small tasks such as reading files.

Reconsider when
---------------

Python without the interpreter lock is the normal case for our users.
