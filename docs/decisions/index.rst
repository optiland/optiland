.. _decisions:

Design Decisions
================

Each page records one decision that still shapes the code: the problem, the
choice, what it costs, and what would make us reconsider. Read the relevant
page before you propose to change one of these.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Decision
     - In one sentence
   * - :doc:`frozen_public_api`
     - A public name or signature never changes without a deprecation period.
   * - :doc:`optic_back_references`
     - The helpers of an ``Optic`` keep a reference to it.
   * - :doc:`one_backend_interface`
     - Numerical code is written once, for NumPy and PyTorch.
   * - :doc:`generic_trace_is_the_reference`
     - The simple trace loop defines the result, and faster paths must
       reproduce its bits.
   * - :doc:`evaluation_epochs`
     - Repeated work is cached only while the system cannot change.
   * - :doc:`chief_ray_calibrated_aiming`
     - Robust ray aiming starts from the chief ray of each field.
   * - :doc:`sequences_as_views`
     - Another surface order is a set of views, not a second trace loop.
   * - :doc:`nonsequential_scene_ir`
     - The non-sequential engine is separate, and its backends read plain data.
   * - :doc:`requirements_as_data`
     - A spec holds limits and gives a verdict; it is not a merit function.
   * - :doc:`gui_worker_processes`
     - Long GUI calculations run in another process.
   * - :doc:`quality_ratchet`
     - Existing debt passes CI, and making it worse fails.

To add a page, copy the four headings of an existing one and keep it to one
screen. Put details in the developer guide and link to them. If a decision is
replaced, say so at the top of its page and link to the new one.

.. toctree::
   :hidden:
   :maxdepth: 1

   frozen_public_api
   optic_back_references
   one_backend_interface
   generic_trace_is_the_reference
   evaluation_epochs
   chief_ray_calibrated_aiming
   sequences_as_views
   nonsequential_scene_ir
   requirements_as_data
   gui_worker_processes
   quality_ratchet
