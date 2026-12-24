Optiland File Format
====================

Optiland saves an optical system as JSON. A file holds the full state of an
`Optic`: wavelengths and polarization state, fields, aperture, surfaces with all
of their properties, and pickups and solves. It is plain text, so you can read
it, compare two versions with ``git diff``, or edit a value by hand.

Saving and loading
------------------

Two functions in `optiland.fileio` do the work:

- **save_optiland_file(optic, filepath)**: Saves an `Optic` instance to a JSON file.
- **load_optiland_file(filepath)**: Loads an `Optic` instance from a JSON file.

Implementation
--------------

The Optiland file format is implemented through the recursive use of `to_dict` and `from_dict` methods in the `Optic` class and its
associated components. These methods convert the internal structure of an `Optic` instance into a nested dictionary format that can be
directly serialized to JSON.

Format version
--------------

Every file has a ``"version"`` entry, and a file without one counts as version 1.0. Loading a file with a higher major
version raises a ``ValueError`` that says to upgrade Optiland. A higher minor version still loads. A change that older
versions of Optiland cannot load must therefore raise the major version, and the same change must add the migration from
the previous format and a new frozen file. The frozen files are saved lenses in ``tests/test_fileio/optiland_files``. Never
regenerate them: if one stops loading or gives other values, the change broke the files of users.

Example Workflow
----------------

1. **Saving a File**:

.. code:: python

   from optiland.fileio import save_optiland_file

   # assumes an Optic instance named 'optic' is defined
   save_optiland_file(optic, "example_design.json")

2. **Loading a File**:

.. code:: python

   from optiland.fileio import load_optiland_file

   optic = load_optiland_file("example_design.json")

Interoperability with Zemax, CODE V and OSLO
---------------------------------------------

Optiland also reads and writes Zemax `.zmx`, CODE V `.seq` and OSLO `.len` files. Load one of these and save it as JSON to convert it. :doc:`/zemax_import` and :doc:`/oslo_import` describe what is mapped and what is not.

.. IMPORTANT::
   Tracking the file formats of commercial optical design tools (Zemax, CODE V, OSLO) is a non-trivial task as these formats 
   are not always publicly documented and are subject to change. While we strive to maintain high fidelity during 
   import and export, users may occasionally encounter functional limitations or minor bugs. We strongly encourage 
   the community to report any issues or submit pull requests on our `GitHub repository <https://github.com/optiland/optiland>`_ 
   to help improve these modules collectively.
