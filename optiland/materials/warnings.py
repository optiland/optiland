"""Material warnings module.

Defines custom warning classes for the Optiland materials system.

Kramer Harrison, 2025
"""

from __future__ import annotations


class OptilandMaterialWarning(UserWarning):
    """Emitted when a material result may not be what was intended.

    Covers lookups that resolve by fuzzy match or are ambiguous, refractive index
    values outside the material's data range, and missing extinction data.
    """
