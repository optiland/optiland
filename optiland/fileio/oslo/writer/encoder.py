"""OSLO File Encoder

Converts an Optic object into an OsloDataModel.

Kramer Harrison, 2026
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from optiland.fileio.common import (
    FIELD_CLASS_TO_TYPE,
    _warn_unsupported_apodization,
    validate_material_propagation,
)
from optiland.fileio.oslo.model import OsloDataModel
from optiland.fileio.oslo.validation import validate_object_na
from optiland.fileio.oslo.writer._surfaces import SurfaceEncoder

if TYPE_CHECKING:
    from optiland.optic import Optic


def _normalized_field_coordinate(value: float, f_type: str, max_y: float) -> float:
    """Normalize a field coordinate to the OSLO field envelope.

    Args:
        value: The field coordinate (degrees for angle fields).
        f_type: The field type, ``"angle"`` or ``"object_height"``.
        max_y: The largest absolute field coordinate.

    Returns:
        The normalized coordinate, 0 if the envelope is zero.
    """
    if not max_y:
        return 0.0
    if f_type == "angle":
        return math.tan(math.radians(value)) / math.tan(math.radians(max_y))
    return value / max_y


def _field_point(field: Any, f_type: str, max_y: float) -> dict[str, float]:
    """Build the explicit OSLO field point for one Optiland field.

    Args:
        field: The Optiland field.
        f_type: The field type, ``"angle"`` or ``"object_height"``.
        max_y: The largest absolute field coordinate.

    Returns:
        The point with weight, vignetting factors and normalized x and y.
    """
    point = {"weight": field.weight, "vx": field.vx, "vy": field.vy}
    for axis in ("x", "y"):
        point[axis] = _normalized_field_coordinate(getattr(field, axis), f_type, max_y)
    return point


class OpticToOsloEncoder:
    """Encodes an Optic object into an OsloDataModel.

    Args:
        optic: The Optic instance to encode.
    """

    def __init__(self, optic: Optic):
        self.optic = optic
        self.data_model = OsloDataModel()

    def encode(self) -> OsloDataModel:
        """Perform the encoding.

        Returns:
            The populated OsloDataModel.
        """
        validate_material_propagation(self.optic)
        self.data_model = OsloDataModel()
        self.data_model.name = self.optic.name or "LENS"
        self.data_model.num_surfaces = len(self.optic.surfaces) - 1  # Excluding object
        self.data_model.settings["telecentric"] = self.optic.obj_space_telecentric

        self._encode_aperture()
        self._encode_fields()
        self._encode_wavelengths()
        self._encode_surfaces()  # surfaces must be configured before EFL is valid
        _warn_unsupported_apodization(self.optic, ".len", stacklevel=3)

        # Scaling: use actual EFL (f2) after surfaces are configured
        try:
            self.data_model.scaling = float(self.optic.paraxial.f2())
        except Exception:
            self.data_model.scaling = 1.0

        return self.data_model

    def _encode_aperture(self) -> None:
        if self.optic.aperture is None:
            return
        ap_type = self.optic.aperture.ap_type
        value = self.optic.aperture.value
        if ap_type == "objectNA":
            validate_object_na(self.optic, value)
            self.data_model.aperture["NAO"] = value
            return
        if ap_type not in {"EPD", "imageFNO", "float_by_stop_size"}:
            raise NotImplementedError("OSLO writer cannot export this system aperture")
        infinite = self.optic.object_surface.is_infinite
        try:
            # OSLO EBR is the axial beam radius at surface 1, not at the
            # entrance pupil. The shared model stores this diameter as EPD.
            diameter = (
                float(self.optic.paraxial.EPD())
                if infinite
                else 2 * abs(float(self.optic.paraxial.marginal_ray()[0][1].item()))
            )
        except ValueError:
            if ap_type != "imageFNO" or not infinite:
                raise
            # Preserve the historical no-wavelength export for infinite objects.
            self.data_model.aperture["FNO"] = value
            return
        if not math.isfinite(diameter) or diameter <= 0:
            raise ValueError("OSLO export requires a finite positive entrance beam")
        self.data_model.aperture["EPD"] = diameter

    def _encode_fields(self) -> None:
        if not self.optic.fields:
            return
        fd = self.optic.fields.field_definition
        f_type = FIELD_CLASS_TO_TYPE.get(type(fd).__name__) if fd else "angle"
        self.data_model.fields["type"] = f_type
        if f_type not in {"angle", "object_height"}:
            raise NotImplementedError(
                "OSLO writer cannot export this field definition; use native JSON"
            )
        # ANG/OBH sets the normalization envelope. Explicit RST points
        # below preserve each field's position, weight and vignetting.
        y_values = [v for f in self.optic.fields for v in (f.x, f.y)]
        max_y = max((abs(y) for y in y_values), default=0.0)
        self.data_model.fields["y"] = [max_y]
        if f_type == "angle" and max_y >= 90:
            raise NotImplementedError(
                "OSLO writer cannot export wide-angle field tables"
            )
        self.data_model.fields["points"] = {
            index: _field_point(field, f_type, max_y)
            for index, field in enumerate(self.optic.fields, 1)
        }

    def _encode_wavelengths(self) -> None:
        if self.optic.wavelengths:
            values = [w.value for w in self.optic.wavelengths]
            weights = [w.weight for w in self.optic.wavelengths]
            primary_idx = self.optic.wavelengths.primary_index

            # OSLO convention: primary wavelength must be listed first.
            if primary_idx != 0 and primary_idx < len(values):
                values = (
                    [values[primary_idx]]
                    + values[:primary_idx]
                    + values[primary_idx + 1 :]
                )
                weights = (
                    [weights[primary_idx]]
                    + weights[:primary_idx]
                    + weights[primary_idx + 1 :]
                )

            # OSLO requires wavelength 1 to carry nonzero weight (Program
            # Reference p. 123). Check after moving the native primary first.
            if weights[0] <= 0:
                raise ValueError("OSLO primary wavelength weight must be positive")
            self.data_model.wavelengths["values"] = values
            self.data_model.wavelengths["weights"] = weights
            self.data_model.wavelengths["primary_index"] = 0

    def _encode_surfaces(self) -> None:
        SurfaceEncoder(self.optic, self.data_model).encode_all()
