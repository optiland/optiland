# flake8: noqa

from .angle_vs_height import PupilIncidentAngleVsHeight, FieldIncidentAngleVsHeight
from .spot_diagram import SpotDiagram, SpotReferenceType
from .encircled_energy import EncircledEnergy
from .ray_fan import RayFan, BestFitRayFan
from .y_ybar import YYbar
from .distortion import Distortion
from .grid_distortion import GridDistortion
from .distortion_strategies import (
    AffineDistortionModel,
    CentroidReferencePoint,
    ChiefRayReferencePoint,
    DistortionModel,
    DistortionResult,
    ReferencePointStrategy,
    RotationalDistortionModel,
    create_distortion_model,
)
from .field_curvature import FieldCurvature
from .field_map import FieldMap
from .chromatic_focal_shift import ChromaticFocalShift
from .thermal_focus_shift import ThermalFocusShift
from .footprint import FootprintDiagram
from .lateral_color import LateralColor
from .relative_illumination import RelativeIllumination
from .longitudinal_aberration import LongitudinalAberration
from .seidel_diagram import SeidelDiagram
from .rms_vs_field import RmsSpotSizeVsField, RmsWavefrontErrorVsField
from .pupil_aberration import PupilAberration
from .irradiance import IncoherentIrradiance
from .intensity import RadiantIntensity
from .mtf_vs_field import MTFvsField
from .through_focus_mtf import ThroughFocusMTF
from .through_focus_spot_diagram import ThroughFocusSpotDiagram
from .jones_pupil import JonesPupil
from .gaussian_beam import GaussianBeamAnalysis
from .ghost import GhostAnalysis

import optiland.plugins as _plugins

# Unlike surfaces/materials, analyses have no factory to lazily trigger
# discovery from, so plugin analyses are loaded eagerly on package import.
_plugins.load_plugins(_plugins.ANALYSES_GROUP)
