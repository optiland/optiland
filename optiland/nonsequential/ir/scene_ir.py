"""SceneIR -- the top-level data-only scene description.

Kramer Harrison, 2026
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Literal

import numpy as np

from optiland.backend.utils import is_torch_tensor
from optiland.nonsequential.ir.bsdf_ir import BsdfIR
from optiland.nonsequential.ir.medium_ir import MediumIR
from optiland.nonsequential.ir.path_filter_ir import PathFilterIR
from optiland.nonsequential.ir.tables import AngularSpectralTable, SpectralTable

# Primitive geometry kinds this revamp's lowering knows how to produce.
# "mesh" is included for completeness but requires the optional trimesh
# dependency to round-trip back into a live MeshGeometry.
PrimitiveKind = Literal[
    "conic",
    "plane",
    "annulus",
    "frustum",
    "sphere",
    "mesh",
    "bspline_sag",
    "sag_newton",
]

# Kinds only the reference engines can trace. ``"sag_newton"`` carries a live
# Python object (``params["reference"]``) because its surface is defined by
# arbitrary Newton-solved sag code, so it has no JSON form and a plugin
# backend cannot read it; a plugin's ``unsupported()`` reports every
# primitive whose kind is in this set. The reference engines trace them
# through the live component, so their ``unsupported()`` stays the default.
REFERENCE_ONLY_KINDS: frozenset[str] = frozenset({"sag_newton"})

# Which physical interaction a primitive's hit dispatches to, independent of
# any BsdfIR scatter overlay. A future BSDF-lobe rework could fold
# refractive/reflective/absorbing into BsdfIR itself, at which point this
# field would become redundant -- it has not been folded in yet.
ComponentKind = Literal["refractive", "reflective", "absorbing"]

EmitterKind = Literal["point", "collimated", "extended", "ies"]

SensorKind = Literal["irradiance", "spectral", "far_field", "ray_database"]


IR_SCHEMA_VERSION: int = 6
"""Current :class:`SceneIR` schema version.

Bumped on any field change to the IR dataclasses; each bump gets a line in
the IR changelog (``docs/developers_guide/nonsequential_raytracing.rst``).
Version 1 is the implicit shape before versioning existed.
"""


@dataclass(frozen=True)
class PrimitiveIR:
    """One surface, as plain data.

    Medium topology: the geometric normal ``n_geom`` at a hit (see
    ``ComponentGeometry.ray_intersect``) points from the front medium into
    the back medium. A ray travelling along ``+n_geom`` leaves
    ``front_medium_id`` and enters ``back_medium_id``; a ray travelling
    along ``-n_geom`` does the reverse. These two ids are authoritative: the
    reference engines resolve the same media from the live components, and a
    test checks that both agree on every hit.

    Attributes:
        id: Index into ``SceneIR.primitives``; referenced by
            :attr:`VolumeIR.boundary_primitive_ids`.
        kind: Geometry family; ``params`` is interpreted according to it.
        to_world: ``(4, 4)`` homogeneous local -> global transform.
        params: Kind-specific geometry parameters, e.g. for ``"conic"``:
            ``{"radius": ..., "conic": ..., "aperture_radius": ...}``. Values
            may be plain floats or backend arrays (a differentiable
            ``torch.Tensor`` stays attached; the translatability checklist
            only forbids closures and stateful objects, not autograd-carrying
            arrays). For ``"bspline_sag"``: ``{"radius", "conic", "domain",
            "coefficients", "aperture_radius"}``, with ``domain`` the
            ``(x0, x1, y0, y1)`` rectangle and ``coefficients`` the
            ``(ny, nx)`` control net. For ``"sag_newton"``: ``{"reference",
            "aperture_radius"}``, where ``reference`` is the live geometry
            object: reference engines only, not JSON-serializable.
        bsdf: Attached scatter model, if any (``BsdfIR(kind="none")`` when
            the surface is bare specular/refractive/absorbing).
        interior_medium_id: Deprecated alias of ``back_medium_id``, kept so
            IR built before schema version 3 still constructs.
        exterior_medium_id: Deprecated alias of ``front_medium_id``.
        volume_id: Index into ``SceneIR.volumes`` of the first volume whose
            boundary contains this primitive, or ``None``. A cemented
            interface bounds two volumes; :attr:`VolumeIR.boundary_primitive_ids`
            lists both.
        component_kind: Which physical interaction this primitive's hit
            dispatches to (see :data:`ComponentKind`).
        scatter_fraction: Probability that a hit ray is routed through
            ``bsdf`` rather than the specular/refractive path.
        name: Human-readable label, for diagnostics.
        front_medium_id: Index into ``SceneIR.media`` of the medium on the
            ``-n_geom`` side. Defaults to ``exterior_medium_id``.
        back_medium_id: Index into ``SceneIR.media`` of the medium on the
            ``+n_geom`` side. Defaults to ``interior_medium_id``.
        coating_front: ``R``/``T`` for a ray arriving from the front medium,
            replacing bare Fresnel; ``None`` means bare Fresnel from the two
            media's ``n_table``. Refractive primitives only.
        coating_back: As ``coating_front``, for a ray arriving from the back
            medium.
        mirror_reflectance: Reflectance of a reflective primitive: a
            constant, a :class:`~optiland.nonsequential.ir.tables.SpectralTable`
            (``kind="R"``) or an
            :class:`~optiland.nonsequential.ir.tables.AngularSpectralTable`.
            ``None`` for other component kinds, or when lowered without
            tables.
    """

    id: int
    kind: PrimitiveKind
    to_world: np.ndarray
    params: dict[str, Any]
    bsdf: BsdfIR
    interior_medium_id: int
    exterior_medium_id: int
    volume_id: int | None
    component_kind: ComponentKind
    scatter_fraction: float
    name: str = ""
    front_medium_id: int | None = None
    back_medium_id: int | None = None
    coating_front: AngularSpectralTable | None = None
    coating_back: AngularSpectralTable | None = None
    mirror_reflectance: float | SpectralTable | AngularSpectralTable | None = None

    def __post_init__(self) -> None:
        """Fill the authoritative medium ids from their aliases, or check them.

        Raises:
            ValueError: If a medium id and its alias disagree.
        """
        for new, old in (
            ("front_medium_id", "exterior_medium_id"),
            ("back_medium_id", "interior_medium_id"),
        ):
            value = getattr(self, new)
            if value is None:
                object.__setattr__(self, new, getattr(self, old))
            elif value != getattr(self, old):
                raise ValueError(
                    f"PrimitiveIR {self.name!r}: {new}={value} disagrees with its "
                    f"alias {old}={getattr(self, old)}."
                )


@dataclass(frozen=True)
class VolumeIR:
    """A closed, outward-oriented set of boundary primitives.

    Lowered from each validated
    :class:`~optiland.nonsequential.components.volume.Volume` in the scene
    (one per ``Lens``, two per ``Doublet``). Medium sidedness on a hit comes
    from the primitive's ``front_medium_id``/``back_medium_id``; this record
    says which primitives close a solid and what fills it.

    Attributes:
        id: Index into ``SceneIR.volumes``.
        name: Human-readable label.
        boundary_primitive_ids: Ids into ``SceneIR.primitives`` forming the
            closed boundary.
        interior_medium_id: Index into ``SceneIR.media`` for the volume's
            interior.
    """

    id: int
    name: str
    boundary_primitive_ids: tuple[int, ...]
    interior_medium_id: int


@dataclass(frozen=True)
class EmitterIR:
    """A ray source, as plain data.

    Attributes:
        id: Index into ``SceneIR.emitters``.
        kind: Source family; ``params`` is interpreted according to it.
        to_world: ``(4, 4)`` homogeneous local -> global transform.
        params: Kind-specific parameters, including ``total_flux`` and the
            ``spectrum`` dict (``{"wavelengths": [...], "weights": [...]}``).
            Kind ``"ies"`` holds the arrays of
            :class:`~optiland.nonsequential.sources.ies.IntensityTable` and the
            emitting area: ``aperture_radius`` for a disk, ``width`` (local x)
            and ``height`` (local y) for a rectangle, all ``None`` for a point.
        medium_id: Index into ``SceneIR.media`` for the medium the source is
            embedded in, or ``None`` for vacuum.
        name: Human-readable label.
    """

    id: int
    kind: EmitterKind
    to_world: np.ndarray
    params: dict[str, Any]
    medium_id: int | None
    name: str = ""


@dataclass(frozen=True)
class SensorIR:
    """A detector, as plain data.

    Attributes:
        id: Index into ``SceneIR.sensors``.
        kind: Detector family; ``params`` is interpreted according to it.
        to_world: ``(4, 4)`` homogeneous local -> global transform.
        params: Kind-specific parameters (extents, pixel counts, splat, ...).
        primitive_id: Index into ``SceneIR.primitives``, reserved for a
            future unification of detectors into the primitive list itself.
            Always ``None`` -- detectors are dispatched by
            :mod:`optiland.nonsequential.detectors.dispatch`, a single
            nearest-hit routine shared by both reference backends (PR10
            deleted the two near-duplicate ``_intersect_detectors``
            implementations that previously lived on
            ``ArrayBackend``/``TorchBackend`` and had diverged in their
            grad-attachment semantics; D-10).
        absorb: Whether a hit terminates the ray. ``False`` => transmissive,
            mid-system sampling: the hit is recorded and the ray continues
            unchanged. Implemented as of PR10; mirrors the live detector's
            ``BaseDetector.absorb``.
        name: Human-readable label.
        path_filter: The detector accumulates only rays whose path signature
            matches this expression; ``None`` accumulates every ray. A
            non-matching ray still ends at an absorbing sensor. Sensors with
            equal ``to_world`` and extent each see every ray arriving there
            if at least one of them has a filter, and every ray ends there
            if any of them absorbs.
    """

    id: int
    kind: SensorKind
    to_world: np.ndarray
    params: dict[str, Any]
    primitive_id: int | None = None
    absorb: bool = True
    name: str = ""
    path_filter: PathFilterIR | None = None


@dataclass(frozen=True)
class RngContract:
    """Which RNG algorithm the scene's random draws are contracted to.

    Not a trace seed -- ``trace(seed=...)`` stays a per-call argument. This
    documents the *algorithm* every conforming backend must implement:
    PCG32, keyed by ``(seed, ray_id, bounce, event_slot)``. See
    :mod:`optiland.nonsequential.rng`.

    Attributes:
        algorithm: RNG algorithm identifier.
        version: Key-layout version, bumped if the ``(seed, ray_id, bounce,
            event_slot)`` mixing scheme in :mod:`optiland.nonsequential.rng`
            ever changes incompatibly.
    """

    algorithm: str = "pcg32"
    version: int = 1


@dataclass(frozen=True)
class SamplingPolicy:
    """Rare-path sampling policy.

    Every default reproduces the engine's pre-PR11 forward behaviour
    exactly: ``reflect_prob="fresnel"`` is the unconditional
    Fresnel-probability branch that always existed, and ``split_depth=0``
    means "never split," which was the only mode that existed before PR11.
    Set on a scene via ``NSQScene.sampling_policy``.

    Attributes:
        reflect_prob: Importance-sampling probability for the reflect
            branch (see
            :func:`optiland.nonsequential.sampling.resolve_reflect_prob`).
            ``"fresnel"`` uses the Fresnel reflectance itself (today's
            behaviour); ``"auto"`` clamps it into ``[0.25, 0.75]``; an
            explicit float fixes the probability. Works on both backends
            and under autograd -- the branch decision is always drawn from
            a detached probability with a compensating attached weight, so
            only the *variance* changes, never the expectation.
        split_depth: NumPy forward engine only; bounded bounce-splitting
            depth (see
            :mod:`optiland.nonsequential.backends.array_backend`). ``0`` =
            never split (the only mode the Torch backend supports -- it
            forces ``split_depth=0`` and warns if the scene sets a nonzero
            value, since fixed tensor shapes are required for the autograd
            graph).
        split_budget: Cap on live rays during splitting, as a multiple of
            ``batch_size``. Unused while ``split_depth=0``. Rays spawned
            beyond the cap are Russian-rouletted, not dropped.
        rr_start_flux: Russian-roulette threshold, as a fraction of
            per-ray initial flux (see
            :func:`optiland.nonsequential.sampling.russian_roulette`).
            Replaces the old biased hard kill below ``min_flux`` on
            both backends.
    """

    reflect_prob: float | Literal["fresnel", "auto"] = "fresnel"
    split_depth: int = 0
    split_budget: float = 4.0
    rr_start_flux: float = 1e-3


@dataclass(frozen=True)
class SceneIR:
    """The complete, backend-portable scene description.

    Attributes:
        primitives: All surfaces (from every compound component's flat
            ``.surfaces`` list), in ``scene.surfaces`` order.
        volumes: One entry per validated ``Volume`` in the scene (see
            :class:`VolumeIR`).
        media: Every distinct medium referenced by a primitive or emitter,
            deduplicated by catalog name (or the single shared vacuum
            entry).
        emitters: All sources, in ``scene.sources`` order.
        sensors: All detectors, in ``scene.detectors`` order.
        rng: RNG algorithm contract (see :class:`RngContract`).
        sampling: Rare-path sampling policy (see :class:`SamplingPolicy`).
        schema_version: IR schema version this scene was lowered to; a backend
            declares the range it accepts via
            :attr:`~optiland.nonsequential.backends.base.TracerBackend.supported_ir_versions`.
    """

    primitives: tuple[PrimitiveIR, ...]
    volumes: tuple[VolumeIR, ...]
    media: tuple[MediumIR, ...]
    emitters: tuple[EmitterIR, ...]
    sensors: tuple[SensorIR, ...]
    rng: RngContract = field(default_factory=RngContract)
    sampling: SamplingPolicy = field(default_factory=SamplingPolicy)
    schema_version: int = IR_SCHEMA_VERSION


# ---------------------------------------------------------------------------
# JSON round-trip (translatability checklist rule 5)
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """Recursively convert IR field values to plain JSON-safe Python.

    Detaches ``torch.Tensor`` and ``numpy.ndarray`` values to nested lists
    (matching the detach convention already used by
    :mod:`optiland.nonsequential.serialization`), and dataclasses to plain
    dicts tagged with their class name for :func:`_from_jsonable` to reverse.

    Args:
        value: Any IR field value.

    Returns:
        A value built only from ``dict``, ``list``, ``str``, ``float``,
        ``int``, ``bool``, and ``None``.
    """
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if is_torch_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if is_dataclass(value):
        return {
            "__ir_type__": type(value).__name__,
            "fields": {
                f.name: _jsonable(getattr(value, f.name)) for f in fields(value)
            },
        }
    raise TypeError(
        f"Cannot serialize {value!r} of type {type(value).__name__} to JSON: "
        "SceneIR values must be dataclasses, dicts, lists/tuples, arrays, or "
        "plain scalars (translatability checklist rule 2)."
    )


_IR_TYPES: dict[str, type] = {
    "SceneIR": SceneIR,
    "PrimitiveIR": PrimitiveIR,
    "VolumeIR": VolumeIR,
    "EmitterIR": EmitterIR,
    "SensorIR": SensorIR,
    "MediumIR": MediumIR,
    "PathFilterIR": PathFilterIR,
    "BsdfIR": BsdfIR,
    "RngContract": RngContract,
    "SamplingPolicy": SamplingPolicy,
    "SpectralTable": SpectralTable,
    "AngularSpectralTable": AngularSpectralTable,
}

# Fields whose JSON-list value must be restored as a numpy array rather than
# left as a plain Python list (everything else round-trips as list/dict/
# scalar unchanged).
_ARRAY_FIELDS = {"to_world"}


def _from_jsonable(value: Any) -> Any:
    """Inverse of :func:`_jsonable`.

    Args:
        value: A value previously produced by :func:`_jsonable`.

    Returns:
        The reconstructed dataclass / dict / list / scalar tree.
    """
    if isinstance(value, dict) and "__ir_type__" in value:
        cls = _IR_TYPES[value["__ir_type__"]]
        kwargs = {}
        for name, raw in value["fields"].items():
            restored = _from_jsonable(raw)
            if name in _ARRAY_FIELDS and isinstance(restored, list):
                restored = np.array(restored, dtype=np.float64)
            elif isinstance(restored, list) and name in (
                "primitives",
                "volumes",
                "media",
                "emitters",
                "sensors",
                "boundary_primitive_ids",
                "operands",
                "primitive_ids",
                "events",
            ):
                restored = tuple(restored)
            kwargs[name] = restored
        return cls(**kwargs)
    if isinstance(value, dict):
        return {k: _from_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_from_jsonable(v) for v in value]
    return value


def scene_ir_to_dict(scene_ir: SceneIR) -> dict:
    """Serialize a :class:`SceneIR` to a JSON-safe dict, losslessly.

    Args:
        scene_ir: The IR to serialize.

    Returns:
        A dict built only from JSON-safe primitives, restorable via
        :func:`scene_ir_from_dict`.
    """
    return _jsonable(scene_ir)


def scene_ir_from_dict(d: dict) -> SceneIR:
    """Reconstruct a :class:`SceneIR` from a dict produced by
    :func:`scene_ir_to_dict`.

    Args:
        d: Dict previously produced by :func:`scene_ir_to_dict`.

    Returns:
        The reconstructed :class:`SceneIR`.
    """
    return _from_jsonable(d)
