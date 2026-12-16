"""Batching plan of the batched ray evaluator.

Groups the ray operands and residual-block rays of an optimization problem into
super-bundles, one per (optic, wavelength), and records how each operand reads
its value. Private to :mod:`optiland.optimization.batched_evaluator`.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from optiland.optimization._batched_bundle import _BundleJob, _PupilSegment

# Operand types that call optic.trace_generic (single-ray operands)
_TRACE_GENERIC_OPERANDS = frozenset(
    {
        "real_x_intercept",
        "real_y_intercept",
        "real_z_intercept",
        "real_x_intercept_lcs",
        "real_y_intercept_lcs",
        "real_z_intercept_lcs",
        "real_L",
        "real_M",
        "real_N",
        "AOI",
    }
)

# Operand types that call optic.trace (distribution-of-rays operands)
_TRACE_OPERANDS = frozenset(
    {
        "rms_spot_size",
    }
)

# Single-ray operands that read one per-surface ray attribute directly. With a
# scalar target, their residuals are computed in one vectorized step.
_GENERIC_ATTRS = {
    "real_x_intercept": "x",
    "real_y_intercept": "y",
    "real_z_intercept": "z",
    "real_L": "L",
    "real_M": "M",
    "real_N": "N",
}


def _make_generic_trace_key(optic, wavelength):
    """Create a grouping key for a super-bundle.

    All ray operands sharing the same optic and wavelength are batched into a
    single ``optic.trace_generic`` call.
    """
    return (id(optic), float(wavelength))


def _make_trace_key(optic, wavelength, segment: _PupilSegment):
    """Create a grouping key for a pupil sample (distribution) segment.

    ``rms_spot_size`` operands with identical parameters share one segment of
    the bundle.
    """
    return (
        id(optic),
        float(segment.Hx),
        float(segment.Hy),
        float(wavelength) if wavelength != "all" else "all",
        int(segment.num_rays),
        str(segment.distribution),
    )


class _Plan:
    """The batching plan of one analysis of a problem.

    Attributes:
        bundles: One super-bundle per (optic, wavelength).
        operand_plan: Per operand, its evaluation strategy:
            ``("generic", bundle_idx, ray_index)``,
            ``("distribution", primary_index, reads)`` (``reads`` is
            ``[(bundle, part)]``; ``primary_index`` is None unless
            ``wavelength="all"``) or ``("direct", None, None)``.
        attr_groups: Per bundle, ``{attr: (operand indices, surfaces, ray
            indices)}`` of the single-ray operands read straight from one ray
            attribute.
        optics: Optics referenced by the operands and blocks.
        all_optics: Optics with ``wavelength="all"`` operands.
        block_reads: Per block request key, ``(bundle index, part)``.
    """

    __slots__ = (
        "bundles",
        "operand_plan",
        "attr_groups",
        "optics",
        "all_optics",
        "block_reads",
    )

    def __init__(self) -> None:
        self.bundles: list[_BundleJob] = []
        self.operand_plan: list[tuple[str, Any, Any]] = []
        self.attr_groups: list[dict[str, tuple[list, list, list]]] = []
        self.optics: dict[int, Any] = {}
        self.all_optics: dict[int, Any] = {}
        self.block_reads: dict[Any, tuple[int, int]] = {}


class _PlanBuilder:
    """Builds a :class:`_Plan` from the operands and residual blocks.

    Args:
        operands: The merit operands followed by the constraint row operands.
        blocks: The residual blocks of the problem.
    """

    def __init__(self, operands: list[Any], blocks: Any) -> None:
        self._operands = operands
        self._blocks = blocks
        self._plan = _Plan()
        self._bundle_index: dict[tuple, int] = {}

    def build(self) -> _Plan:
        """Analyse the operands and blocks into a plan."""
        for i, operand in enumerate(self._operands):
            self._add_operand(i, operand)
        for block in self._blocks:
            self._add_block(block)
        self._plan.attr_groups = self._index_arrays()
        return self._plan

    def _bundle_for(self, optic, wavelength) -> int:
        """Index of the bundle of ``(optic, wavelength)``, created on demand."""
        key = _make_generic_trace_key(optic, wavelength)
        if key not in self._bundle_index:
            self._bundle_index[key] = len(self._plan.bundles)
            self._plan.bundles.append(_BundleJob(optic, wavelength))
        return self._bundle_index[key]

    def _add_operand(self, i: int, operand: Any) -> None:
        """Plan operand ``i`` according to its type."""
        op_type = operand.operand_type
        data = operand.input_data
        if data and data.get("optic") is not None:
            self._plan.optics.setdefault(id(data["optic"]), data["optic"])

        if op_type in _TRACE_GENERIC_OPERANDS:
            self._add_single_ray(i, data)
        elif op_type in _TRACE_OPERANDS:
            self._add_spot(data)
        else:
            # Non-ray operand (paraxial, aberration, lens, etc.)
            self._plan.operand_plan.append(("direct", None, None))

    def _add_single_ray(self, i: int, data: dict) -> None:
        """Plan a single-ray operand as one ray of its bundle."""
        b = self._bundle_for(data["optic"], data["wavelength"])
        ray_idx = self._plan.bundles[b].add_operand(
            i,
            data["Hx"],
            data["Hy"],
            data["Px"],
            data["Py"],
        )
        self._plan.operand_plan.append(("generic", b, ray_idx))

    def _add_spot(self, data: dict) -> None:
        """Plan a spot operand as pupil segments, one per wavelength."""
        wl = data.get("wavelength", 0.587)
        optic = data["optic"]
        num_rays = data.get("num_rays", 100)
        dist = data.get("distribution", "hexapolar")

        if wl == "all":
            # One sub-job per wavelength, merged into its bundle
            self._plan.all_optics.setdefault(id(optic), optic)
            wavelengths = optic.wavelengths.get_wavelengths()
            primary_index = optic.wavelengths.primary_index
        else:
            wavelengths = [wl]
            primary_index = None

        reads = []
        for wave in wavelengths:
            b = self._bundle_for(optic, wave)
            segment = _PupilSegment(data["Hx"], data["Hy"], num_rays, dist)
            key = _make_trace_key(optic, wave, segment)
            s = self._plan.bundles[b].add_segment(key, segment)
            reads.append((b, s + 1))
        self._plan.operand_plan.append(("distribution", primary_index, reads))

    def _add_block(self, block: Any) -> None:
        """Plan the pupil segments requested by a residual block."""
        plan = self._plan
        for request in block.trace_requests():
            plan.optics.setdefault(id(request.optic), request.optic)
            b = self._bundle_for(request.optic, request.wavelength)
            job = plan.bundles[b]
            pupil = SimpleNamespace(x=request.Px, y=request.Py)
            segment = _PupilSegment(request.Hx, request.Hy, request.size, pupil)
            s = job.add_segment(request.key, segment)
            job.block_attrs.update(request.attrs)
            plan.block_reads[request.key] = (b, s + 1)

    def _index_arrays(self) -> list[dict[str, tuple[list, list, list]]]:
        """Per-bundle index arrays of the single-ray operands."""
        attr_groups = []
        for job in self._plan.bundles:
            groups: dict[str, tuple[list, list, list]] = {}
            for ray_idx, i in enumerate(job.operand_indices):
                operand = self._operands[i]
                attr = _GENERIC_ATTRS.get(operand.operand_type)
                if attr is None:
                    continue
                idx, surfs, rays = groups.setdefault(attr, ([], [], []))
                idx.append(i)
                surfs.append(operand.input_data["surface_number"])
                rays.append(ray_idx)
            attr_groups.append(groups)
        return attr_groups
