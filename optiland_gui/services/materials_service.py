"""Service behind the Materials workspace.

P0 interface: signals and method signatures are frozen here. W2 implements
the state, the design rows, selection sync, palette and compensation edits,
RAW glass substitution and GUI-state persistence. ``request_preview``,
``run_finder``, ``set_vary``, ``make_real`` and power-preserving ``apply``
are implemented later (W5 and W6) and raise ``NotImplementedError`` for now.
See ``SPEC_materials_GUI_20261214.md`` sections 7 and 9-10.

Integration facts recorded in P0 (use these, do not re-discover):

* GUI state: implement the ``GuiStateSection`` protocol
  (``optiland_gui.services.gui_state``) with ``name = "materials"`` and
  register through ``connector.gui_state.register(self)`` in ``__init__``,
  as ``TolerancingService`` does. Undoable GUI-state edits run inside
  ``with connector.gui_state_edit(label):``.
* Optic edits as one undo step: ``old = connector._capture_optic_state()``,
  mutate ``connector._optic``, ``connector._optic.updater.update()``, then
  ``connector._undo_redo_manager.add_state(old)``,
  ``connector.set_modified(True)`` and
  ``connector.notify_change("optical", surface_indices=(...))``, inside
  ``with connector.change_transaction():`` (pattern of
  ``SurfaceService.set_surface_data``).
* Document changes: ``connector.document_state.changed`` (token) and
  ``.committed`` (change); ``connector.document_state.token`` is the
  generation used for latest-wins checks.
* Selection: ``SurfaceInteractionState`` (``panel_manager.surface_interaction``)
  with ``changed`` signal, ``selected_surfaces``, ``index_of(surface)`` and
  ``set_selected_indices(indices)``. The Lens Editor and Surface Inspector
  share it, so selection sync is through this object only.
* Background work: ``connector.calculation_jobs.submit(target,
  "module:function", OpticSnapshot.capture(optic), params, context=key)``,
  listen to ``jobs.finished``/``progress``, check ``jobs.is_current(request)``
  and the context key (pattern: ``OperandPreviews``). Cancel with
  ``jobs.cancel_target(target)``.
* Optimization variables: ``connector.add_optimization_variable(dict)``,
  ``get_optimization_variables()``, ``set_optimization_variable(i, dict)``,
  ``remove_optimization_variable(i)`` (each already one GUI-state undo step;
  nest them in one ``gui_state_edit`` for a single entry). Variable dicts:
  ``{"type": "index"|"abbe"|"material", "surface_number": k, ...}``;
  ``"material"`` takes ``"glass_selection": [names]``.
* Save/load: ``FileService.save`` writes ``data["gui"] =
  connector.gui_state.capture()``; ``load`` reads ``data.get("gui")``
  before the optic is restored (``file_service.py`` ``load``/``_restore_gui``).
"""

from __future__ import annotations

import logging
import math
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, Signal

from optiland_gui.services.glass_substitution import substitute_in_place
from optiland_gui.services.materials_model import (
    SUBSTITUTABLE_KINDS,
    Compensation,
    DesignGlassRow,
    GlassKind,
    GlassRef,
    Palette,
    PreviewRequest,
    RowFlag,
    _scalar,
)

if TYPE_CHECKING:
    from optiland_gui.services.materials_model import (
        FinderRequest,
        VaryMode,
    )

logger = logging.getLogger(__name__)

#: Palette used when the design uses no catalog glass.
DEFAULT_CATALOGS = ("schott",)
#: Optimization variable types that make a glass row VARIABLE.
GLASS_VARIABLE_TYPES = frozenset({"index", "abbe", "material"})
#: Calculation-job target and handler of the pair/triplet finder.
FINDER_TARGET = "materials.finder"
FINDER_HANDLER = "optiland_gui.services.glass_finder:prepare_finder"


class MaterialsService(QObject):
    """State and actions of the Materials workspace.

    Also a ``GuiStateSection`` named ``"materials"`` holding the palette,
    compensation mode, strip visibility and last finder settings.

    Signals:
        rowsChanged: ``list[DesignGlassRow]`` after any document change.
        focusChanged: Focused surface index or None.
        paletteChanged: The new ``Palette``.
        candidateChanged: The candidate ``GlassRef`` or None.
        previewReady: A ``PreviewResult`` for the latest request.
        finderReady: ``list[FinderCandidate]``.
        busyChanged: Whether preview or finder work is pending.
        compensationChanged: The new ``Compensation`` (added by W2).
    """

    rowsChanged = Signal(list)
    focusChanged = Signal(object)
    paletteChanged = Signal(object)
    candidateChanged = Signal(object)
    previewReady = Signal(object)
    finderReady = Signal(list)
    busyChanged = Signal(bool)
    heavyChanged = Signal(bool, str)
    compensationChanged = Signal(object)

    name = "materials"
    schema = 1

    def __init__(self, connector: Any, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._connector = connector
        self._palette: Palette | None = None  # None: derive from the design
        self._compensation = Compensation.POWER_REFOCUS
        #: Power-preserving swaps exist (W5); the stored setting decides the mode.
        self._power_refocus_available = True
        self._previews: Any = None
        self._warming = False
        self._strip_visible: bool | None = None
        self._finder: dict = {}
        self._vary: dict[int, str] = {}
        self._finder_job: Any = None
        self._finder_connected = False
        #: Message of the last failed finder run ("" when none).
        self.finder_error = ""
        self._focus: int | None = None
        self._candidate: GlassRef | None = None
        self._table: Any = None
        self._ambiguous: dict[str, int] | None = None
        self._interaction: Any = None
        self._syncing = False
        self._rows: list[DesignGlassRow] | None = None
        #: Label of the last optic edit made by :meth:`apply`.
        self.last_apply_label = ""
        document = getattr(connector, "document_state", None)
        if document is not None:
            document.committed.connect(self._on_document_committed)
        registry = getattr(connector, "gui_state", None)
        if registry is not None:
            registry.register(self)

    # -- glass table ----------------------------------------------------

    def table(self) -> Any:
        """Return the cached ``GlassTable`` (loaded on first use, ~45 ms)."""
        if self._table is None:
            from optiland.materials import GlassTable

            self._table = GlassTable.load()
        return self._table

    def refresh_table(self) -> None:
        """Drop the cached table so new user glasses show up."""
        self._table = None
        self._ambiguous = None
        self._invalidate()

    def _catalog_counts(self) -> dict[str, int]:
        """Return the number of catalogs each lower-cased glass name is in."""
        if self._ambiguous is None:
            frame = self.table().frame
            names = frame["name"].str.lower()
            self._ambiguous = frame.groupby(names)["catalog"].nunique().to_dict()
        return self._ambiguous

    # -- selection sync -------------------------------------------------

    def attach_surface_interaction(self, state: Any) -> None:
        """Share the surface selection with the Lens Editor and Inspector.

        Args:
            state: The ``SurfaceInteractionState`` of the panel manager.
        """
        if self._interaction is not None:
            self._interaction.changed.disconnect(self._on_selection_changed)
        self._interaction = state
        if state is not None:
            state.changed.connect(self._on_selection_changed)

    def _on_selection_changed(self) -> None:
        if self._syncing or self._interaction is None:
            return
        state = self._interaction
        index = None
        if state.selected_surfaces:
            index = state.index_of(state.selected_surfaces[0])
            index = index if index >= 0 else None
        if index != self._focus:
            self._set_focus(index)

    def _set_focus(self, surface: int | None) -> None:
        self._focus = surface
        self.focusChanged.emit(surface)

    # -- GuiStateSection ------------------------------------------------

    def capture(self) -> dict:
        """Return the section's JSON-serializable state."""
        return {
            "palette": self._palette.to_dict() if self._palette else None,
            "compensation": self._compensation.value,
            "strip_visible": self._strip_visible,
            "finder": dict(self._finder),
            "vary": {str(k): v for k, v in sorted(self._vary.items())},
        }

    def restore(self, data: dict | None) -> None:
        """Restore a captured state; None resets to defaults."""
        data = data or {}
        palette = data.get("palette")
        self._palette = Palette.from_dict(palette) if palette else None
        try:
            self._compensation = Compensation(
                data.get("compensation", Compensation.POWER_REFOCUS.value)
            )
        except ValueError:
            self._compensation = Compensation.POWER_REFOCUS
        strip = data.get("strip_visible")
        self._strip_visible = None if strip is None else bool(strip)
        self._finder = dict(data.get("finder") or {})
        self._vary = {int(k): str(v) for k, v in (data.get("vary") or {}).items()}
        self._invalidate()
        self.paletteChanged.emit(self.palette())
        self.compensationChanged.emit(self._compensation)
        self.busyChanged.emit(False)

    def remap_surfaces(self, mapping: dict[int, int | None]) -> list[str]:
        """Follow inserted/deleted surfaces; return human-readable removals."""
        removed = 0
        vary: dict[int, str] = {}
        for surface, mode in self._vary.items():
            new = mapping.get(surface, surface)
            if new is None:
                removed += 1
            else:
                vary[new] = mode
        self._vary = vary
        surfaces = self._finder.get("surfaces")
        if surfaces:
            kept = [
                mapping.get(s, s) for s in surfaces if mapping.get(s, s) is not None
            ]
            self._finder = {**self._finder, "surfaces": kept}
        self._invalidate()
        if self._focus is not None:
            new_focus = mapping.get(self._focus, self._focus)
            if new_focus != self._focus:
                self._set_focus(new_focus)
                if new_focus is None:
                    self.set_candidate(None)
        if not removed:
            return []
        return [f"{removed} glass variable{'s' if removed != 1 else ''}"]

    # -- queries --------------------------------------------------------

    def _optic(self) -> Any:
        return self._connector.get_optic()

    def _invalidate(self) -> None:
        self._rows = None

    def rows(self) -> list[DesignGlassRow]:
        """Return the design glass rows of the active configuration.

        Every surface except the object and image surface is listed. Mirrors,
        air and ideal indices are listed too (the table mutes them). The GUI
        document exposes no multi-configuration API on this branch, so
        ``CONFIG_VARIES`` is never set.
        """
        if self._rows is None:
            self._rows = self._build_rows()
        return list(self._rows)

    def _build_rows(self) -> list[DesignGlassRow]:
        optic = self._optic()
        surfaces = list(optic.surfaces)
        if len(surfaces) < 3:
            return []
        wavelengths = [float(w) for w in optic.wavelengths.get_wavelengths()]
        primary = float(optic.wavelengths.primary_wavelength.value)
        band = (min(wavelengths), max(wavelengths)) if wavelengths else None
        variables = self._variable_surfaces()
        locked = self._locked_surfaces(optic)
        rows: list[DesignGlassRow] = []
        for k in range(1, len(surfaces) - 1):
            surface = surfaces[k]
            ref = GlassRef.from_material(
                surface.material_post,
                reflective=self._is_mirror(surface),
            )
            flags = RowFlag.NONE
            element = power = None
            if ref.kind in SUBSTITUTABLE_KINDS:
                element = (k, k + 1)
                power = self._element_power(surfaces, k, primary)
                if {k, k + 1} & locked:
                    flags |= RowFlag.SOLVE_LOCKED
            if ref.kind in (GlassKind.CATALOG, GlassKind.USER):
                if ref.nd is None:
                    flags |= RowFlag.NO_ND
                flags |= self._table_flags(surface.material_post, ref, band)
            vary = self._vary.get(k, "off")
            if k in variables or vary != "off":
                flags |= RowFlag.VARIABLE
            rows.append(DesignGlassRow(k, element, ref, power, flags, vary))  # type: ignore[arg-type]
        return rows

    def _table_flags(
        self, material: Any, ref: GlassRef, band: tuple[float, float] | None
    ) -> RowFlag:
        """Flags that need the glass table: AMBIGUOUS and OUT_OF_RANGE."""
        flags = RowFlag.NONE
        bare = getattr(material, "_catalog", None) is None
        if bare and self._catalog_counts().get(ref.name.lower(), 0) > 1:
            flags |= RowFlag.AMBIGUOUS
        if band is not None and ref.catalog:
            try:
                entry = self.table().lookup(ref.name, ref.catalog)
            except Exception:
                return flags
            low = _scalar(entry.get("lambda_min"))
            high = _scalar(entry.get("lambda_max"))
            if (low is not None and low > band[0]) or (
                high is not None and high < band[1]
            ):
                flags |= RowFlag.OUT_OF_RANGE
        return flags

    def _variable_surfaces(self) -> set[int]:
        try:
            variables = self._connector.get_optimization_variables()
        except Exception:
            return set()
        return {
            int(v["surface_number"])
            for v in variables
            if v.get("type") in GLASS_VARIABLE_TYPES and "surface_number" in v
        }

    @staticmethod
    def _locked_surfaces(optic: Any) -> set[int]:
        """Surfaces whose radius a solve or pickup drives."""
        locked: set[int] = set()
        for solve in getattr(optic.solves, "solves", ()):
            if type(solve).__name__.endswith("CurvatureSolve"):
                locked.add(int(solve.surface_idx))
        for pickup in getattr(optic.pickups, "pickups", ()):
            if getattr(pickup, "attr_type", None) == "radius":
                locked.add(int(pickup.target_surface_idx))
        return locked

    @staticmethod
    def _is_mirror(surface: Any) -> bool:
        """Return whether a surface reflects (interaction model, else attribute)."""
        model = getattr(surface, "interaction_model", None)
        return bool(
            getattr(model, "is_reflective", False)
            or getattr(surface, "is_reflective", False)
        )

    @staticmethod
    def _element_power(surfaces: list, k: int, wavelength: float) -> float | None:
        """Thin-lens power (1/mm) ``(n - 1)(c1 - c2)`` of the glass of surface k.

        ``n`` is the index of the glass after surface ``k`` at the given
        wavelength and ``c1``, ``c2`` are the curvatures of surfaces ``k`` and
        ``k + 1``; neighbouring glass of a cemented group is ignored.
        """
        if k + 1 >= len(surfaces):
            return None
        n = _scalar(surfaces[k].material_post.n(wavelength))
        if n is None:
            return None
        curvatures = []
        for j in (k, k + 1):
            radius = _scalar(getattr(surfaces[j].geometry, "radius", math.inf))
            curvatures.append(0.0 if radius is None or radius == 0.0 else 1.0 / radius)
        return (n - 1.0) * (curvatures[0] - curvatures[1])

    def focused_surface(self) -> int | None:
        """Return the focused surface index, or None."""
        return self._focus

    def candidate(self) -> GlassRef | None:
        """Return the candidate glass, or None."""
        return self._candidate

    def palette(self) -> Palette:
        """Return the current palette (derived from the design if never set)."""
        if self._palette is not None:
            return self._palette
        catalogs: list[str] = []
        for row in self.rows():
            ref = row.ref
            is_catalog = ref.kind in (GlassKind.CATALOG, GlassKind.USER)
            if is_catalog and ref.catalog and ref.catalog not in catalogs:
                catalogs.append(ref.catalog)
        return Palette(catalogs=tuple(catalogs) or DEFAULT_CATALOGS)

    def compensation(self) -> Compensation:
        """Return the stored compensation setting (what the user chose)."""
        return self._compensation

    def power_refocus_available(self) -> bool:
        """Return whether power-preserving swaps can be used yet."""
        return self._power_refocus_available

    def effective_compensation(self) -> Compensation:
        """Return the mode swaps actually use."""
        if self._power_refocus_available:
            return self._compensation
        return Compensation.RAW

    def strip_visible(self) -> bool | None:
        """Return the stored strip visibility, or None for the size default."""
        return self._strip_visible

    def set_strip_visible(self, visible: bool) -> None:
        """Remember whether the dispersion strip is shown (no undo step)."""
        self._strip_visible = bool(visible)

    def finder_settings(self) -> dict:
        """Return the last finder settings (stored for W6)."""
        return dict(self._finder)

    def set_finder_settings(self, settings: dict) -> None:
        """Remember the finder settings (no undo step)."""
        self._finder = dict(settings)

    def current_material(self, surface: int) -> Any:
        """Return the optic material after a surface, or None."""
        surfaces = list(self._optic().surfaces)
        return surfaces[surface].material_post if 0 <= surface < len(surfaces) else None

    def system_wavelengths(self) -> list[float]:
        """Return the system wavelengths in micrometres."""
        return [float(w) for w in self._optic().wavelengths.get_wavelengths()]

    # -- actions --------------------------------------------------------

    def focus_surface(self, surface: int | None) -> None:
        """Focus a surface (syncs the shared surface selection)."""
        if surface == self._focus:
            return
        self._set_focus(surface)
        if self._interaction is not None:
            self._syncing = True
            try:
                self._interaction.set_selected_indices(
                    [] if surface is None else [surface]
                )
            finally:
                self._syncing = False

    def set_candidate(self, ref: GlassRef | None) -> None:
        """Set the candidate glass and request its full preview.

        A preview is requested when a substitutable surface is focused; clearing
        the candidate cancels any preview.
        """
        if ref == self._candidate:
            return
        self._candidate = ref
        self.candidateChanged.emit(ref)
        focus = self._focus
        if ref is not None and focus is not None:
            self.request_preview([(focus, ref)], fidelity="full")
        else:
            self.clear_preview()

    def apply(
        self,
        swaps: list[tuple[int, GlassRef]],
        powers: list[tuple[int, float]] | None = None,
    ) -> None:
        """Apply substitutions to the design as one undo entry.

        The effective compensation decides whether element power is held and the
        image refocused (``POWER_REFOCUS``) or only the glass changes (``RAW``).

        Args:
            swaps: ``(surface, glass)`` pairs.
            powers: Target element powers keyed by first surface (finder);
                used only in ``POWER_REFOCUS`` mode.

        Raises:
            ValueError: If a surface cannot take a substitution.
        """
        if not swaps and not powers:
            return
        rows = {row.surface: row for row in self.rows()}
        parts = []
        for surface, ref in swaps:
            row = rows.get(surface)
            if row is None or not row.substitutable:
                raise ValueError(f"Surface {surface} cannot take a new glass.")
            ref.to_material()  # validates before anything is touched
            parts.append(f"S{surface} {row.ref.name} → {ref.name}")
        label = "Glass: " + ", ".join(parts or ["power"])
        mode = self.effective_compensation()
        connector = self._connector
        old = connector._capture_optic_state()
        with connector.change_transaction():
            optic = connector._optic
            try:
                substitute_in_place(optic, dict(swaps), mode, powers)
            except Exception:
                connector._restore_optic_state(old)
                raise
            connector._undo_redo_manager.add_state(old)
            connector.set_modified(True)
            surfaces = {s for s, _ in swaps} | {s for s, _ in (powers or ())}
            connector.notify_change("optical", surface_indices=tuple(sorted(surfaces)))
        self.last_apply_label = label
        logger.info(label)

    def set_palette(self, palette: Palette) -> None:
        """Replace the palette as one GUI-state undo step."""
        edit = getattr(self._connector, "gui_state_edit", None)
        with edit("Glass palette") if edit is not None else nullcontext():
            self._palette = palette
            self._sync_substitute_variables()
        self.paletteChanged.emit(palette)

    def set_compensation(self, mode: Compensation) -> None:
        """Choose power-preserving refocus or raw substitution."""
        mode = Compensation(mode)
        if mode is not self._compensation:
            self._compensation = mode
            self.compensationChanged.emit(mode)

    # -- previews -------------------------------------------------------

    def _preview_client(self) -> Any:
        """Return the latest-wins preview client, creating it on first use."""
        if self._previews is None:
            from optiland_gui.services.material_previews import MaterialPreviews

            client = MaterialPreviews(self._connector, self)
            client.resultReady.connect(self._on_preview_result)
            client.busyChanged.connect(self.busyChanged)
            client.heavyChanged.connect(self.heavyChanged)
            self._previews = client
        return self._previews

    @property
    def heavy(self) -> bool:
        """True when the last coarse preview was slower than 150 ms."""
        return self._previews is not None and self._previews.heavy

    @property
    def heavy_reason(self) -> str:
        """Why previews are throttled and dragging is off (empty if not heavy)."""
        return "" if self._previews is None else self._previews.heavy_reason

    def _on_preview_result(self, result: Any) -> None:
        if self._warming:
            self._warming = False
            return
        self.previewReady.emit(result)

    def request_preview(
        self,
        swaps: list[tuple[int, GlassRef]],
        *,
        fidelity: str = "coarse",
        powers: list[tuple[int, float]] | None = None,
    ) -> PreviewRequest | None:
        """Queue a latest-wins preview on the worker (never traces here).

        Args:
            swaps: ``(surface, glass)`` pairs; empty without ``powers`` cancels.
            fidelity: ``"coarse"`` (hover) or ``"full"`` (select).
            powers: Optional target element powers (finder).

        Returns:
            The request that was queued, or None when nothing was queued.
        """
        self._warming = False
        rows = {row.surface: row for row in self.rows()}
        usable = bool(swaps or powers) and all(
            s in rows and rows[s].substitutable for s, _ in swaps
        )
        if not usable:
            self.clear_preview()
            return None
        request = PreviewRequest(
            generation=0,
            config=0,
            swaps=tuple(swaps),
            powers=None if powers is None else tuple(powers),
            compensation=self.effective_compensation(),
            fidelity=fidelity,  # type: ignore[arg-type]
        )
        self._preview_client().request(request)
        return request

    def clear_preview(self) -> None:
        """Cancel pending previews and tell listeners to drop the last result."""
        if self._previews is not None:
            self._previews.cancel()
        self.previewReady.emit(None)

    def warm_up(self) -> None:
        """Start the worker with a throwaway no-op preview (hides cold start)."""
        row = next((r for r in self.rows() if r.substitutable), None)
        if row is None or (self._previews is not None and self._previews.busy):
            return
        self._preview_client().request(
            PreviewRequest(
                generation=0,
                config=0,
                swaps=((row.surface, row.ref),),
                compensation=Compensation.RAW,
            )
        )
        self._warming = True

    def run_finder(self, request: FinderRequest) -> None:
        """Start the pair/triplet finder in the calculation worker.

        ``finderReady`` carries the ranked candidates (an empty list when the
        run fails, is cancelled or goes stale); ``busyChanged`` brackets the
        run. A new run replaces a pending one. ``request.config`` is
        informational: the finder runs on the active configuration.

        Args:
            request: Elements, palette and ``top_k``.
        """
        from optiland_gui.services.job_records import OpticSnapshot

        jobs = self._connector.calculation_jobs
        if not self._finder_connected:
            jobs.finished.connect(self._on_job_finished)
            self._finder_connected = True
        self.finder_error = ""
        try:
            snapshot = OpticSnapshot.capture(self._optic())
            self._finder_job = jobs.submit(
                FINDER_TARGET, FINDER_HANDLER, snapshot, {"request": request}
            )
        except Exception as exc:
            self._finder_job = None
            self.finder_error = str(exc)
            self.finderReady.emit([])
            return
        self.busyChanged.emit(True)

    def _on_job_finished(self, result: Any) -> None:
        job = self._finder_job
        if job is None or result.request.job_id != job.job_id:
            return
        self._finder_job = None
        self.busyChanged.emit(False)
        candidates: list = []
        if result.status == "succeeded" and result.current:
            candidates = list(result.data["candidates"])
        elif result.status == "failed":
            self.finder_error = str(result.error)
        self.finderReady.emit(candidates)

    def set_vary(self, surface: int, mode: VaryMode) -> None:
        """Set a row's optimization mode as one undo step.

        ``off`` removes the surface's glass variables. ``model`` replaces the
        glass by ``AbbeMaterial(nd, Vd, model="buchdahl")`` with the same
        nd/Vd and adds ``index`` and ``abbe`` variables. ``substitute`` adds a
        ``material`` variable whose ``glass_selection`` is the palette's glass
        names. The Optimization workspace shows the same variables.

        Args:
            surface: Surface number of the glass row.
            mode: ``"off"``, ``"model"`` or ``"substitute"``.

        Raises:
            ValueError: For an unknown mode, a surface without a substitutable
                glass, or a model request without nd/Vd.
        """
        if mode not in ("off", "model", "substitute"):
            raise ValueError(f"Unknown vary mode {mode!r}.")
        row = next((r for r in self.rows() if r.surface == surface), None)
        if row is None or not row.substitutable:
            raise ValueError(f"Surface {surface} has no glass to vary.")
        if mode == "model" and (row.ref.nd is None or row.ref.vd is None):
            raise ValueError("A model glass needs nd and Vd.")
        names: list[str] = []
        if mode == "substitute":
            names = self.palette_glass_names()
            if not names:
                raise ValueError("The palette has no glasses with nd and Vd.")
        connector = self._connector
        old = connector._capture_optic_state()
        try:
            with connector.gui_state_edit(f"Vary S{surface}: {mode}"):
                for index in reversed(self._glass_variable_indices(surface)):
                    connector.remove_optimization_variable(index)
                if mode == "model":
                    if row.ref.kind is not GlassKind.MODEL:
                        model_ref = GlassRef(
                            GlassKind.MODEL, "Model", None, row.ref.nd, row.ref.vd
                        )
                        with connector.change_transaction():
                            optic = connector._optic
                            optic.updater.set_material(model_ref.to_material(), surface)
                            optic.updater.update()
                            connector.set_modified(True)
                            connector.notify_change(
                                "optical", surface_indices=(surface,)
                            )
                    for kind in ("index", "abbe"):
                        connector.add_optimization_variable(
                            {"type": kind, "surface_number": surface}
                        )
                elif mode == "substitute":
                    connector.add_optimization_variable(
                        {
                            "type": "material",
                            "surface_number": surface,
                            "glass_selection": names,
                        }
                    )
                self._vary[surface] = mode
        except Exception:
            connector._restore_optic_state(old)
            raise
        self._invalidate()
        self.rowsChanged.emit(self.rows())

    def palette_glass_names(self) -> list[str]:
        """Return the sorted unique names of palette glasses with nd and Vd."""
        palette = self.palette()
        frame = self.table().frame
        names = {
            str(n)
            for n, c, nd, vd in zip(
                frame["name"], frame["catalog"], frame["nd"], frame["vd"], strict=True
            )
            if nd == nd and vd == vd and palette.contains(str(n), str(c))
        }
        return sorted(names)

    def _glass_variable_indices(self, surface: int) -> list[int]:
        return [
            i
            for i, v in enumerate(self._connector.get_optimization_variables())
            if v.get("type") in GLASS_VARIABLE_TYPES
            and v.get("surface_number") == surface
        ]

    def _sync_substitute_variables(self) -> None:
        """Point every substitute variable at the current palette's glasses."""
        if not any(m == "substitute" for m in self._vary.values()):
            return
        names = self.palette_glass_names()
        for i, v in enumerate(self._connector.get_optimization_variables()):
            if v.get("type") == "material" and v.get("glass_selection") != names:
                self._connector.set_optimization_variable(
                    i, {**v, "glass_selection": list(names)}
                )

    def make_real(self, surface: int) -> list[GlassRef]:
        """Return the nearest palette glasses to a model glass.

        Args:
            surface: Surface number of a model-glass row.

        Returns:
            Up to 8 glasses by weighted (nd, Vd, dPgF) distance, nearest first.

        Raises:
            ValueError: If the row is not a model glass with nd and Vd.
        """
        from optiland_gui.services.glass_finder import nearest_real

        row = next((r for r in self.rows() if r.surface == surface), None)
        if (
            row is None
            or row.ref.kind is not GlassKind.MODEL
            or row.ref.nd is None
            or row.ref.vd is None
        ):
            raise ValueError(f"Surface {surface} is not a model glass.")
        return nearest_real(
            row.ref.nd, row.ref.vd, row.ref.dpgf, self.palette(), self.table(), k=8
        )

    def shutdown(self) -> None:
        """Cancel pending work and detach from selection."""
        if self._previews is not None:
            self._previews.cancel()
        self.attach_surface_interaction(None)
        self.busyChanged.emit(False)

    # -- document -------------------------------------------------------

    def _on_document_committed(self, _change: Any) -> None:
        self._invalidate()
        try:
            count = len(self._optic().surfaces)
        except Exception:
            return
        if self._focus is not None and self._focus >= count:
            self._set_focus(None)
        self.rowsChanged.emit(self.rows())
