"""Host of the Materials workspace: map, toolbar, design table, card, strip.

:class:`MaterialsPanel` owns the :class:`MaterialsService` consumers. It builds
the widgets that the panel manager puts into the four workspace docks
(:meth:`dock_widgets`) and creates the glass map lazily on the first
activation of the workspace. The map is the WebGL view when available and the
matplotlib fallback otherwise.
"""

from __future__ import annotations

import logging
import os
from dataclasses import replace
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QStackedLayout,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.glass_map_scene import build_scene
from optiland_gui.services.materials_model import (
    Compensation,
    GlassKind,
    GlassRef,
    RowFlag,
)
from optiland_gui.widgets.design_glass_table import DesignGlassTable
from optiland_gui.widgets.dispersion_strip import DispersionStrip
from optiland_gui.widgets.finder_section import FinderSection, MakeRealBox
from optiland_gui.widgets.glass_card import GlassCard
from optiland_gui.widgets.glass_map_fallback import GlassMapFallback

if TYPE_CHECKING:
    from optiland_gui.services.materials_service import MaterialsService

logger = logging.getLogger(__name__)

#: Window height below which the dispersion strip starts collapsed.
STRIP_MIN_WINDOW_HEIGHT = 800
_THEMES = {
    "dark": {
        "bg": "#1E1F22",
        "fg": "#D8DCE0",
        "muted": "#6F7780",
        "grid": "#33373C",
        "accent": "#3EA6F2",
        "model": "#2BB3A3",
        "user": "#9B7FD1",
        "marker": "#F0F0F0",
        "card": "#2A2D31",
    },
    "light": {
        "bg": "#FFFFFF",
        "fg": "#24292E",
        "muted": "#9AA3AB",
        "grid": "#E3E7EB",
        "accent": "#0A78C2",
        "model": "#1B8F82",
        "user": "#7A5BB8",
        "marker": "#202020",
        "card": "#F4F6F8",
    },
}


class PalettePopover(QFrame):
    """A popup checklist of catalogs.

    Signals:
        catalogsChanged: The checked catalogs, palette order first.
    """

    catalogsChanged = Signal(tuple)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setObjectName("PalettePopover")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.list = QListWidget(self)
        self.list.setMinimumWidth(220)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.list)
        self._updating = False
        self.list.itemChanged.connect(self._changed)

    def populate(self, counts: dict[str, int], chosen: tuple[str, ...]) -> None:
        """Fill the list with ``{catalog: glasses}``, palette catalogs first."""
        self._updating = True
        try:
            self.list.clear()
            ordered = [c for c in chosen if c in counts] + sorted(
                c for c in counts if c not in chosen
            )
            for catalog in ordered:
                item = QListWidgetItem(f"{catalog} ({counts[catalog]})")
                item.setData(Qt.ItemDataRole.UserRole, catalog)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    Qt.CheckState.Checked
                    if catalog in chosen
                    else Qt.CheckState.Unchecked
                )
                self.list.addItem(item)
        finally:
            self._updating = False

    def checked(self) -> tuple[str, ...]:
        """Return the checked catalog keys in list order."""
        return tuple(
            self.list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.list.count())
            if self.list.item(i).checkState() == Qt.CheckState.Checked
        )

    def _changed(self, _item) -> None:
        if not self._updating:
            self.catalogsChanged.emit(self.checked())


class MapHost(QWidget):
    """Toolbar plus the map stack (skeleton, then the map)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("GlassMapHost")
        self.nd_button = QToolButton(self)
        self.nd_button.setText("nd–Vd")
        self.pgf_button = QToolButton(self)
        self.pgf_button.setText("PgF–Vd")
        self.projection_group = QButtonGroup(self)
        for button in (self.nd_button, self.pgf_button):
            button.setCheckable(True)
            self.projection_group.addButton(button)
        self.nd_button.setChecked(True)
        self.comp_button = QToolButton(self)
        self.comp_button.setCheckable(True)
        self.palette_button = QToolButton(self)
        self.palette_button.setObjectName("PaletteButton")
        self.library_button = QToolButton(self)
        self.library_button.setText("Library")
        self.library_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.library_menu = QMenu(self.library_button)
        self.import_action = self.library_menu.addAction("Import\u2026")
        self.embedded_action = self.library_menu.addAction("Add embedded to library")
        self.library_button.setMenu(self.library_menu)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Search glass  ( / )")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumWidth(80)
        grid = QGridLayout()
        grid.setContentsMargins(4, 4, 4, 0)
        row1 = QHBoxLayout()
        row1.addWidget(self.nd_button)
        row1.addWidget(self.pgf_button)
        row1.addStretch(1)
        row1.addWidget(self.comp_button)
        row2 = QHBoxLayout()
        row2.addWidget(self.palette_button)
        row2.addWidget(self.library_button)
        row2.addWidget(self.search, 1)
        grid.addLayout(row1, 0, 0)
        grid.addLayout(row2, 1, 0)
        self.skeleton = QLabel("Loading glass map…", self)
        self.skeleton.setObjectName("GlassMapSkeleton")
        self.skeleton.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.stack_host = QWidget(self)
        self.stack = QStackedLayout(self.stack_host)
        self.stack.addWidget(self.skeleton)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(grid)
        layout.addWidget(self.stack_host, 1)


class MaterialsPanel(QObject):
    """Controller of the Materials workspace widgets.

    Signals:
        pickerRequested: Surface index (-1 for none) to open the glass picker
            for. The orchestrator connects the smart picker to it.
    """

    pickerRequested = Signal(int)
    optimizeRequested = Signal()

    def __init__(
        self,
        connector,
        service: MaterialsService,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.connector = connector
        self.service = service
        self.projection = "nd_vd"
        self.map_surface = None
        self._activated = False
        self._drag_pending = False
        self._scene: dict = {}
        self._theme = "dark"
        self.last_message = ""

        self.map_host = MapHost()
        self.design_table = DesignGlassTable(service)
        self.card = GlassCard(service)
        self.strip = DispersionStrip(service)
        self.finder = FinderSection(service)
        self.make_real = MakeRealBox(service)
        self.finder.optimizeRequested.connect(self.optimizeRequested)
        self.card.partnersRequested.connect(self.finder.find_partners)
        self.card_dock_widget = QWidget()
        self.card_dock_widget.setObjectName("MaterialsCardColumn")
        column = QVBoxLayout(self.card_dock_widget)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.card)
        column.addWidget(self.make_real)
        column.addWidget(self.finder)
        column.addStretch(1)

        self.popover = PalettePopover(self.map_host)
        host = self.map_host
        host.nd_button.toggled.connect(self._on_projection)
        host.pgf_button.toggled.connect(self._on_projection)
        host.comp_button.toggled.connect(self._on_compensation_toggled)
        host.palette_button.clicked.connect(self._show_popover)
        host.search.textChanged.connect(self._on_search)
        self.popover.catalogsChanged.connect(self._on_catalogs)
        shortcut = QShortcut(QKeySequence("/"), host)
        shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        shortcut.activated.connect(self._focus_search)
        self._shortcut = shortcut
        self._shortcuts: list = []

        service.paletteChanged.connect(self._on_palette_changed)
        service.rowsChanged.connect(self._on_rows_changed)
        service.focusChanged.connect(self._on_focus_changed)
        service.compensationChanged.connect(self._sync_compensation)
        service.heavyChanged.connect(self._update_drag)
        service.focusChanged.connect(self._update_drag)
        service.candidateChanged.connect(self._on_candidate_changed)
        for key, handler in (
            ("Escape", self._revert_drag),
            ("Return", self._apply_drag),
        ):
            keys = QShortcut(QKeySequence(key), host)
            keys.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            keys.activated.connect(handler)
            self._shortcuts.append(keys)
        self.design_table.pickerRequested.connect(self.open_picker)
        self.design_table.badgeClicked.connect(self._on_badge_clicked)
        self.map_host.import_action.triggered.connect(self.open_import_dialog)
        self.map_host.embedded_action.triggered.connect(self._add_embedded)
        self.map_host.library_menu.aboutToShow.connect(self._update_library_menu)
        self._picker = None
        self._picker_surface: int | None = None
        self._sync_compensation()
        self._update_palette_button()

    # -- docks ----------------------------------------------------------

    def dock_widgets(self) -> dict[str, QWidget]:
        """Return the widget of each workspace dock, keyed by dock key."""
        return {
            "materials_design": self.design_table,
            "materials_map": self.map_host,
            "materials_card": self.card_dock_widget,
            "materials_strip": self.strip,
        }

    def open_picker(self, surface: int = -1) -> None:
        """Open the shared glass picker for a surface.

        Emits :attr:`pickerRequested` first, so a host may react as well.

        Args:
            surface: Surface index, or -1 to use the focused surface.
        """
        self.pickerRequested.emit(surface)
        self._open_shared_picker(surface)

    def _shared_picker(self):
        if self._picker is None:
            from optiland_gui.widgets.glass_picker import make_shared_picker

            self._picker = make_shared_picker(self.map_host)
            self._picker.glassApplied.connect(self._on_picker_applied)
            self._picker.set_preview_callback(self._on_picker_preview)
            self.service.previewReady.connect(self._on_preview_for_picker)
        return self._picker

    def _open_shared_picker(self, surface: int, query: str = "", name: str = ""):
        service = self.service
        if surface < 0:
            surface = service.focused_surface() if service.focused_surface() else -1
        row = next((r for r in service.rows() if r.surface == surface), None)
        if row is None or not row.substitutable:
            self.last_message = "Select a glass surface to open the picker."
            self.card.message.setText(self.last_message)
            return None
        try:
            picker = self._shared_picker()
        except ImportError:  # pragma: no cover - picker always ships
            return None
        service.focus_surface(surface)
        picker.set_palette(service.palette())
        picker.set_system_band(self._band())
        self._picker_surface = surface
        picker.open_for(
            surface,
            row.ref,
            self.design_table,
            ambiguous=bool(row.flags & RowFlag.AMBIGUOUS),
            query=query,
        )
        if name:
            picker.filter_name(name)
        return picker

    def _on_picker_preview(self, swaps: tuple, fidelity: str) -> None:
        """Forward the picker's hover/arrow-key preview to the worker."""
        self.service.request_preview(list(swaps), fidelity=fidelity)

    def _on_preview_for_picker(self, result) -> None:
        if result is not None and self._picker is not None:
            self._picker.receive_preview(result)

    def _band(self):
        wavelengths = self.service.system_wavelengths()
        return (min(wavelengths), max(wavelengths)) if wavelengths else None

    def _on_picker_applied(self, ref) -> None:
        surface = self._picker_surface
        if surface is None:
            return
        self.service.set_candidate(ref)
        try:
            self.service.apply([(surface, ref)])
        except (NotImplementedError, ValueError) as exc:
            self.last_message = str(exc)
            self.card.message.setText(str(exc))

    def _on_badge_clicked(self, surface: int, name: str, badge: str) -> None:
        if badge == "ambiguous":
            self._open_shared_picker(surface, name=name)

    # -- library --------------------------------------------------------

    def open_import_dialog(self) -> None:
        """Open the glass import dialog; new catalogs refresh the map."""
        from optiland_gui.widgets.glass_import_dialog import GlassImportDialog

        dialog = GlassImportDialog(self.map_host)
        dialog.catalogChanged.connect(self._on_catalog_changed)
        dialog.open()
        self._import_dialog = dialog

    def _on_catalog_changed(self, _catalog: str) -> None:
        self.service.refresh_table()
        self._update_palette_button()
        self._push_scene()

    def _file_service(self):
        return getattr(self.connector, "_file_service", None)

    def _update_library_menu(self) -> None:
        files = self._file_service()
        self.map_host.embedded_action.setEnabled(
            bool(getattr(files, "pending_embedded", None))
        )

    def _add_embedded(self) -> None:
        files = self._file_service()
        if files is not None:
            files.add_embedded_to_library()

    def strip_should_show(self, window_height: int) -> bool:
        """Return whether the dispersion strip dock shows at a window height.

        An explicit stored choice wins; otherwise the strip is collapsed below
        ``STRIP_MIN_WINDOW_HEIGHT``.
        """
        stored = self.service.strip_visible()
        return (
            stored if stored is not None else window_height >= STRIP_MIN_WINDOW_HEIGHT
        )

    def activate(self) -> None:
        """Called when the workspace opens; builds the map on first call."""
        if self._activated:
            return
        self._activated = True
        QTimer.singleShot(0, self._create_map)
        QTimer.singleShot(0, self.service.warm_up)

    def set_theme(self, name: str) -> None:
        """Re-theme the map and the strip (no reload)."""
        self._theme = "light" if name == "light" else "dark"
        self.strip.set_theme(self._theme)
        if self.map_surface is not None:
            self.map_surface.set_theme(self.theme_tokens())

    def theme_tokens(self) -> dict:
        """Return the map theme tokens of the current theme."""
        return dict(_THEMES[self._theme])

    # -- map ------------------------------------------------------------

    def _make_surface(self):
        notice = ""
        if os.environ.get("OPTILAND_GUI_NO_WEBENGINE"):
            notice = (
                "WebGL map disabled (OPTILAND_GUI_NO_WEBENGINE); using the basic map."
            )
        else:
            try:
                from PySide6 import QtWebEngineWidgets  # noqa: F401

                from optiland_gui.widgets.glass_map_view import GlassMapView

                view = GlassMapView(autoload=False)
                return view
            except Exception as exc:
                missing = getattr(exc, "name", None) or type(exc).__name__
                notice = (
                    f"WebGL map unavailable (missing {missing}); using the basic map."
                )
        return GlassMapFallback(notice=notice)

    def _create_map(self) -> None:
        if self.map_surface is not None:
            return
        self._install(self._make_surface())
        load = getattr(self.map_surface, "load", None)
        if callable(load) and not getattr(self.map_surface, "is_ready", True):
            load()

    def _install(self, surface) -> None:
        old = self.map_surface
        if old is not None:
            if isinstance(old, QWidget):
                self.map_host.stack.removeWidget(old)
            old.deleteLater()
        self.map_surface = surface
        if isinstance(surface, QWidget):
            self.map_host.stack.addWidget(surface)
            self.map_host.stack.setCurrentWidget(surface)
        surface.fallbackRequested.connect(self._swap_to_fallback)
        surface.clicked.connect(self._on_clicked)
        surface.activated.connect(self._on_activated)
        surface.hovered.connect(self._on_hovered)
        surface.markerDragged.connect(self._on_marker_dragged)
        surface.markerReleased.connect(self._on_marker_released)
        surface.set_theme(self.theme_tokens())
        self._push_scene()

    def _swap_to_fallback(self, reason: str) -> None:
        logger.info("Glass map falls back to matplotlib: %s", reason)
        self._install(
            GlassMapFallback(
                notice=f"WebGL map unavailable ({reason}); using the basic map."
            )
        )

    def _push_scene(self) -> None:
        if self.map_surface is None:
            return
        service = self.service
        self._scene = build_scene(
            service.table().frame,
            service.palette(),
            service.rows(),
            self.projection,
            service.focused_surface(),
        )
        self.map_surface.set_scene(self._scene)
        self._update_drag()
        self._on_search(self.map_host.search.text())

    # -- slots ----------------------------------------------------------

    def _on_projection(self, checked: bool) -> None:
        if not checked:
            return
        projection = "nd_vd" if self.map_host.nd_button.isChecked() else "pgf_vd"
        if projection != self.projection:
            self.projection = projection
            self._push_scene()

    def _on_rows_changed(self, _rows) -> None:
        self._update_palette_button()
        self._push_scene()

    def _on_palette_changed(self, _palette) -> None:
        self._update_palette_button()
        self._push_scene()

    def _on_focus_changed(self, surface) -> None:
        if self.map_surface is None or not self._scene:
            return
        markers = [
            {**m, "focused": m["surface"] == surface}
            for m in self._scene.get("markers", [])
        ]
        self._scene["markers"] = markers
        self.map_surface.set_design_markers(markers)

    # -- hover and drag -------------------------------------------------

    def _focused_row(self):
        focus = self.service.focused_surface()
        return next((r for r in self.service.rows() if r.surface == focus), None)

    def _update_drag(self, *_args) -> None:
        """Enable marker dragging only where a live preview can follow it."""
        if self.map_surface is None:
            return
        row = self._focused_row()
        reason = ""
        if self.service.heavy:
            reason = f"Dragging is off: {self.service.heavy_reason}."
        elif self.projection != "nd_vd":
            reason = "Dragging works in the nd-Vd projection only."
        elif row is None or not row.substitutable:
            reason = "Select a glass surface to drag its marker."
        elif row.flags & RowFlag.SOLVE_LOCKED:
            reason = "Dragging is off: a solve or pickup controls this surface."
        self.map_surface.set_drag_enabled(not reason, reason)

    def _on_hovered(self, key) -> None:
        row = self._focused_row()
        if row is None or not row.substitutable or self._drag_pending:
            return
        candidate = self.service.candidate()
        if key:
            ref = self._ref_of_key(key)
            if ref is not None:
                self.service.request_preview([(row.surface, ref)], fidelity="coarse")
        elif candidate is not None:
            self.service.request_preview([(row.surface, candidate)], fidelity="full")
        else:
            self.service.clear_preview()

    def _on_marker_dragged(self, surface: int, nd: float, vd: float) -> None:
        if self.projection != "nd_vd":
            return
        ref = GlassRef(GlassKind.MODEL, "Model", None, nd=nd, vd=vd)
        self.service.request_preview([(surface, ref)], fidelity="coarse")

    def _nearest_palette_glass(self, nd: float, vd: float) -> GlassRef | None:
        """Return the palette glass closest to ``(nd, vd)`` on the map."""
        points = [p for p in self._scene.get("points", []) if p.get("in_palette")]
        if not points:
            return None
        vds = [p["x"] for p in points]
        nds = [p["y"] for p in points]
        span_v = (max(vds) - min(vds)) or 1.0
        span_n = (max(nds) - min(nds)) or 1.0
        best = min(
            points,
            key=lambda p: ((p["x"] - vd) / span_v) ** 2 + ((p["y"] - nd) / span_n) ** 2,
        )
        return self._ref_of_key(best["key"])

    def _on_marker_released(self, surface: int, nd: float, vd: float) -> None:
        ref = self._nearest_palette_glass(nd, vd)
        if ref is None:
            return
        self.service.focus_surface(surface)
        self._drag_pending = True
        self.service.set_candidate(ref)  # full preview; nothing is applied yet
        self._on_focus_changed(surface)  # snap the marker back to the design

    def _on_candidate_changed(self, ref) -> None:
        if ref is None:
            self._drag_pending = False

    def _revert_drag(self) -> None:
        if self._drag_pending or self.service.candidate() is not None:
            self._drag_pending = False
            self.service.set_candidate(None)
            self._on_focus_changed(self.service.focused_surface())

    def _apply_drag(self) -> None:
        focus, ref = self.service.focused_surface(), self.service.candidate()
        if not self._drag_pending or focus is None or ref is None:
            return
        self._drag_pending = False
        try:
            self.service.apply([(focus, ref)])
        except ValueError as exc:
            self.last_message = str(exc)
            self.card.message.setText(str(exc))

    def _on_clicked(self, key: str) -> None:
        ref = self._ref_of_key(key)
        if ref is not None:
            self.service.set_candidate(ref)

    def _on_activated(self, key: str) -> None:
        self._on_clicked(key)
        focus = self.service.focused_surface()
        ref = self.service.candidate()
        if focus is None or ref is None:
            return
        try:
            self.service.apply([(focus, ref)])
        except (NotImplementedError, ValueError) as exc:
            self.last_message = str(exc)
            self.card.message.setText(str(exc))

    def _ref_of_key(self, key: str) -> GlassRef | None:
        catalog, _, name = key.partition("/")
        try:
            entry = self.service.table().lookup(name, catalog or None)
        except ValueError:
            return None
        provenance = str(entry.get("provenance_nd") or "")
        kind = GlassKind.USER if provenance == "user" else GlassKind.CATALOG

        def num(column):
            value = entry.get(column)
            return None if value != value else float(value)

        return GlassRef(
            kind, name, str(entry["catalog"]), num("nd"), num("vd"), num("dpgf")
        )

    def _on_search(self, text: str) -> None:
        if self.map_surface is None:
            return
        needle = text.strip().lower()
        keys = (
            [
                p["key"]
                for p in self._scene.get("points", [])
                if needle in p["name"].lower()
            ]
            if needle
            else []
        )
        self.map_surface.highlight(keys[:50])

    def _focus_search(self) -> None:
        self.map_host.search.setFocus()
        self.map_host.search.selectAll()

    # -- palette and compensation --------------------------------------

    def _palette_counts(self) -> dict[str, int]:
        return self.service.table().frame["catalog"].value_counts().to_dict()

    def _update_palette_button(self) -> None:
        palette = self.service.palette()
        counts = self._palette_counts()
        total = sum(counts.get(c, 0) for c in palette.catalogs)
        n = len(palette.catalogs)
        self.map_host.palette_button.setText(
            f"Palette: {n} catalog{'s' if n != 1 else ''} · {total} glasses"
        )

    def _show_popover(self) -> None:
        button = self.map_host.palette_button
        self.popover.populate(self._palette_counts(), self.service.palette().catalogs)
        self.popover.adjustSize()
        self.popover.move(button.mapToGlobal(button.rect().bottomLeft()))
        self.popover.show()

    def _on_catalogs(self, catalogs: tuple) -> None:
        self.service.set_palette(replace(self.service.palette(), catalogs=catalogs))

    def _on_compensation_toggled(self, checked: bool) -> None:
        self.service.set_compensation(
            Compensation.POWER_REFOCUS if checked else Compensation.RAW
        )

    def _sync_compensation(self, *_args) -> None:
        service = self.service
        available = service.power_refocus_available()
        keep = available and service.compensation() is Compensation.POWER_REFOCUS
        button = self.map_host.comp_button
        button.blockSignals(True)
        button.setChecked(keep)
        button.blockSignals(False)
        button.setEnabled(available)
        button.setText("Keep power" if keep else "Raw swap")
        if not available:
            button.setToolTip("Power-preserving swap is unavailable")
        else:
            button.setToolTip(
                "Substitutions keep element power and refocus."
                if keep
                else "Substitutions change only the glass."
            )

    def shutdown(self) -> None:
        """Stop the service."""
        self.service.shutdown()
