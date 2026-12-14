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
    QStackedLayout,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.glass_map_scene import build_scene
from optiland_gui.services.materials_model import Compensation, GlassKind, GlassRef
from optiland_gui.widgets.design_glass_table import DesignGlassTable
from optiland_gui.widgets.dispersion_strip import DispersionStrip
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
        self._scene: dict = {}
        self._theme = "dark"
        self.last_message = ""

        self.map_host = MapHost()
        self.design_table = DesignGlassTable(service)
        self.card = GlassCard(service)
        self.strip = DispersionStrip(service)
        self.finder_placeholder = QLabel("Pair/triplet finder: coming soon.", self.card)
        self.finder_placeholder.setObjectName("MaterialsNote")
        self.card_dock_widget = QWidget()
        self.card_dock_widget.setObjectName("MaterialsCardColumn")
        column = QVBoxLayout(self.card_dock_widget)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.card)
        column.addWidget(self.finder_placeholder)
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

        service.paletteChanged.connect(self._on_palette_changed)
        service.rowsChanged.connect(self._on_rows_changed)
        service.focusChanged.connect(self._on_focus_changed)
        service.compensationChanged.connect(self._sync_compensation)
        self.design_table.pickerRequested.connect(self.open_picker)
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
        """Ask the host to open the glass picker for a surface.

        Args:
            surface: Surface index, or -1 when none is chosen.
        """
        self.pickerRequested.emit(surface)

    def activate(self) -> None:
        """Called when the workspace opens; builds the map on first call."""
        if self._activated:
            return
        self._activated = True
        QTimer.singleShot(0, self._create_map)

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
                view.fallbackRequested.connect(self._swap_to_fallback)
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
            self.map_host.stack.removeWidget(old)
            old.deleteLater()
        self.map_surface = surface
        self.map_host.stack.addWidget(surface)
        self.map_host.stack.setCurrentWidget(surface)
        surface.clicked.connect(self._on_clicked)
        surface.activated.connect(self._on_activated)
        surface.set_theme(self.theme_tokens())
        surface.set_drag_enabled(False, "Dragging arrives with live preview.")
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
        self.map_surface.set_drag_enabled(False, "Dragging arrives with live preview.")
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
        keep = self.service.compensation() is Compensation.POWER_REFOCUS
        button = self.map_host.comp_button
        button.blockSignals(True)
        button.setChecked(keep)
        button.blockSignals(False)
        button.setText("Keep power" if keep else "Raw swap")
        button.setToolTip(
            "Substitutions keep element power and refocus."
            if keep
            else "Substitutions change only the glass."
        )

    def shutdown(self) -> None:
        """Stop the service."""
        self.service.shutdown()
