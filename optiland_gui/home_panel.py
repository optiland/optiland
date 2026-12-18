"""Home page: start actions, recent files, sample gallery and a tip.

The page is a vertically scrolling column (content at most 1200 px wide,
centred) with four sections: *Start*, *Recent*, *Gallery* and *Tip*. Cards
show a 320x180 thumbnail that the thumbnail service renders off the GUI
thread. A card asks for its thumbnail only while it is on screen, and again
after a theme change.

The panel is passive: it emits signals and the main window performs the work.
Work package W2.5 shows its autosave-recovery banner through
:meth:`HomePanel.set_recovery_banner`.
"""

from __future__ import annotations

import inspect
import logging
import os
import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QAction, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.services.recent_files import (
    RecentFiles,
    normalize_path,
    recent_files,
    relative_time,
)
from optiland_gui.services.thumbnails import (
    CORRUPT,
    MISSING,
    OK,
    THUMB_HEIGHT,
    THUMB_WIDTH,
    ThumbnailResult,
    ThumbnailService,
    ThumbnailSource,
)
from optiland_gui.theme.engine import ThemeEngine, current_theme
from optiland_gui.theme.icons import icon
from optiland_gui.utils.variants import set_variant
from optiland_gui.widgets.ring_spinner import RingSpinner

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

MAX_CONTENT_WIDTH = 1200
CARD_GAP = 16

#: Template chooser entries: ``(key, label, sample class name or None)``.
TEMPLATES: tuple[tuple[str, str, str | None], ...] = (
    ("blank", "Blank", None),
    ("singlet", "Singlet", "SingletStopSurf2"),
    ("doublet", "Achromatic doublet", "CementedAchromat"),
    ("triplet", "Cooke triplet", "CookeTriplet"),
)

#: Tips shown until the help registry (W2.3) supplies its own.
DEFAULT_TIPS: tuple[str, ...] = (
    "Press Ctrl+K to search every command.",
    "Double-click a value in the lens editor to edit it in place.",
    "Press F5 to run the selected analysis.",
    "Right-click a surface row for insert, delete and variable actions.",
    "Use File > Open sample to start from a classic design.",
)

_STYLE = """
QWidget#HomePanel, QWidget#HomeContent {{ background: {surface-0}; }}
QLabel#HomeTitle {{ padding: 0; font-size: {font-size-xl}; font-weight: 600;
    color: {text-primary}; }}
QLabel#HomeSection {{ padding: 0; font-size: {font-size-lg}; font-weight: 600;
    color: {text-primary}; }}
QLabel#HomeHint {{ padding: 0; color: {text-muted}; }}
QFrame#HomeCard {{ background: {surface-1}; border: 1px solid {border};
    border-radius: {radius-lg}; }}
QFrame#HomeCard:hover {{ border-color: {accent}; }}
QFrame#HomeCard[state="missing"], QFrame#HomeCard[state="corrupt"] {{
    background: {surface-0}; }}
QFrame#HomeCard[state="missing"]:hover, QFrame#HomeCard[state="corrupt"]:hover {{
    border-color: {border}; }}
QFrame#HomeCard QLabel {{ background: transparent; border: none; padding: 0; }}
QLabel#HomeCardName {{ font-weight: 600; color: {text-primary}; }}
QLabel#HomeCardMeta {{ color: {text-muted}; font-size: {font-size-sm}; }}
QFrame#HomeCard[state="missing"] QLabel#HomeCardName {{ color: {text-muted}; }}
QLabel#HomeCardImage {{ background: {surface-2}; border-top-left-radius: {radius-lg};
    border-top-right-radius: {radius-lg}; color: {text-muted}; }}
QFrame#HomeCard[state="corrupt"] QLabel#HomeCardImage {{ color: {danger-text}; }}
QFrame#HomeBanner {{ background: {warning-bg}; border: 1px solid {warning};
    border-radius: {radius-lg}; }}
QFrame#HomeBanner QLabel {{ background: transparent; }}
QFrame#HomeTip {{ background: {surface-1}; border: 1px solid {border};
    border-radius: {radius-lg}; }}
QFrame#HomeTip QLabel {{ background: transparent; }}
QLineEdit#HomeFilter {{ max-width: 260px; }}
"""


@dataclass(frozen=True)
class _SampleEntry:
    key: str
    name: str
    module: str


def gallery_samples() -> list[tuple[str, list[_SampleEntry]]]:
    """Return gallery samples grouped by module, sorted by module and name.

    Returns:
        ``[(group title, [entries])]``; the title is the module name, title-cased.
    """
    import optiland.samples as samples
    from optiland.optic import Optic
    from optiland_gui.main_window import _display_name

    groups: dict[str, list[_SampleEntry]] = {}
    for _, cls in inspect.getmembers(samples, inspect.isclass):
        if issubclass(cls, Optic) and cls is not Optic:
            module = cls.__module__.split(".")[-1]
            groups.setdefault(module, []).append(
                _SampleEntry(
                    f"{cls.__module__}:{cls.__qualname__}", _display_name(cls), module
                )
            )
    return [
        (module.replace("_", " ").title(), sorted(items, key=lambda e: e.name))
        for module, items in sorted(groups.items())
    ]


class HomeCard(QFrame):
    """One thumbnail card (recent file or gallery sample).

    Attributes:
        activated: Emitted on click.
        removeRequested: Emitted when "Remove from list" is chosen.
    """

    activated = Signal()
    removeRequested = Signal()

    def __init__(
        self,
        name: str,
        meta: str,
        source: ThumbnailSource,
        *,
        recent: bool,
        extra: str = "",
        parent: QWidget | None = None,
    ) -> None:
        """Create a card in its loading (skeleton) state.

        Args:
            name: Title line.
            meta: Second line (a folder, elided in the middle).
            source: Where the thumbnail comes from.
            recent: ``True`` for a recent-file card (adds Remove actions).
            extra: Optional third line, for example the relative time.
            parent: Optional parent.
        """
        super().__init__(parent)
        self.setObjectName("HomeCard")
        self.setProperty("state", "idle")
        self.setFixedWidth(THUMB_WIDTH)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.source = source
        self.name = name
        self.is_recent = recent
        self.state = "idle"
        self.rendered_for: tuple[str, str] | None = None
        self.loading_for: tuple[str, str] | None = None
        self.spec = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 8)
        layout.setSpacing(4)
        self.image = QLabel()
        self.image.setObjectName("HomeCardImage")
        self.image.setFixedSize(THUMB_WIDTH - 2, THUMB_HEIGHT)
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.image)
        self.spinner = RingSpinner(24, self.image)
        self.spinner.move((self.image.width() - 24) // 2, (THUMB_HEIGHT - 24) // 2)
        self.name_label = QLabel(name)
        self.name_label.setObjectName("HomeCardName")
        self.meta_label = QLabel(self._elide(meta))
        self.meta_label.setObjectName("HomeCardMeta")
        self.meta_label.setToolTip(meta)
        self.full_meta = meta
        self.extra_label = QLabel(extra)
        self.extra_label.setObjectName("HomeCardMeta")
        self.extra_label.setVisible(bool(extra))
        for label in (self.name_label, self.meta_label, self.extra_label):
            label.setContentsMargins(10, 0, 10, 0)
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            layout.addWidget(label)
        self.remove_button = QPushButton("Remove from list")
        set_variant(self.remove_button, "ghost")
        self.remove_button.clicked.connect(self.removeRequested)
        self.remove_button.hide()
        layout.addWidget(self.remove_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.set_loading(None)

    def _elide(self, text: str) -> str:
        return self.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideMiddle, THUMB_WIDTH - 24
        )

    # -- state ---------------------------------------------------------
    def _set_state(self, state: str) -> None:
        self.state = state
        self.setProperty("state", state)
        self.style().unpolish(self)
        self.style().polish(self)

    def set_loading(self, key: tuple[str, str] | None) -> None:
        """Show the skeleton (ring spinner) while a thumbnail is requested."""
        self.loading_for = key
        if self.state not in ("ready", "placeholder"):
            self.spinner.show()
            self.spinner.animation.start()
        if self.state == "idle":
            self.image.clear()

    def set_result(self, result: ThumbnailResult) -> None:
        """Apply a finished job (call on the GUI thread)."""
        self.loading_for = None
        self.spinner.animation.stop()
        self.spinner.hide()
        self.remove_button.setVisible(False)
        if result.status == OK and result.image is not None:
            self.image.setPixmap(QPixmap.fromImage(result.image))
            self.rendered_for = (result.mode, result.palette)
            self.spec = result.spec
            self._set_state("ready")
            if not self.is_recent and result.spec:
                self.meta_label.setText(self._elide(result.spec))
                self.meta_label.setToolTip(result.spec)
        elif result.status == MISSING:
            self.image.clear()
            self.image.setText("File not found")
            self.extra_label.setText("File not found at this location")
            self.extra_label.show()
            self.remove_button.setVisible(True)
            self._set_state("missing")
        elif result.status == CORRUPT and self.is_recent:
            self.image.clear()
            self.image.setText("Could not read this file")
            self.remove_button.setVisible(True)
            self._set_state("corrupt")
        else:
            logger.debug("Thumbnail unavailable for %s: %s", self.name, result.message)
            self.image.setPixmap(
                icon("layout-grid", "text-disabled", size=48).pixmap(QSize(48, 48))
            )
            self.rendered_for = (result.mode, result.palette)
            self._set_state("placeholder")

    # -- interaction ---------------------------------------------------
    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        """Activate on a left click that ends inside the card."""
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.rect().contains(event.position().toPoint())
            and self.state != "missing"
        ):
            self.activated.emit()
        super().mouseReleaseEvent(event)


class _CardGrid(QWidget):
    """Grid that re-flows its cards to the available width."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(CARD_GAP)
        self._grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.cards: list[HomeCard] = []
        self._columns = 0

    def set_cards(self, cards: Sequence[HomeCard]) -> None:
        """Replace the cards."""
        for card in self.cards:
            self._grid.removeWidget(card)
            card.deleteLater()
        self.cards = list(cards)
        for card in self.cards:
            card.setParent(self)
        self._columns = 0
        self.reflow()

    def reflow(self) -> None:
        """Place the visible cards in as many columns as fit."""
        width = max(self.width(), THUMB_WIDTH)
        columns = max(1, (width + CARD_GAP) // (THUMB_WIDTH + CARD_GAP))
        shown = [c for c in self.cards if not c.isHidden() and not c.property("gone")]
        for card in self.cards:
            self._grid.removeWidget(card)
        for position, card in enumerate(shown):
            self._grid.addWidget(card, position // columns, position % columns)
            card.show()
        self._columns = columns

    def resizeEvent(self, event) -> None:  # noqa: N802
        """Re-flow when the width changes the column count."""
        super().resizeEvent(event)
        columns = max(1, (self.width() + CARD_GAP) // (THUMB_WIDTH + CARD_GAP))
        if columns != self._columns:
            self.reflow()


class HomePanel(QWidget):
    """The Home workspace content.

    Attributes:
        newRequested: ``(template key)``; ``"blank"``, ``"singlet"``, ``"doublet"``
            or ``"triplet"``.
        openRequested: The Open... button was pressed.
        openPathRequested: ``(path)``; a recent card was opened.
        sampleRequested: ``(module:Class)``; a gallery card was opened.
        recoveryRestoreRequested: The recovery banner's Restore button.
        recoveryDiscardRequested: The recovery banner's Discard button.
    """

    newRequested = Signal(str)
    openRequested = Signal()
    openPathRequested = Signal(str)
    sampleRequested = Signal(str)
    recoveryRestoreRequested = Signal()
    recoveryDiscardRequested = Signal()

    def __init__(
        self,
        thumbnails: ThumbnailService | None = None,
        recents: RecentFiles | None = None,
        engine: ThemeEngine | None = None,
        clock: Callable[[], float] = time.time,
        parent: QWidget | None = None,
    ) -> None:
        """Build the page.

        Args:
            thumbnails: Thumbnail service; a new one is created when omitted.
            recents: Recent-file list; defaults to the process-wide one.
            engine: Theme engine; defaults to the current one.
            clock: Current Unix time (a fake in tests).
            parent: Optional parent.
        """
        super().__init__(parent)
        self.setObjectName("HomePanel")
        self._engine = engine or current_theme()
        self._thumbs = thumbnails or ThumbnailService(parent=self)
        self._recents = recents or recent_files()
        self._clock = clock
        self._tips = list(DEFAULT_TIPS)
        self._tip_index = random.randrange(len(self._tips))
        self._build()
        self._thumbs.thumbnailReady.connect(self._on_thumbnail)
        self._recents.changed.connect(self.refresh_recent)
        self._engine.themeChanged.connect(self._on_theme_changed)
        self._apply_style()
        self.refresh_recent()

    # -- construction --------------------------------------------------
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(self._scroll)
        content = QWidget()
        content.setObjectName("HomeContent")
        self._scroll.setWidget(content)
        row = QHBoxLayout(content)
        row.setContentsMargins(24, 24, 24, 32)
        row.setAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
        column = QWidget()
        column.setObjectName("HomeContent")
        column.setMaximumWidth(MAX_CONTENT_WIDTH)
        column.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._column = column
        row.addWidget(column)
        body = QVBoxLayout(column)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(12)
        self._build_start(body)
        self._build_recent(body)
        self._build_gallery(body)
        self._build_tip(body)
        body.addStretch(1)
        self._scroll.verticalScrollBar().valueChanged.connect(self.request_visible)

    @staticmethod
    def _label(text: str, name: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName(name)
        return label

    def _build_start(self, body: QVBoxLayout) -> None:
        body.addWidget(self._label("Start", "HomeTitle"))
        row = QHBoxLayout()
        self.new_button = QPushButton("New design")
        self.new_button.setIcon(icon("plus", "on-accent"))
        set_variant(self.new_button, "primary")
        self.new_button.clicked.connect(self._show_templates)
        self.open_button = QPushButton("Open…")
        self.open_button.setIcon(icon("folder-open", "text-secondary"))
        self.open_button.clicked.connect(self.openRequested)
        row.addWidget(self.new_button)
        row.addWidget(self.open_button)
        row.addStretch(1)
        body.addLayout(row)
        self.templates_menu = QMenu(self)
        for key, label, _cls in TEMPLATES:
            action = QAction(label, self.templates_menu)
            action.triggered.connect(lambda _=False, k=key: self.newRequested.emit(k))
            self.templates_menu.addAction(action)
        self.banner = QFrame()
        self.banner.setObjectName("HomeBanner")
        banner_row = QHBoxLayout(self.banner)
        self.banner_label = QLabel()
        self.banner_label.setWordWrap(True)
        restore = QPushButton("Restore")
        set_variant(restore, "primary")
        restore.clicked.connect(self.recoveryRestoreRequested)
        discard = QPushButton("Discard")
        set_variant(discard, "ghost")
        discard.clicked.connect(self.recoveryDiscardRequested)
        banner_row.addWidget(self.banner_label, 1)
        banner_row.addWidget(restore)
        banner_row.addWidget(discard)
        self.banner.hide()
        body.addWidget(self.banner)

    def _build_recent(self, body: QVBoxLayout) -> None:
        body.addSpacing(12)
        body.addWidget(self._label("Recent", "HomeSection"))
        self.recent_empty = self._label(
            "Files you open or save appear here.", "HomeHint"
        )
        body.addWidget(self.recent_empty)
        self.recent_grid = _CardGrid()
        body.addWidget(self.recent_grid)

    def _build_gallery(self, body: QVBoxLayout) -> None:
        body.addSpacing(12)
        header = QHBoxLayout()
        header.addWidget(self._label("Gallery", "HomeSection"))
        self.filter_box = QLineEdit()
        self.filter_box.setObjectName("HomeFilter")
        self.filter_box.setPlaceholderText("Filter samples")
        self.filter_box.setClearButtonEnabled(True)
        self.filter_box.textChanged.connect(self.set_gallery_filter)
        header.addSpacing(12)
        header.addWidget(self.filter_box)
        header.addStretch(1)
        body.addLayout(header)
        self._gallery_groups: list[tuple[QLabel, _CardGrid]] = []
        try:
            groups = gallery_samples()
        except Exception:  # noqa: BLE001 - the gallery is optional
            logger.debug("Gallery unavailable", exc_info=True)
            groups = []
        for title, entries in groups:
            heading = self._label(title, "HomeHint")
            grid = _CardGrid()
            grid.set_cards(
                [
                    HomeCard(
                        e.name, "", _sample_source(e.key), recent=False, parent=grid
                    )
                    for e in entries
                ]
            )
            for card in grid.cards:
                card.activated.connect(
                    lambda c=card: self.sampleRequested.emit(c.source.ident)
                )
            body.addWidget(heading)
            body.addWidget(grid)
            self._gallery_groups.append((heading, grid))
        self.gallery_empty = self._label("No samples match.", "HomeHint")
        self.gallery_empty.hide()
        body.addWidget(self.gallery_empty)

    def _build_tip(self, body: QVBoxLayout) -> None:
        body.addSpacing(12)
        body.addWidget(self._label("Tip", "HomeSection"))
        self.tip_frame = QFrame()
        self.tip_frame.setObjectName("HomeTip")
        row = QHBoxLayout(self.tip_frame)
        self.tip_label = QLabel()
        self.tip_label.setWordWrap(True)
        next_button = QPushButton("Next tip")
        set_variant(next_button, "ghost")
        next_button.clicked.connect(self.next_tip)
        row.addWidget(self.tip_label, 1)
        row.addWidget(next_button)
        body.addWidget(self.tip_frame)
        self.set_tips(self._tips)

    # -- public API ----------------------------------------------------
    def set_recovery_banner(self, info: Mapping[str, str] | None) -> None:
        """Show or hide the autosave-recovery banner (used by W2.5).

        Args:
            info: ``None`` to hide it, or a mapping with a ``"message"`` entry
                (for example "Recovered unsaved work from 14:32").
        """
        if info is None:
            self.banner.hide()
            return
        self.banner_label.setText(str(info.get("message", "Unsaved work found.")))
        self.banner.show()

    def set_tips(self, tips: Sequence[str]) -> None:
        """Replace the rotating tips (the help registry supplies them).

        Args:
            tips: One or more tip sentences.
        """
        self._tips = list(tips) or list(DEFAULT_TIPS)
        self._tip_index %= len(self._tips)
        self.tip_label.setText(self._tips[self._tip_index])

    def next_tip(self) -> None:
        """Show the next tip."""
        self._tip_index = (self._tip_index + 1) % len(self._tips)
        self.tip_label.setText(self._tips[self._tip_index])

    def set_gallery_filter(self, text: str) -> None:
        """Show only samples whose name contains *text* (case-insensitive).

        Args:
            text: The filter; empty shows everything.
        """
        needle = text.strip().lower()
        any_visible = False
        for heading, grid in self._gallery_groups:
            for card in grid.cards:
                card.setProperty(
                    "gone", bool(needle) and needle not in card.name.lower()
                )
                card.setVisible(
                    not card.property("gone") and not card.property("broken")
                )
            grid.reflow()
            visible = any(not c.isHidden() for c in grid.cards)
            heading.setVisible(visible)
            grid.setVisible(visible)
            any_visible = any_visible or visible
        self.gallery_empty.setVisible(not any_visible)
        self.request_visible()

    def visible_gallery_names(self) -> list[str]:
        """Return the display names of the gallery cards currently shown."""
        return [
            c.name
            for _, grid in self._gallery_groups
            for c in grid.cards
            if not c.isHidden() and not c.property("gone")
        ]

    def recent_cards(self) -> list[HomeCard]:
        """Return the recent-file cards."""
        return list(self.recent_grid.cards)

    def refresh_recent(self) -> None:
        """Rebuild the recent cards from the stored list."""
        now = self._clock()
        cards: list[HomeCard] = []
        for entry in self._recents.entries():
            card = HomeCard(
                os.path.basename(entry.path),
                os.path.dirname(entry.path),
                ThumbnailSource.for_file(entry.path),
                recent=True,
                extra=relative_time(entry.opened_at, now),
                parent=self.recent_grid,
            )
            card.activated.connect(lambda p=entry.path: self.openPathRequested.emit(p))
            card.removeRequested.connect(lambda p=entry.path: self._recents.remove(p))
            card.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            card.customContextMenuRequested.connect(
                lambda pos, c=card, p=entry.path: self._recent_menu(c, p, pos)
            )
            cards.append(card)
        self.recent_grid.set_cards(cards)
        self.recent_empty.setVisible(not cards)
        self.recent_grid.setVisible(bool(cards))
        self.request_visible()

    # -- thumbnails ----------------------------------------------------
    def _key(self) -> tuple[str, str]:
        return (self._engine.mode, self._engine.palette)

    def _all_cards(self) -> list[HomeCard]:
        cards = list(self.recent_grid.cards)
        for _, grid in self._gallery_groups:
            cards += grid.cards
        return cards

    def _on_screen(self, card: HomeCard) -> bool:
        if card.isHidden() or not card.isVisibleTo(self):
            return False
        top = card.mapTo(self._scroll.widget(), QPoint(0, 0)).y()
        view = self._scroll.viewport().rect().height() or self.height() or 720
        scrolled = self._scroll.verticalScrollBar().value()
        return QRect(0, scrolled - 40, 1, view + 80).intersects(
            QRect(0, top, 1, card.height() or THUMB_HEIGHT)
        )

    def request_visible(self, *_args: object) -> None:
        """Request thumbnails for cards on screen that lack a current one."""
        if not self.isVisible() and not getattr(self, "_force_requests", False):
            return
        key = self._key()
        for card in self._all_cards():
            if (
                card.state in ("missing", "corrupt")
                or card.rendered_for == key
                or card.loading_for == key
                or not self._on_screen(card)
            ):
                continue
            card.set_loading(key)
            self._thumbs.request(card.source, *key)

    def _on_thumbnail(self, result: ThumbnailResult) -> None:
        if (result.mode, result.palette) != self._key():
            return
        for card in self._all_cards():
            if card.source == result.source and card.loading_for == self._key():
                card.set_result(result)
                if not card.is_recent and result.status != OK:
                    card.setProperty("broken", True)
                    card.hide()
                    self._reflow_gallery()

    def _reflow_gallery(self) -> None:
        for heading, grid in self._gallery_groups:
            grid.reflow()
            visible = any(not c.isHidden() for c in grid.cards)
            heading.setVisible(visible)
            grid.setVisible(visible)

    def _sync_column_width(self) -> None:
        column = getattr(self, "_column", None)
        if column is None:
            return
        viewport_w = self._scroll.viewport().width()
        target_w = min(MAX_CONTENT_WIDTH, max(THUMB_WIDTH, viewport_w - 48))
        column.setFixedWidth(target_w)

    def showEvent(self, event) -> None:  # noqa: N802
        """Request thumbnails when the page becomes visible."""
        super().showEvent(event)
        self._sync_column_width()
        self.request_visible()

    def resizeEvent(self, event) -> None:  # noqa: N802
        """More cards may be on screen after a resize."""
        super().resizeEvent(event)
        self._sync_column_width()
        self.request_visible()

    # -- theme and menus -----------------------------------------------
    def _apply_style(self) -> None:
        self.setStyleSheet(_STYLE.format(**self._engine.tokens()))

    def refresh_thumbnail(self, path: str, mode: str, palette: str) -> None:
        """Queue a fresh thumbnail for a recently saved file."""
        self._thumbs.refresh_file(path, mode, palette)

    def shutdown(self) -> None:
        """Stop queuing and drain the thumbnail worker thread."""
        self._thumbs.shutdown()

    def _on_theme_changed(self) -> None:
        self._apply_style()
        self._thumbs.cancel_pending()
        key = self._key()
        for card in self._all_cards():
            if card.rendered_for is not None and card.rendered_for != key:
                card.rendered_for = None
            if card.loading_for is not None and card.loading_for != key:
                card.loading_for = None
        self.request_visible()

    def set_theme(self, theme_name: str) -> None:
        """Compatibility hook for ``PanelManager.update_theme`` (engine-driven)."""
        del theme_name
        self._on_theme_changed()

    def _show_templates(self) -> None:
        self.templates_menu.exec(
            self.new_button.mapToGlobal(QPoint(0, self.new_button.height()))
        )

    def _recent_menu(self, card: HomeCard, path: str, pos: QPoint) -> None:
        menu = QMenu(card)
        open_action = menu.addAction("Open")
        open_action.setEnabled(card.state != "missing")
        open_action.triggered.connect(lambda: self.openPathRequested.emit(path))
        reveal = menu.addAction("Reveal in folder")
        reveal.setEnabled(card.state != "missing")
        reveal.triggered.connect(lambda: reveal_in_folder(path))
        menu.addAction("Remove").triggered.connect(lambda: self._recents.remove(path))
        menu.exec(card.mapToGlobal(pos))


def _sample_source(key: str) -> ThumbnailSource:
    return ThumbnailSource("sample", key)


def reveal_in_folder(path: str) -> None:
    """Open the file manager at *path* (selects the file where supported).

    Args:
        path: The file to reveal.
    """
    import subprocess
    import sys

    from PySide6.QtCore import QUrl
    from PySide6.QtGui import QDesktopServices

    target = os.path.abspath(path)
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", os.path.normpath(target)])  # noqa: S603,S607
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(target)))


__all__ = ["HomePanel", "HomeCard", "gallery_samples", "normalize_path", "TEMPLATES"]
