"""Keyboard shortcut cheat sheet, generated from the live action and command
registries (never hand-maintained)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QSize, Qt
from PySide6.QtGui import QAction, QBrush, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QLineEdit,
    QMenu,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.help.tooltip import _is_text_input
from optiland_gui.theme.engine import current_theme

if TYPE_CHECKING:
    from collections.abc import Callable

    from PySide6.QtWidgets import QMainWindow


@dataclass(frozen=True)
class ShortcutRow:
    """One line of the cheat sheet."""

    category: str
    name: str
    keys: str


def _clean(text: str) -> str:
    return text.replace("&", "").replace("…", "").replace("...", "").strip()


def _walk_menu(menu: QMenu, category: str, out: dict[int, str]) -> None:
    for action in menu.actions():
        if action.menu() is not None:
            _walk_menu(action.menu(), category, out)
        else:
            out[id(action)] = category


def collect_shortcuts(
    window: QMainWindow,
    extras: tuple[tuple[str, str, str], ...] = (
        ("General", "Command palette", "Ctrl+K"),
        ("Help", "Keyboard shortcuts", "?"),
    ),
) -> list[ShortcutRow]:
    """Collect every shortcut from the action manager and command palette.

    Args:
        window: Main window exposing ``action_manager``, ``menuBar()`` and
            ``command_registry``.
        extras: Fixed ``(category, name, keys)`` rows for shortcuts that are
            bound outside actions.

    Returns:
        Rows sorted by category then name, without duplicates.
    """
    categories: dict[int, str] = {}
    menubar = getattr(window, "_actual_menu_bar_instance", None) or window.menuBar()
    for top in menubar.actions():
        if top.menu() is not None:
            _walk_menu(top.menu(), _clean(top.text()), categories)
    rows: dict[str, ShortcutRow] = {}

    def add(category: str, name: str, keys: str) -> None:
        keys = keys.strip()
        name = _clean(name)
        if keys and keys not in rows:
            rows[keys] = ShortcutRow(category, name, keys)

    am = getattr(window, "action_manager", None)
    for action in am.actions.values() if am else ():
        if isinstance(action, QAction):
            seq = action.shortcut()
            if not seq.isEmpty():
                add(
                    categories.get(id(action), "General"),
                    action.text(),
                    seq.toString(QKeySequence.SequenceFormat.NativeText),
                )
    registry = getattr(window, "command_registry", None)
    for cmd in registry.all_commands() if registry else ():
        add(cmd.category, cmd.name, cmd.shortcut)
    for category, name, keys in extras:
        add(category, name, keys)
    return sorted(rows.values(), key=lambda r: (r.category, r.name.lower()))


class ShortcutSheet(QDialog):
    """Searchable overlay listing every shortcut, grouped by category.

    Args:
        rows: Rows to show.
        parent: Parent window.
    """

    def __init__(self, rows: list[ShortcutRow], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ShortcutSheet")
        self.setWindowTitle("Keyboard shortcuts")
        self.setMinimumSize(420, 380)
        self.resize(480, 560)
        lay = QVBoxLayout(self)
        title = QLabel("Keyboard shortcuts", self)
        title.setObjectName("ShortcutSheetTitle")
        title.setStyleSheet(
            f"font-size: {current_theme().token('font-size-xl')}; font-weight: 600;"
        )
        lay.addWidget(title)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Search shortcuts")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._apply_filter)
        lay.addWidget(self.search)
        self.tree = QTreeWidget(self)
        self.tree.setColumnCount(2)
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QTreeWidget.SelectionMode.NoSelection)
        self.tree.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        lay.addWidget(self.tree, 1)
        self._groups: list[QTreeWidgetItem] = []
        self._build(rows)
        self._style()
        self.search.setFocus()

    def _style(self) -> None:
        t = current_theme().token
        self.setStyleSheet(
            f"#ShortcutSheet {{ background: {t('surface-1')}; }}"
            f"#ShortcutSheet QLabel {{ color: {t('text-primary')}; }}"
            f"#ShortcutSheet QTreeWidget {{ background: {t('surface-1')};"
            f" color: {t('text-primary')}; border: 1px solid {t('border')};"
            f" font-size: {t('font-size-md')}; }}"
            f"#ShortcutSheet QLineEdit {{ background: {t('surface-0')};"
            f" color: {t('text-primary')}; border: 1px solid {t('border')};"
            f" border-radius: {t('radius-md')}; padding: 4px 6px; }}"
        )

    def _build(self, rows: list[ShortcutRow]) -> None:
        by_cat: dict[str, list[ShortcutRow]] = {}
        for row in rows:
            by_cat.setdefault(row.category, []).append(row)
        for cat, items in by_cat.items():
            group = QTreeWidgetItem(self.tree, [cat])
            font = group.font(0)
            font.setBold(True)
            group.setFont(0, font)
            group.setFlags(Qt.ItemFlag.ItemIsEnabled)
            for row in items:
                leaf = QTreeWidgetItem(group, [row.name, row.keys])
                leaf.setSizeHint(0, QSize(0, 26))
                leaf.setForeground(1, QBrush(current_theme().color("text-secondary")))
            self._groups.append(group)
        self.tree.expandAll()
        self.tree.resizeColumnToContents(0)
        self.tree.setColumnWidth(0, max(self.tree.columnWidth(0), 240))

    def visible_names(self) -> list[str]:
        """Return the names of the rows currently shown."""
        out = []
        for group in self._groups:
            for i in range(group.childCount()):
                if not group.child(i).isHidden():
                    out.append(group.child(i).text(0))
        return out

    def _apply_filter(self, text: str) -> None:
        needle = text.strip().lower()
        for group in self._groups:
            shown = 0
            for i in range(group.childCount()):
                child = group.child(i)
                hit = (
                    not needle
                    or needle in child.text(0).lower()
                    or needle in child.text(1).lower()
                    or needle in group.text(0).lower()
                )
                child.setHidden(not hit)
                shown += hit
            group.setHidden(shown == 0)


class ShortcutKeyFilter(QObject):
    """Opens the sheet on ``?`` unless focus is in a text input.

    Args:
        opener: Callable that shows the sheet.
        window: Only act while this window is active.
    """

    def __init__(self, opener: Callable[[], None], window: QWidget) -> None:
        super().__init__(window)
        self._opener = opener
        self._window = window

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        """Handle the ``?`` key press."""
        if (
            event.type() == QEvent.Type.KeyPress
            and event.text() == "?"
            and not (
                event.modifiers()
                & (
                    Qt.KeyboardModifier.ControlModifier
                    | Qt.KeyboardModifier.AltModifier
                )
            )
            and self._window.isActiveWindow()
            and not _is_text_input(QApplication.focusWidget())
        ):
            self._opener()
            return True
        return False
