"""Rich tooltip popover and the event filter that shows it.

A widget opts in with the dynamic property ``helpKey``. Header sections use the
``helpPrefix`` property (key = prefix + slug of the section text) and table
cells or header sections can carry the key in the model under
:data:`HELP_ROLE`. Plain ``setToolTip`` strings keep working for anything
without a help key.

The filter is never installed on the ``QApplication``: a Python application
filter is called for every event of every object, including C++-internal
objects that are still being constructed (QtWebEngine creates such children),
and PySide6 crashes while wrapping them. :meth:`HelpTooltipFilter.watch`
installs it on the widgets that carry help instead.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer, QUrl
from PySide6.QtGui import QCursor, QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QFrame,
    QHeaderView,
    QLabel,
    QMenu,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from optiland_gui.help.registry import HelpEntry, get_help, slug
from optiland_gui.theme.engine import current_theme

#: Model role carrying a help key for a cell or header section.
HELP_ROLE = int(Qt.ItemDataRole.UserRole) + 60
HOVER_DELAY_MS = 500
_POLL_MS = 120
_MAX_WIDTH = 320


class HelpPopover(QFrame):
    """Styled popover with title, body, units, formula and a docs link.

    It stays open while the cursor is over it or over its anchor rectangle.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self.setObjectName("HelpPopover")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMaximumWidth(_MAX_WIDTH)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(4)
        self._title = QLabel(self)
        self._title.setObjectName("HelpTitle")
        self._body = QLabel(self)
        self._body.setObjectName("HelpBody")
        self._body.setWordWrap(True)
        self._units = QLabel(self)
        self._units.setObjectName("HelpUnits")
        self._formula = QLabel(self)
        self._formula.setObjectName("HelpFormula")
        self._link = QLabel(self)
        self._link.setObjectName("HelpLink")
        self._link.setTextInteractionFlags(
            Qt.TextInteractionFlag.LinksAccessibleByMouse
        )
        self._link.linkActivated.connect(self._open_link)
        for w in (self._title, self._body, self._units, self._formula, self._link):
            lay.addWidget(w)
        self._anchor = QRect()
        self._key: str | None = None
        self._poll = QTimer(self)
        self._poll.setInterval(_POLL_MS)
        self._poll.timeout.connect(self._check_hover)

    @property
    def key(self) -> str | None:
        """Help key currently shown, if any."""
        return self._key

    def _open_link(self, url: str) -> None:
        QDesktopServices.openUrl(QUrl(url))

    def _style(self) -> None:
        t = current_theme().token
        self.setStyleSheet(
            f"#HelpPopover {{ background: {t('surface-popover')};"
            f" border: 1px solid {t('border-strong')};"
            f" border-radius: {t('radius-lg')}; }}"
            f"#HelpPopover QLabel {{ background: transparent;"
            f" color: {t('text-secondary')}; font-size: {t('font-size-md')}; }}"
            f"#HelpTitle {{ color: {t('text-primary')}; font-weight: 600; }}"
            f"#HelpUnits {{ color: {t('text-muted')};"
            f" font-size: {t('font-size-sm')}; }}"
            f"#HelpFormula {{ color: {t('text-primary')};"
            f" font-family: Consolas, monospace; }}"
            f"#HelpLink {{ color: {t('accent')}; }}"
        )

    def show_entry(
        self, key: str, entry: HelpEntry, anchor: QRect, cursor: QPoint
    ) -> None:
        """Fill the popover from *entry* and show it near *cursor*.

        Args:
            key: Help key (kept for tests and de-duplication).
            entry: Content to show.
            anchor: Global rectangle of the hovered control.
            cursor: Global cursor position used for placement.
        """
        self._style()
        self._key = key
        self._anchor = anchor
        self._title.setText(entry.title)
        self._body.setText(entry.body)
        self._units.setVisible(bool(entry.units))
        self._units.setText(f"Units: {entry.units}" if entry.units else "")
        self._formula.setVisible(bool(entry.formula))
        self._formula.setText(entry.formula or "")
        url = entry.docs_url
        self._link.setVisible(bool(url))
        if url:
            accent = current_theme().token("accent")
            self._link.setText(
                f'<a href="{url}" style="color:{accent};'
                f'text-decoration:none">Docs ↗</a>'
            )
        self.adjustSize()
        pos = cursor + QPoint(12, 18)
        screen = QGuiApplication.screenAt(cursor) or QGuiApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            pos.setX(max(area.left(), min(pos.x(), area.right() - self.width())))
            if pos.y() + self.height() > area.bottom():
                pos.setY(max(area.top(), cursor.y() - self.height() - 8))
        self.move(pos)
        self.show()
        self.raise_()
        self._poll.start()

    def hide_now(self) -> None:
        """Hide the popover and stop polling."""
        self._poll.stop()
        self._key = None
        self.hide()

    def _check_hover(self) -> None:
        cur = QCursor.pos()
        keep = self._anchor.adjusted(-2, -2, 2, 2).contains(cur) or (
            self.geometry().adjusted(-8, -8, 8, 8).contains(cur)
        )
        if not keep:
            self.hide_now()


def _is_text_input(widget: QWidget | None) -> bool:
    """Return whether *widget* takes typed text (so ``?`` must reach it)."""
    return widget is not None and widget.testAttribute(
        Qt.WidgetAttribute.WA_InputMethodEnabled
    )


class HelpTooltipFilter(QObject):
    """Event filter that shows :class:`HelpPopover` on hover.

    Install it on widgets with :meth:`watch` or :meth:`watch_tree`.

    Args:
        delay_ms: Hover delay before the popover appears.
        popover: Popover to use (created when omitted).
    """

    def __init__(
        self,
        delay_ms: int = HOVER_DELAY_MS,
        popover: HelpPopover | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.popover = popover or HelpPopover()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(delay_ms)
        self._timer.timeout.connect(self._fire)
        self._pending: tuple[str, QRect] | None = None

    # -- installation ----------------------------------------------------
    def watch(self, widget: QWidget) -> None:
        """Install the filter on *widget* and the parts that receive its events.

        Item views also watch their viewport and headers, and combo boxes their
        popup list, because those get the hover and tooltip events.

        Args:
            widget: Widget that carries (or hosts cells with) help keys.
        """
        widget.installEventFilter(self)
        if isinstance(widget, QAbstractItemView):
            widget.viewport().installEventFilter(self)
            for name in ("horizontalHeader", "verticalHeader"):
                header = getattr(widget, name, None)
                if header is not None:
                    header().installEventFilter(self)
        elif isinstance(widget, QComboBox):
            self.watch(widget.view())

    def watch_tree(self, root: QWidget) -> None:
        """Watch every widget under *root* that carries or hosts help.

        Args:
            root: Top-level widget to scan; safe to call again after rebuilds.
        """
        for widget in root.findChildren(QWidget):
            if (
                widget.property("helpKey")
                or isinstance(
                    widget, QAbstractItemView | QHeaderView | QMenu | QComboBox
                )
                or self._widget_key(widget) is not None
            ):
                self.watch(widget)

    # -- key resolution ------------------------------------------------
    @staticmethod
    def _widget_key(widget: QWidget) -> tuple[str, QWidget] | None:
        w: QWidget | None = widget
        for _ in range(4):
            if w is None:
                break
            key = w.property("helpKey")
            if not key and isinstance(w, QToolButton) and w.defaultAction():
                key = w.defaultAction().property("helpKey")
            if key:
                return str(key), w
            w = w.parentWidget()
        return None

    @staticmethod
    def _header_key(header: QHeaderView, pos: QPoint) -> tuple[str, QRect] | None:
        horizontal = header.orientation() == Qt.Orientation.Horizontal
        idx = header.logicalIndexAt(pos.x() if horizontal else pos.y())
        model = header.model()
        if idx < 0 or model is None:
            return None
        key = model.headerData(idx, header.orientation(), HELP_ROLE)
        if not key:
            prefix = header.property("helpPrefix")
            text = model.headerData(idx, header.orientation())
            if not (prefix and text):
                return None
            key = f"{prefix}.{slug(str(text))}"
        start = header.sectionViewportPosition(idx)
        size = header.sectionSize(idx)
        local = (
            QRect(start, 0, size, header.height())
            if horizontal
            else QRect(0, start, header.width(), size)
        )
        top_left = header.mapToGlobal(local.topLeft())
        return str(key), QRect(top_left, local.size())

    @staticmethod
    def _cell_key(view: QAbstractItemView, pos: QPoint) -> tuple[str, QRect] | None:
        index = view.indexAt(pos)
        if not index.isValid():
            return None
        key = index.data(HELP_ROLE)
        if not key:
            return None
        rect = view.visualRect(index)
        return str(key), QRect(view.viewport().mapToGlobal(rect.topLeft()), rect.size())

    def resolve(self, obj: QObject, pos: QPoint) -> tuple[str, QRect] | None:
        """Return ``(key, global anchor rect)`` for the control under *pos*."""
        if not isinstance(obj, QWidget):
            return None
        if isinstance(obj, QHeaderView):
            return self._header_key(obj, pos)
        parent = obj.parentWidget()
        if isinstance(parent, QAbstractItemView) and parent.viewport() is obj:
            return self._cell_key(parent, pos)
        if isinstance(obj, QMenu):
            action = obj.actionAt(pos)
            key = action.property("helpKey") if action else None
            if key:
                return str(key), QRect(
                    obj.mapToGlobal(obj.actionGeometry(action).topLeft()),
                    obj.actionGeometry(action).size(),
                )
            return None
        found = self._widget_key(obj)
        if found is None:
            return None
        key, owner = found
        return key, QRect(owner.mapToGlobal(QPoint(0, 0)), owner.size())

    # -- showing -----------------------------------------------------------
    def show_key(self, key: str, anchor: QRect, cursor: QPoint | None = None) -> bool:
        """Show the popover for *key*; return whether an entry exists."""
        entry = get_help(key)
        if entry is None:
            return False
        self.popover.show_entry(key, entry, anchor, cursor or QCursor.pos())
        return True

    def _fire(self) -> None:
        if self._pending is None:
            return
        key, anchor = self._pending
        self._pending = None
        if anchor.adjusted(-2, -2, 2, 2).contains(QCursor.pos()):
            self.show_key(key, anchor)

    # -- QObject -------------------------------------------------------------
    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        """Show, delay or dismiss the popover; swallow tips that have help."""
        etype = event.type()
        if etype == QEvent.Type.Enter and isinstance(obj, QWidget):
            if not isinstance(obj, QHeaderView | QAbstractItemView):
                found = self.resolve(obj, obj.mapFromGlobal(QCursor.pos()))
                if found and found[0] != self.popover.key:
                    self._pending = found
                    self._timer.start()
        elif etype == QEvent.Type.Leave:
            self._timer.stop()
            self._pending = None
        elif etype == QEvent.Type.ToolTip:
            found = self.resolve(obj, event.pos())
            if found and get_help(found[0]) is not None:
                if found[0] != self.popover.key:
                    self.show_key(found[0], found[1], event.globalPos())
                return True
        elif etype in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.KeyPress,
            QEvent.Type.Wheel,
        ):
            self._timer.stop()
            if (
                self.popover.isVisible()
                and not (isinstance(obj, QWidget) and self.popover.isAncestorOf(obj))
                and obj is not self.popover
            ):
                self.popover.hide_now()
        return False


_active: HelpTooltipFilter | None = None


def active_help_filter() -> HelpTooltipFilter | None:
    """Return the filter made by :func:`install_help_tooltips`, if any."""
    return _active


def install_help_tooltips(app: QApplication | None = None, **kw) -> HelpTooltipFilter:
    """Create the rich tooltip filter and make it the active one.

    The filter is parented to *app* but not installed on it; call
    :meth:`HelpTooltipFilter.watch_tree` (or ``apply_help_keys``) to attach it
    to widgets.

    Args:
        app: Application; defaults to the running instance.
        **kw: Forwarded to :class:`HelpTooltipFilter`.
    """
    global _active
    app = app or QApplication.instance()
    _active = HelpTooltipFilter(parent=app, **kw)
    return _active


def release_help_tooltips(flt: HelpTooltipFilter) -> None:
    """Forget *flt* as the active filter and hide its popover.

    Args:
        flt: Filter returned by :func:`install_help_tooltips`.
    """
    global _active
    flt.popover.hide_now()
    if _active is flt:
        _active = None
