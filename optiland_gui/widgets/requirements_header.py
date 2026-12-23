"""Verdict line and empty state of the Requirements panel."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QEvent, QObject, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from optiland.design import metric_registry
from optiland_gui.services import requirements_model as model
from optiland_gui.services import requirements_text as wording
from optiland_gui.theme.icons import icon
from optiland_gui.utils.variants import set_variant
from optiland_gui.widgets.margin_gauge import StatusMark
from optiland_gui.widgets.ring_spinner import RingSpinner

if TYPE_CHECKING:
    from collections.abc import Mapping

_STATE_TEXTS = {"updating": "Updating…", "paused": "Paused while the optimization runs"}


def plain_widget() -> QWidget:
    """Return a container without a background of its own."""
    widget = QWidget()
    widget.setObjectName("RequirementsPlain")
    return widget


def text_label(name: str, text: str = "", wrap: bool = False) -> QLabel:
    """Return a plain-text label that the stylesheet finds by its name.

    Args:
        name: Object name.
        text: The text.
        wrap: Whether long text continues on the next line.
    """
    label = QLabel(text)
    label.setObjectName(name)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(wrap)
    return label


class ContentScrollArea(QScrollArea):
    """Takes the height of its content, so that what follows stays close to it."""

    def __init__(self) -> None:
        """Create the area; it scrolls only if there is not enough room."""
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)

    def sizeHint(self) -> QSize:
        """Return the size of the content."""
        content = self.widget()
        return super().sizeHint() if content is None else content.sizeHint()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Follow the content when its layout changes."""
        if event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
        return super().eventFilter(watched, event)


class RequirementsHeader(QWidget):
    """Says whether the lens meets its spec, and holds the panel actions.

    Signals:
        addRequested: Add a requirement.
        openRequested: Open a spec file.
        saveRequested: Save the spec to a file.
        clearRequested: Remove the spec.
    """

    addRequested = Signal()
    openRequested = Signal()
    saveRequested = Signal()
    clearRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the header without a verdict.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.setObjectName("RequirementsPlain")
        self.mark = StatusMark(26)
        self.title = text_label("RequirementsVerdict", wrap=True)
        self.detail = text_label("RequirementsVerdictDetail", wrap=True)
        self.spinner = RingSpinner(12)
        self.status = text_label("RequirementsVerdictDetail")
        # The status takes the line of the detail, so that nothing moves.
        line = QHBoxLayout()
        line.setSpacing(6)
        line.addWidget(self.spinner)
        line.addWidget(self.status)
        line.addWidget(self.detail, 1)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        texts.addWidget(self.title)
        texts.addLayout(line)

        self.add_button = QPushButton("Add requirement")
        self.add_button.setAccessibleName("Add requirement")
        self.add_button.setProperty("helpKey", "requirements.add")
        self.add_button.clicked.connect(self.addRequested)
        set_variant(self.add_button, "secondary")
        self.menu_button = QToolButton()
        self.menu_button.setObjectName("RequirementsMenu")
        self.menu_button.setAccessibleName("More actions for requirements")
        self.menu_button.setToolTip("Open, save or remove the requirements")
        self.menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.menu_button.setIconSize(QSize(16, 16))
        set_variant(self.menu_button, "ghost")
        menu = QMenu(self.menu_button)
        menu.addAction("Open requirements…", self.openRequested.emit)
        menu.addAction("Save requirements as…", self.saveRequested.emit)
        menu.addSeparator()
        menu.addAction("Remove all requirements", self.clearRequested.emit)
        self.menu_button.setMenu(menu)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 0, 0, 0)
        layout.setSpacing(12)
        layout.addWidget(self.mark, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(texts, 1)
        layout.addWidget(self.add_button)
        layout.addWidget(self.menu_button)

    def show_verdict(self, verdict: model.Verdict, state: str) -> None:
        """Show the verdict, or the state of the calculation in its second line.

        Args:
            verdict: The verdict on the lens.
            state: State of the service.
        """
        text = _STATE_TEXTS.get(state, "")
        self.mark.set_status(verdict.status, state != "ready")
        self.title.setText(verdict.title)
        self.detail.setText(verdict.detail)
        self.detail.setVisible(not text)
        self.status.setText(text)
        self.status.setVisible(bool(text))
        self.spinner.setVisible(state == "updating")

    def set_compact(self, compact: bool) -> None:
        """Shorten the button text for a narrow panel."""
        self.add_button.setText("Add" if compact else "Add requirement")

    def refresh_icons(self) -> None:
        """Draw the icons in the colors of the current theme."""
        self.menu_button.setIcon(icon("menu"))
        self.add_button.setIcon(icon("plus", role="text-primary"))


class StartPage(QWidget):
    """Says what the panel is for and offers to start from the open lens.

    Signals:
        startRequested: Start a spec from the lens.
        openRequested: Open a spec file.
    """

    startRequested = Signal()
    openRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the page; the button waits for :meth:`set_goals`.

        Args:
            parent: Optional parent widget.
        """
        super().__init__(parent)
        self.setObjectName("RequirementsPlain")
        self.goals = text_label("RequirementsGoals", wrap=True)
        self.start_button = QPushButton("Start from this lens")
        self.start_button.setProperty("helpKey", "requirements.start")
        self.start_button.clicked.connect(self.startRequested)
        set_variant(self.start_button, "primary")
        self.open_button = QPushButton("Open a file…")
        self.open_button.clicked.connect(self.openRequested)
        set_variant(self.open_button, "ghost")
        self.card = QFrame()
        self.card.setObjectName("RequirementsEmpty")
        self.card.setMaximumWidth(520)
        card = QVBoxLayout(self.card)
        card.setContentsMargins(28, 24, 28, 24)
        card.setSpacing(12)
        title = "What must this lens achieve?"
        card.addWidget(text_label("RequirementsVerdict", title, wrap=True))
        body = (
            "List its requirements, such as focal length, spot size or MTF. "
            "They are saved with the lens and checked again after every change."
        )
        card.addWidget(text_label("RequirementsEmptyText", body, wrap=True))
        card.addWidget(self.goals)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.open_button)
        buttons.addStretch(1)
        card.addSpacing(4)
        card.addLayout(buttons)
        #: The card, and the form that can take its place.
        self.column = QVBoxLayout()
        self.column.addStretch(2)
        self.column.addWidget(self.card)
        self.column.addStretch(3)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch(1)
        layout.addLayout(self.column, 1000)
        layout.addStretch(1)
        self.set_goals(None)

    def set_goals(self, goals: Mapping[str, float | None] | None) -> None:
        """Show what a new spec would start from.

        Args:
            goals: Measured goals of the lens, None while they are read.
        """
        self.start_button.setEnabled(goals is not None)
        if goals is None:
            self.goals.setText("Reading the lens…")
            return
        texts = []
        for key, name in model.GOALS.items():
            if goals[key] is not None:
                metric = metric_registry.get(name)
                value = wording.quantity(goals[key], wording.unit_symbol(metric.unit))
                texts.append(f"{wording.inline(metric.label)} {value}")
        self.goals.setText(f"This lens: {', '.join(texts)}")
        self.goals.setVisible(bool(texts))
