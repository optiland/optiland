"""Motion helpers and number tweening for the Optiland GUI.

All animation durations and reduced-motion checks read from
:func:`~optiland_gui.theme.engine.current_theme` and user preferences.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6.QtCore import QEasingCurve, QObject, QVariantAnimation

from optiland_gui.services.preferences import preferences
from optiland_gui.theme.engine import current_theme

if TYPE_CHECKING:
    from collections.abc import Callable


def is_reduce_motion() -> bool:
    """Return ``True`` when the active theme has reduced motion enabled."""
    return bool(current_theme().reduce_motion)


def motion_duration(token: str = "dur-base") -> int:
    """Return the duration in milliseconds for motion *token*.

    Returns ``0`` when reduced motion is active.
    """
    if is_reduce_motion():
        return 0
    return int(current_theme().token(token))


def number_animations_enabled() -> bool:
    """Return ``True`` when numeric count-up/down tweens should animate."""
    if is_reduce_motion():
        return False
    try:
        return bool(preferences().get("feedback/number_animations"))
    except KeyError:
        return True


class NumberTween(QObject):
    """Ease-out numeric tween that formats each frame and invokes a setter.

    When reduced motion is active or ``feedback/number_animations`` is
    ``False``, :meth:`start` snaps immediately to *end* without starting a
    ``QVariantAnimation`` or timer.
    """

    def __init__(
        self,
        parent: QObject | None = None,
        duration_token: str = "dur-base",
    ) -> None:
        super().__init__(parent)
        self._duration_token = duration_token
        self._animation = QVariantAnimation(self)
        self._animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._animation.valueChanged.connect(self._on_value_changed)
        self._animation.finished.connect(self._on_animation_finished)

        self._end: float = 0.0
        self._formatter: Callable[[float], str] = str
        self._setter: Callable[[str], None] | None = None
        self._on_step: Callable[[float], None] | None = None
        self._on_finished: Callable[[], None] | None = None
        self._stopped_manually = False

    @property
    def running(self) -> bool:
        """Whether the tween animation is currently running."""
        return self._animation.state() == QVariantAnimation.State.Running

    def start(
        self,
        start: float,
        end: float,
        formatter: Callable[[float], str],
        setter: Callable[[str], None],
        *,
        on_step: Callable[[float], None] | None = None,
        on_finished: Callable[[], None] | None = None,
        duration_ms: int | None = None,
    ) -> bool:
        """Tween from *start* to *end*, or snap immediately when disabled.

        Returns:
            ``True`` if an animation was started, ``False`` if snapped
            immediately.
        """
        self.stop()
        self._end = float(end)
        self._formatter = formatter
        self._setter = setter
        self._on_step = on_step
        self._on_finished = on_finished

        if duration_ms is None:
            dur = motion_duration(self._duration_token)
        else:
            dur = 0 if is_reduce_motion() else max(0, int(duration_ms))

        if not number_animations_enabled() or dur <= 0 or float(start) == float(end):
            self._snap_to_end()
            return False

        self._stopped_manually = False
        self._animation.setDuration(dur)
        self._animation.setStartValue(float(start))
        self._animation.setEndValue(float(end))
        self._animation.start()
        return True

    def stop(self) -> None:
        """Stop any running tween without invoking ``on_finished``."""
        if self.running:
            self._stopped_manually = True
            self._animation.stop()

    def finish(self) -> None:
        """Jump immediately to the target value and invoke ``on_finished``."""
        if self.running:
            self._stopped_manually = True
            self._animation.stop()
            self._snap_to_end()

    def _snap_to_end(self) -> None:
        if self._setter is not None:
            self._setter(self._formatter(self._end))
        if self._on_step is not None:
            self._on_step(self._end)
        if self._on_finished is not None:
            self._on_finished()

    def _on_value_changed(self, value: object) -> None:
        num = float(value)  # type: ignore[arg-type]
        if self._setter is not None:
            self._setter(self._formatter(num))
        if self._on_step is not None:
            self._on_step(num)

    def _on_animation_finished(self) -> None:
        if self._stopped_manually:
            return
        self._snap_to_end()


def animate_number(
    start: float,
    end: float,
    setter: Callable[[str], None],
    formatter: Callable[[float], str] = str,
    *,
    parent: QObject | None = None,
    on_step: Callable[[float], None] | None = None,
    on_finished: Callable[[], None] | None = None,
    duration_ms: int | None = None,
) -> NumberTween | None:
    """Animate a displayed number from *start* to *end* over ``dur-base``.

    Returns the running :class:`NumberTween`, or ``None`` when motion is
    disabled or the value is unchanged (in which case *setter* is called
    synchronously with the formatted *end* value).
    """
    if (
        not number_animations_enabled()
        or float(start) == float(end)
        or (duration_ms is not None and duration_ms <= 0)
    ):
        setter(formatter(float(end)))
        if on_step is not None:
            on_step(float(end))
        if on_finished is not None:
            on_finished()
        return None

    tween = NumberTween(parent=parent)
    started = tween.start(
        start,
        end,
        formatter,
        setter,
        on_step=on_step,
        on_finished=on_finished,
        duration_ms=duration_ms,
    )
    return tween if started else None
