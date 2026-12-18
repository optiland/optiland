"""Typed user preferences stored in the application's ``QSettings``.

Every preference is declared once as a :class:`Pref` and registered with
:func:`register_pref`. The Settings dialog builds itself from the registry, so
a feature adds a row by registering a ``Pref`` from its own module; nothing in
the dialog changes. Registration is idempotent and may happen at any time,
including after the dialog was created.

Values live under ``preferences/<key>`` in the settings file. A ``Pref`` can
name ``legacy_keys``: when the new key is missing and a legacy key holds a
value, the value is copied across once (the legacy key is left alone).

Example:
    >>> register_pref(
    ...     Pref("viewer/ray_count", int, 7, "Ray count", "viewer.rays", "Viewer")
    ... )
    >>> preferences().get("viewer/ray_count")
    7
"""

from __future__ import annotations

import importlib.util
import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QSettings, Signal

from optiland_gui.config import APPLICATION_NAME, ORGANIZATION_NAME

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

#: Section ids, in display order. Other section names are appended after these.
SECTIONS: tuple[str, ...] = ("Appearance", "Layout", "Viewer", "Compute", "Feedback")

#: Prefix of every preference key inside ``QSettings``.
STORAGE_PREFIX = "preferences"


@dataclass(frozen=True)
class Pref:
    """Declaration of one preference.

    Attributes:
        key: Unique key such as ``"appearance/theme"``.
        type: ``bool``, ``int``, ``float`` or ``str``.
        default: Value used when nothing is stored.
        label: Row label in the Settings dialog.
        help_key: Key into the help registry (rich tooltip); may be empty.
        section: Dialog section (see :data:`SECTIONS`).
        restart: ``True`` when the change only takes effect after a restart.
        choices: ``(value, label)`` pairs; the dialog shows a combo box.
        minimum: Lower bound for ``int`` and ``float`` values.
        maximum: Upper bound for ``int`` and ``float`` values.
        suffix: Unit text shown after a numeric value, for example ``" %"``.
        description: One-line explanation shown under the control.
        enabled_by: Key of a ``bool`` preference that enables this row.
        unavailable_reason: Returns a reason when the whole row must be
            disabled, or an empty string when it is usable.
        choice_reasons: Returns ``{value: reason}`` for choices that must be
            disabled; evaluated each time the dialog opens.
        legacy_keys: Old ``QSettings`` keys migrated into this preference.
        coerce: Converts a legacy value into a valid new value.
    """

    key: str
    type: type
    default: Any
    label: str
    help_key: str
    section: str
    restart: bool = False
    choices: tuple[tuple[Any, str], ...] = ()
    minimum: float | None = None
    maximum: float | None = None
    suffix: str = ""
    description: str = ""
    enabled_by: str = ""
    unavailable_reason: Callable[[], str] | None = None
    choice_reasons: Callable[[], Mapping[Any, str]] | None = None
    legacy_keys: tuple[str, ...] = ()
    coerce: Callable[[Any], Any] | None = None

    def normalize(self, value: Any) -> Any:
        """Return *value* converted to this preference's type and bounds.

        Args:
            value: Any raw value (for example a string read from an ini file).

        Returns:
            The converted value.

        Raises:
            ValueError: If *value* cannot be converted or is not one of
                :attr:`choices`.
        """
        if self.type is bool:
            if isinstance(value, str):
                value = value.strip().lower() in {"1", "true", "yes", "on"}
            value = bool(value)
        elif self.type in (int, float):
            value = self.type(value)
            if self.minimum is not None:
                value = max(self.type(self.minimum), value)
            if self.maximum is not None:
                value = min(self.type(self.maximum), value)
        else:
            value = str(value)
        if self.choices and value not in {v for v, _ in self.choices}:
            raise ValueError(f"{value!r} is not a valid value for {self.key!r}.")
        return value


@dataclass(frozen=True)
class SettingsAction:
    """A button row in the Settings dialog (not a stored value).

    Attributes:
        id: Unique id; the dialog looks the handler up under this name.
        section: Dialog section.
        label: Row label.
        button_text: Text on the button.
        description: One-line explanation shown under the button.
        confirm: Question asked before running; empty runs immediately.
    """

    id: str
    section: str
    label: str
    button_text: str
    description: str = ""
    confirm: str = ""


class _RegistryEvents(QObject):
    """Signals emitted when the registry grows."""

    registered = Signal(str)


_lock = threading.RLock()
_registry: dict[str, Pref] = {}
_actions: dict[str, SettingsAction] = {}
_events: _RegistryEvents | None = None


def registry_events() -> _RegistryEvents:
    """Return the object whose ``registered(str)`` signal fires on new rows."""
    global _events
    with _lock:
        if _events is None:
            _events = _RegistryEvents()
        return _events


def register_pref(pref: Pref) -> Pref:
    """Add *pref* to the registry (idempotent).

    Registering the same key again replaces the earlier declaration.

    Args:
        pref: The declaration.

    Returns:
        *pref*, so the call can wrap a module-level definition.
    """
    with _lock:
        known = _registry.get(pref.key) == pref
        _registry[pref.key] = pref
    if not known:
        registry_events().registered.emit(pref.key)
    return pref


def register_action(action: SettingsAction) -> SettingsAction:
    """Add a dialog button row (idempotent).

    Args:
        action: The declaration.

    Returns:
        *action*.
    """
    with _lock:
        known = _actions.get(action.id) == action
        _actions[action.id] = action
    if not known:
        registry_events().registered.emit(action.id)
    return action


def registered_prefs() -> list[Pref]:
    """Return every registered preference in registration order."""
    with _lock:
        return list(_registry.values())


def registered_actions() -> list[SettingsAction]:
    """Return every registered dialog action in registration order."""
    with _lock:
        return list(_actions.values())


def get_pref(key: str) -> Pref:
    """Return the declaration of *key*.

    Raises:
        KeyError: If *key* is not registered.
    """
    with _lock:
        return _registry[key]


class Preferences(QObject):
    """Read and write registered preferences.

    Attributes:
        changed: Emitted with the key after a stored value changed.
    """

    changed = Signal(str)

    def __init__(
        self, settings: QSettings | None = None, parent: QObject | None = None
    ) -> None:
        """Create the service.

        Args:
            settings: Backing store; defaults to the application's
                ``QSettings(ORGANIZATION_NAME, APPLICATION_NAME)``.
            parent: Optional Qt parent.
        """
        super().__init__(parent)
        self._settings = settings or QSettings(ORGANIZATION_NAME, APPLICATION_NAME)
        self._launch: dict[str, Any] = {}

    @staticmethod
    def _storage_key(key: str) -> str:
        return f"{STORAGE_PREFIX}/{key}"

    def _read(self, pref: Pref) -> Any:
        skey = self._storage_key(pref.key)
        if not self._settings.contains(skey):
            return self._migrate(pref)
        try:
            return pref.normalize(self._settings.value(skey))
        except (TypeError, ValueError):
            return pref.default

    def _migrate(self, pref: Pref) -> Any:
        """Copy the first usable legacy value into the new key."""
        for legacy in pref.legacy_keys:
            if not self._settings.contains(legacy):
                continue
            raw = self._settings.value(legacy)
            try:
                value = pref.normalize(pref.coerce(raw) if pref.coerce else raw)
            except (TypeError, ValueError):
                continue
            self._settings.setValue(self._storage_key(pref.key), value)
            return value
        return pref.default

    def get(self, key: str) -> Any:
        """Return the current value of *key*.

        Args:
            key: A registered preference key.

        Returns:
            The stored value, the migrated legacy value, or the default.

        Raises:
            KeyError: If *key* is not registered.
        """
        pref = get_pref(key)
        value = self._read(pref)
        if pref.restart:
            self._launch.setdefault(key, value)
        return value

    def set(self, key: str, value: Any) -> None:
        """Store *value* for *key* and emit :attr:`changed` if it differs.

        Args:
            key: A registered preference key.
            value: The new value; converted and clamped to the declared type.

        Raises:
            KeyError: If *key* is not registered.
            ValueError: If *value* is not valid for the preference.
        """
        pref = get_pref(key)
        new = pref.normalize(value)
        old = self.get(key)
        self._settings.setValue(self._storage_key(key), new)
        if new != old:
            self.changed.emit(key)

    def reset(self, key: str) -> None:
        """Restore the default of *key*."""
        self.set(key, get_pref(key).default)

    def launch_value(self, key: str) -> Any:
        """Return the value *key* had when the application started.

        Used to decide whether a restart-only preference still needs one.
        """
        self.get(key)
        return self._launch.get(key, self.get(key))

    def restart_pending(self) -> list[str]:
        """Return keys of restart preferences changed since launch."""
        return [
            p.key
            for p in registered_prefs()
            if p.restart and self.get(p.key) != self.launch_value(p.key)
        ]

    def settings(self) -> QSettings:
        """Return the backing ``QSettings``."""
        return self._settings


_instance: Preferences | None = None


def preferences() -> Preferences:
    """Return the process-wide :class:`Preferences` service."""
    global _instance
    with _lock:
        if _instance is None:
            _instance = Preferences()
        return _instance


def set_preferences(instance: Preferences | None) -> None:
    """Replace the process-wide service (tests use this for isolation).

    Args:
        instance: The service to use, or ``None`` to create a default lazily.
    """
    global _instance
    with _lock:
        _instance = instance


# --------------------------------------------------------------------------
# Built-in preferences
# --------------------------------------------------------------------------


def _torch_reason() -> Mapping[Any, str]:
    """Disable the PyTorch backend when torch cannot be imported."""
    if importlib.util.find_spec("torch") is None:
        return {"torch": "PyTorch is not installed (pip install optiland[torch])."}
    return {}


def _coerce_legacy_theme(value: Any) -> str:
    """Map an old theme value (name or QSS path) to ``dark``/``light``."""
    text = str(value).lower()
    if "light" in text:
        return "light"
    if "dark" in text:
        return "dark"
    raise ValueError(f"Unrecognized legacy theme {value!r}.")


_CPUS = max(1, os.cpu_count() or 1)

THEME = Pref(
    "appearance/theme",
    str,
    "dark",
    "Theme",
    "settings.theme",
    "Appearance",
    choices=(("dark", "Dark"), ("light", "Light"), ("system", "Follow system")),
    description="Follow system uses your operating system's light or dark setting.",
    legacy_keys=("theme", "Appearance/theme"),
    coerce=_coerce_legacy_theme,
)
DENSITY = Pref(
    "appearance/density",
    str,
    "comfortable",
    "Density",
    "settings.density",
    "Appearance",
    choices=(("comfortable", "Comfortable"), ("compact", "Compact")),
    description="Spacing and control height. Compact fits more on small screens.",
)
INTERFACE_ZOOM = Pref(
    "appearance/interface_zoom",
    int,
    100,
    "Interface zoom",
    "settings.interface_zoom",
    "Appearance",
    restart=True,
    minimum=90,
    maximum=150,
    suffix=" %",
    description="Scales the whole interface.",
)
REDUCE_MOTION = Pref(
    "appearance/reduce_motion",
    bool,
    False,
    "Reduce motion",
    "settings.reduce_motion",
    "Appearance",
    description="Turns off animations and transitions.",
)
SHOW_HOME = Pref(
    "layout/show_home_on_launch",
    bool,
    True,
    "Show Home on launch",
    "settings.show_home",
    "Layout",
)
SIZE_CLASS = Pref(
    "layout/size_class",
    str,
    "auto",
    "Size class",
    "settings.size_class",
    "Layout",
    choices=(
        ("auto", "Auto"),
        ("compact", "Compact"),
        ("regular", "Regular"),
        ("wide", "Wide"),
    ),
    description="Which layout set to use for the window size.",
    unavailable_reason=lambda: "Adaptive layouts arrive in a later release.",
)
BACKEND = Pref(
    "compute/backend",
    str,
    "numpy",
    "Backend",
    "settings.backend",
    "Compute",
    restart=True,
    choices=(("numpy", "NumPy"), ("torch", "PyTorch")),
    description="Numerical backend for calculations.",
    choice_reasons=_torch_reason,
)
PRECISION = Pref(
    "compute/precision",
    str,
    "float64",
    "Precision",
    "settings.precision",
    "Compute",
    restart=True,
    choices=(("float64", "Double (float64)"), ("float32", "Single (float32)")),
    description="Applies to the PyTorch backend only.",
)
ANALYSIS_WORKERS = Pref(
    "compute/analysis_workers",
    int,
    1,
    "Analysis workers",
    "settings.analysis_workers",
    "Compute",
    minimum=1,
    maximum=_CPUS,
    description="Parallel workers for analyses.",
)
TOLERANCING_WORKERS = Pref(
    "compute/tolerancing_workers",
    int,
    1,
    "Tolerancing workers",
    "settings.tolerancing_workers",
    "Compute",
    minimum=1,
    maximum=_CPUS,
    description="Parallel workers for Monte Carlo tolerancing.",
)
COMPLETION_TOASTS = Pref(
    "feedback/completion_toasts",
    bool,
    True,
    "Completion toasts",
    "settings.completion_toasts",
    "Feedback",
    description="Show a notice when a long task finishes.",
)
REWARD_TOAST = Pref(
    "feedback/reward_toast",
    bool,
    True,
    "Optimization reward toast",
    "settings.reward_toast",
    "Feedback",
    description="Show the improvement after an optimization, with Undo.",
)
NUMBER_ANIMATIONS = Pref(
    "feedback/number_animations",
    bool,
    True,
    "Number animations",
    "settings.number_animations",
    "Feedback",
    description="Animate values when they change.",
)
AUTOSAVE_RECOVERY = Pref(
    "feedback/autosave_recovery",
    bool,
    True,
    "Autosave recovery",
    "settings.autosave_recovery",
    "Feedback",
    description="Keep a recovery copy of unsaved work.",
)
AUTOSAVE_INTERVAL = Pref(
    "feedback/autosave_interval_min",
    int,
    2,
    "Autosave interval",
    "settings.autosave_interval",
    "Feedback",
    minimum=1,
    maximum=30,
    suffix=" min",
    enabled_by="feedback/autosave_recovery",
)

RESET_LAYOUTS = SettingsAction(
    "reset_all_layouts",
    "Layout",
    "Layouts",
    "Reset all layouts",
    description="Deletes every saved layout and restores the default arrangement.",
    confirm="Delete all saved layouts and restore the default arrangement?",
)


def register_builtin_prefs() -> None:
    """Register the core preferences (idempotent)."""
    for pref in (
        THEME,
        DENSITY,
        INTERFACE_ZOOM,
        REDUCE_MOTION,
        SHOW_HOME,
        SIZE_CLASS,
        BACKEND,
        PRECISION,
        ANALYSIS_WORKERS,
        TOLERANCING_WORKERS,
        COMPLETION_TOASTS,
        REWARD_TOAST,
        NUMBER_ANIMATIONS,
        AUTOSAVE_RECOVERY,
        AUTOSAVE_INTERVAL,
    ):
        register_pref(pref)
    register_action(RESET_LAYOUTS)


register_builtin_prefs()


def read_interface_zoom(settings: QSettings | None = None) -> int:
    """Return the stored interface zoom in percent, without a ``QApplication``.

    Args:
        settings: Store to read; defaults to the application's settings.

    Returns:
        The zoom in percent, 100 when unset or invalid.
    """
    store = settings or QSettings(ORGANIZATION_NAME, APPLICATION_NAME)
    return Preferences(store).get(INTERFACE_ZOOM.key)
