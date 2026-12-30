"""The lens parameters that can differ between configurations.

Providers list and find the parameters of one kind on a lens. They are
registered by kind, so a new kind of parameter is a new provider.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from .providers import PoseProvider, SurfaceProvider, SystemProvider

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from optiland.optic import Optic

    from .model import Cell, ParameterKey

#: Variable types that write the same value as another type.
_VARIABLE_ALIASES = {
    "reciprocal_radius": "radius",
    "forbes_qbfs_coeff": "forbes_qnormalslope_coeff",
}
#: Entries of a variable definition that do not say what it changes.
_NOT_IDENTITY = ("type", "min_val", "max_val", "wavelength", "configuration")


class ConfigurableParameter(Protocol):
    """One value of a lens that a configuration can have for itself.

    Attributes:
        key: Identifies the parameter.
        label: Display name, without the surface number.
        unit: Display unit, may be empty.
    """

    key: ParameterKey
    label: str
    unit: str

    def read(self, optic: Optic) -> float:
        """Return the value in ``optic``."""
        ...

    def write(self, optic: Optic, value: float) -> None:
        """Store a value; the caller then runs ``optic.updater.update()``."""
        ...

    def variable(self) -> dict | None:
        """Return the optimizer variable without bounds, None if there is none."""
        ...

    def blocked_by(self, optic: Optic) -> str | None:
        """Say why the parameter cannot be a row, or return None."""
        ...


class ParameterProvider(Protocol):
    """Finds the parameters of one kind."""

    def parameters(self, optic: Optic) -> list[ConfigurableParameter]:
        """List the parameters of a lens."""
        ...

    def find(self, optic: Optic, key: ParameterKey) -> ConfigurableParameter | None:
        """Return the parameter with this key, None if the lens has none."""
        ...


_PROVIDERS: dict[str, ParameterProvider] = {}


def register_provider(kind: str, provider: ParameterProvider) -> None:
    """Add a kind of parameter.

    Args:
        kind: The ``kind`` of the keys that the provider answers.
        provider: The provider.

    Raises:
        ValueError: If the kind is taken.
    """
    if kind in _PROVIDERS:
        raise ValueError(f"The parameter kind {kind!r} already exists.")
    _PROVIDERS[kind] = provider


register_provider("surface", SurfaceProvider())
register_provider("pose", PoseProvider())
register_provider("system", SystemProvider())


def list_parameters(optic: Optic) -> list[ConfigurableParameter]:
    """List every parameter of a lens, blocked ones included."""
    return [p for provider in _PROVIDERS.values() for p in provider.parameters(optic)]


def find_parameter(optic: Optic, key: ParameterKey) -> ConfigurableParameter | None:
    """Return a parameter, None if this lens or program has none like it."""
    provider = _PROVIDERS.get(key.kind)
    return None if provider is None else provider.find(optic, key)


def usable_parameter(
    optic: Optic, key: ParameterKey
) -> tuple[ConfigurableParameter | None, str]:
    """Return a parameter that can be a row, or None and the reason."""
    parameter = find_parameter(optic, key)
    if parameter is None:
        return None, "The lens has no such value any more."
    reason = parameter.blocked_by(optic)
    return (None, reason) if reason else (parameter, "")


# ----------------------------------------------------------------------
# Columns
# ----------------------------------------------------------------------


def read_column(
    optic: Optic, keys: Iterable[ParameterKey]
) -> dict[ParameterKey, float]:
    """Read the values of rows from a lens; unusable rows are left out."""
    values = {}
    for key in keys:
        parameter, _ = usable_parameter(optic, key)
        if parameter is not None:
            values[key] = parameter.read(optic)
    return values


def apply_column(
    optic: Optic, column: Mapping[ParameterKey, Cell]
) -> dict[ParameterKey, str]:
    """Write a configuration to a lens and update it once.

    Args:
        optic: The lens. After an error it is partly changed.
        column: The cells of the configuration.

    Returns:
        The rows that were skipped, with the reason.

    Raises:
        ValueError: If the lens refuses a value.
    """
    skipped = {}
    # A radius turns a plane into a surface that has a conic constant.
    for key in sorted(column, key=lambda k: k.name != "radius"):
        parameter, reason = usable_parameter(optic, key)
        if parameter is None:
            skipped[key] = reason
        else:
            parameter.write(optic, column[key].value)
    optic.updater.update()
    return skipped


def same_variable(first: Mapping[str, Any], second: Mapping[str, Any]) -> bool:
    """Whether two optimizer variable definitions change the same value."""
    return _identity(first) == _identity(second)


def _identity(definition: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    kind = definition["type"]
    values = {
        # JSON turns the tuples of a coefficient index into lists.
        name: tuple(value) if isinstance(value, list) else value
        for name, value in definition.items()
        if name not in _NOT_IDENTITY and value is not None
    }
    return _VARIABLE_ALIASES.get(kind, kind), values
