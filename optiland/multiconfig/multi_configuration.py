"""Multi-Configuration Module

This module provides the MultiConfiguration class for managing optical systems
with multiple configurations, such as zoom lenses.

Kramer Harrison, 2025
"""

from __future__ import annotations

import copy
import warnings
from typing import TYPE_CHECKING, Any, Literal

import matplotlib.pyplot as plt

from optiland.geometries.sag_error import _design_geometry
from optiland.utils import set_attr_by_path
from optiland.visualization import OpticViewer
from optiland.visualization.themes import get_active_theme

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

    from optiland.materials.base import BaseMaterial
    from optiland.multiconfig.analysis import MultiConfigAnalysis
    from optiland.optic import Optic
    from optiland.pickup import Pickup


class MultiConfiguration:
    """Manages multiple configurations of an optical system.

    This class holds a list of independent Optic instances, one for each
    configuration. It provides methods to create new configurations
    derived from a base configuration and link them using Pickups.

    Args:
        base_optic (Optic): The initial optical system (Configuration 0).

    Attributes:
        configurations (list[Optic]): The list of Optic instances.
    """

    # Aliases resolve straight to a dedicated setter; anything else is
    # treated as a generic dotted attribute path.
    _PROPERTY_ALIASES = {
        "radius": "set_radius",
        "thickness": "set_thickness",
        "conic": "set_conic",
        "material": "set_material",
    }

    # attr_type -> Optic.updater method name, for the standard properties.
    _STANDARD_UPDATERS = {
        "radius": "set_radius",
        "conic": "set_conic",
        "thickness": "set_thickness",
        "material": "set_material",
    }

    # Geometry attributes linked automatically when a configuration is
    # derived from a source: (attribute on the geometry, pickup attr_type).
    _LINKED_GEOMETRY_ATTRS = (
        ("radius", "radius"),
        ("k", "conic"),
        ("coefficients", "coefficients"),
    )

    def __init__(self, base_optic: Optic):
        self.configurations: list[Optic] = [base_optic]

    def add_configuration(self, source_config_idx: int = 0) -> Optic:
        """Creates a new configuration based on a source configuration.

        The new configuration is a deep copy of the source. By default,
        Pickups are added to the new configuration that link the radius,
        conic, aspheric (polynomial, Zernike, ...) coefficients, thickness
        and material of all its surfaces back to the source.
        This ensures that, initially, both configurations are identical
        and controlled by the source's variables.

        Pickups inherited from the source keep pointing at their real source
        configurations (the other configurations are not duplicated by the
        copy). An inherited pickup that drives the same surface attribute as
        one of the new links to the source is dropped, so every attribute
        has exactly one driver. Other inherited links are kept. This includes
        the material links: a material that the source picks up from
        configuration 0 is also picked up from configuration 0 here.

        Args:
            source_config_idx (int): The index of the configuration to copy.
                Defaults to 0.

        Returns:
            Optic: The new configuration instance.
        """
        source_optic = self.configurations[source_config_idx]
        # Map every other configuration to itself, so inherited cross-config
        # pickups keep their real source optic instead of a hidden copy.
        memo = {id(c): c for c in self.configurations if c is not source_optic}
        new_optic = copy.deepcopy(source_optic, memo)
        self.configurations.append(new_optic)

        # Link the new optic to the source optic
        pickups = new_optic.pickups.pickups
        num_inherited = len(pickups)
        self._link_configurations(source_optic, new_optic)

        # Drop inherited pickups superseded by a new link (one driver each).
        new_links = pickups[num_inherited:]
        linked = {(p.target_surface_idx, p.attr_type) for p in new_links}
        pickups[:] = [
            p
            for p in pickups[:num_inherited]
            if (p.target_surface_idx, p.attr_type) not in linked
        ] + new_links

        return new_optic

    def _link_configurations(self, source: Optic, target: Optic) -> None:
        """Internal method to link generic surface properties."""
        num_surfaces = len(source.surfaces)
        for i, surf_s in enumerate(source.surfaces):
            attr_types = [
                attr_type
                for geometry_attr, attr_type in self._LINKED_GEOMETRY_ATTRS
                if hasattr(_design_geometry(surf_s.geometry), geometry_attr)
            ]
            # Thickness is linked for every surface except the last.
            if i < num_surfaces - 1:
                attr_types.append("thickness")
            for attr_type in attr_types:
                target.pickups.add(i, attr_type, i, source_optic=source)

            # A material link inherited from the source stays the only driver.
            path = self._full_attribute_path(i, "material_post")
            if not any(p.attr_type == path for p in target.pickups.pickups):
                target.pickups.add(0, path, 0, source_optic=source)

    def _resolve_configs(self, configurations) -> tuple[list[int], bool]:
        """Expand "all" to explicit indices; report whether it was "all"."""
        if configurations == "all":
            return list(range(len(self.configurations))), True
        return configurations, False

    def _apply_across_configs(
        self,
        configs_to_update: list[int],
        all_selected: bool,
        set_value: Callable[[int], None],
        ensure_pickup: Callable[[int], None],
        remove_pickup: Callable[[int], None],
    ) -> None:
        """Shared update algorithm for both standard and generic properties.

        Configuration 0 always receives the value directly. Other
        configurations either stay linked to configuration 0 (when
        updating "all") or get an independent value with any existing
        link removed (when updating specific configurations).
        """
        for config_idx in configs_to_update:
            if config_idx == 0:
                set_value(0)
            elif all_selected:
                ensure_pickup(config_idx)
            else:
                remove_pickup(config_idx)
                set_value(config_idx)

    def set_property(
        self,
        value: Any,
        configurations: list[int] | Literal["all"] = "all",
        surface_index: int | None = None,
        attribute_path: str = None,
    ):
        """Set a property value across one or more configurations.

        Args:
            value: The value to set.
            configurations: A list of configuration indices to update, or "all"
                to update the base configuration and ensure links (pickups)
                exist (or are created) for other configurations.
            surface_index: The index of the surface to modify. If None, the
                property is assumed to be on the Optic itself.
            attribute_path: The dot-separated path to the attribute, or a
                known alias ('radius', 'thickness', 'conic', 'material').
        """
        alias_method = self._PROPERTY_ALIASES.get(attribute_path)
        if alias_method is not None:
            getattr(self, alias_method)(surface_index, value, configurations)
            return

        configs_to_update, all_selected = self._resolve_configs(configurations)
        self._apply_across_configs(
            configs_to_update,
            all_selected,
            set_value=lambda idx: self._set_generic_value(
                idx, surface_index, attribute_path, value
            ),
            ensure_pickup=lambda idx: self._ensure_generic_pickup(
                idx, 0, surface_index, attribute_path
            ),
            remove_pickup=lambda idx: self._remove_generic_pickup(
                idx, surface_index, attribute_path
            ),
        )

    def set_radius(
        self,
        surface_index: int,
        value: float,
        configurations: list[int] | Literal["all"] = "all",
    ):
        """Set the radius of a surface."""
        self._set_standard_property("radius", surface_index, value, configurations)

    def set_thickness(
        self,
        surface_index: int,
        value: float,
        configurations: list[int] | Literal["all"] = "all",
    ):
        """Set the thickness of a surface."""
        self._set_standard_property("thickness", surface_index, value, configurations)

    def set_conic(
        self,
        surface_index: int,
        value: float,
        configurations: list[int] | Literal["all"] = "all",
    ):
        """Set the conic constant of a surface."""
        self._set_standard_property("conic", surface_index, value, configurations)

    def set_material(
        self,
        surface_index: int,
        value: str | BaseMaterial,
        configurations: list[int] | Literal["all"] = "all",
    ):
        """Set the material of a surface."""
        self._set_standard_property("material", surface_index, value, configurations)

    def set_surface_property(
        self,
        surface_index: int,
        attribute_path: str,
        value: Any,
        configurations: list[int] | Literal["all"] = "all",
    ):
        """Convenience wrapper for set_property on a surface."""
        self.set_property(value, configurations, surface_index, attribute_path)

    def set_optic_property(
        self,
        attribute_path: str,
        value: Any,
        configurations: list[int] | Literal["all"] = "all",
    ):
        """Convenience wrapper for set_property on the optic."""
        self.set_property(value, configurations, None, attribute_path)

    def _set_standard_property(
        self,
        attr_type: str,
        surface_index: int | None,
        value: Any,
        configurations: list[int] | Literal["all"],
    ) -> None:
        """Internal helper for standard properties (radius, conic, etc).

        Thickness updates are preflighted across every selected
        configuration before any configuration is mutated: ``set_thickness``
        rejects folded/off-axis geometry, and without the preflight an
        earlier configuration would already have been changed when a later
        one raises, leaving the group partially updated.
        """
        configs_to_update, all_selected = self._resolve_configs(configurations)

        if attr_type == "thickness":
            from optiland.paraxial_path import require_global_z_geometry

            for config_idx in configs_to_update:
                require_global_z_geometry(
                    self.configurations[config_idx].surfaces,
                    f"multi-configuration set_thickness (configuration {config_idx})",
                )

        if attr_type == "material":
            # Materials are pointer-like objects, so they're linked via a
            # generic pickup on 'material_post' rather than a standard one.
            def ensure_pickup(idx: int) -> None:
                self._ensure_generic_pickup(idx, 0, surface_index, "material_post")

            def remove_pickup(idx: int) -> None:
                self._remove_generic_pickup(idx, surface_index, "material_post")
        else:

            def ensure_pickup(idx: int) -> None:
                self._ensure_pickup(idx, surface_index, attr_type)

            def remove_pickup(idx: int) -> None:
                self._remove_pickup(idx, surface_index, attr_type)

        self._apply_across_configs(
            configs_to_update,
            all_selected,
            set_value=lambda idx: self._apply_standard_value(
                idx, surface_index, attr_type, value
            ),
            ensure_pickup=ensure_pickup,
            remove_pickup=remove_pickup,
        )

    def _apply_standard_value(
        self, config_idx: int, surface_index: int, attr_type: str, value: Any
    ) -> None:
        optic = self.configurations[config_idx]
        method = getattr(optic.updater, self._STANDARD_UPDATERS[attr_type])
        method(value, surface_index)

    @staticmethod
    def _full_attribute_path(surface_index: int | None, path: str) -> str:
        if surface_index is None:
            return path
        return f"surfaces.surfaces[{surface_index}].{path}"

    def _set_generic_value(
        self, config_idx: int, surface_index: int | None, path: str, value: Any
    ) -> None:
        optic = self.configurations[config_idx]
        full_path = self._full_attribute_path(surface_index, path)
        set_attr_by_path(optic, full_path, value)

    def _find_pickup(
        self, config_idx: int, matches: Callable[[Pickup], bool]
    ) -> Pickup | None:
        return next(
            (p for p in self.configurations[config_idx].pickups.pickups if matches(p)),
            None,
        )

    def _remove_pickups(
        self, config_idx: int, matches: Callable[[Pickup], bool]
    ) -> None:
        pickups = self.configurations[config_idx].pickups.pickups
        pickups[:] = [p for p in pickups if not matches(p)]

    def _ensure_pickup(
        self, config_idx: int, surface_index: int, attr_type: str
    ) -> None:
        """Ensure a standard pickup exists linking to config 0."""
        source = self.configurations[0]

        def matches(p: Pickup) -> bool:
            return (
                p.target_surface_idx == surface_index
                and p.attr_type == attr_type
                and p.source_optic == source
            )

        if self._find_pickup(config_idx, matches) is not None:
            return

        self.configurations[config_idx].pickups.add(
            source_surface_idx=surface_index,
            attr_type=attr_type,
            target_surface_idx=surface_index,
            source_optic=source,
        )

    def _remove_pickup(
        self, config_idx: int, surface_index: int, attr_type: str
    ) -> None:
        """Remove a standard pickup."""
        self._remove_pickups(
            config_idx,
            lambda p: (
                p.target_surface_idx == surface_index and p.attr_type == attr_type
            ),
        )

    def _ensure_generic_pickup(
        self, config_idx: int, source_idx: int, surface_index: int | None, path: str
    ) -> None:
        """Ensure a generic pickup exists.

        For Generic Pickups:
        - target_surface_idx: surface_index
        - attr_type: path (e.g. 'geometry.coefficients[0]')
        """
        source_optic = self.configurations[source_idx]
        full_path = self._full_attribute_path(surface_index, path)

        def matches(p: Pickup) -> bool:
            return p.attr_type == full_path and p.source_optic == source_optic

        if self._find_pickup(config_idx, matches) is not None:
            return

        self.configurations[config_idx].pickups.add(
            source_surface_idx=0,  # Ignored for generic
            attr_type=full_path,
            target_surface_idx=0,  # Ignored for generic
            source_optic=source_optic,
        )

    def _remove_generic_pickup(
        self, config_idx: int, surface_index: int | None, path: str
    ) -> None:
        full_path = self._full_attribute_path(surface_index, path)
        self._remove_pickups(config_idx, lambda p: p.attr_type == full_path)
        if surface_index is not None:
            self._remove_enclosing_pickup(config_idx, surface_index, path)

    def _remove_enclosing_pickup(
        self, config_idx: int, surface_index: int, path: str
    ) -> None:
        """Remove the automatic link of the object that ``path`` lies in.

        One coefficient or one attribute of a material is only independent when
        the link of the whole coefficient array or material is removed too. The
        rest of the array or material keeps its current value.
        """
        if path.startswith("geometry.coefficients"):
            self._remove_pickup(config_idx, surface_index, "coefficients")
        elif path.startswith("material_post."):
            self._remove_generic_pickup(config_idx, surface_index, "material_post")
            # The link shared the material object of the source.
            surface = self.configurations[config_idx].surfaces[surface_index]
            surface.material_post = copy.deepcopy(surface.material_post)

    def current_config(self, index: int) -> Optic:
        """Returns the configuration at the given index."""
        return self.configurations[index]

    def to_dict(self) -> dict[str, Any]:
        """Convert the multi-configuration system to a dictionary.

        Each configuration is stored with :meth:`Optic.to_dict`. Pickups that
        link one configuration to another are listed in ``"links"`` as
        ``[config_index, pickup_index, source_config_index]``, because a
        single optic's dictionary can not name another optic.

        Returns:
            dict[str, Any]: The dictionary representation, with keys
            ``"version"``, ``"configurations"`` and ``"links"``.

        Raises:
            ValueError: If a pickup takes its value from an optic that is not
                one of the configurations.
        """
        index_of = {id(optic): i for i, optic in enumerate(self.configurations)}
        links: list[list[int]] = []
        for config_idx, optic in enumerate(self.configurations):
            for pickup_idx, pickup in enumerate(optic.pickups.pickups):
                if pickup.source_optic is optic:
                    continue
                source_idx = index_of.get(id(pickup.source_optic))
                if source_idx is None:
                    raise ValueError(
                        f"Pickup {pickup_idx} of configuration {config_idx} "
                        f"(attr_type={pickup.attr_type!r}) takes its value from "
                        "an optic that is not part of this MultiConfiguration; "
                        "the link can not be saved."
                    )
                links.append([config_idx, pickup_idx, source_idx])

        with warnings.catch_warnings():
            # The links are saved separately, so the warning of Optic.to_dict
            # about pickups from another optic does not apply here.
            warnings.filterwarnings(
                "ignore", message="A pickup of this optic takes its value"
            )
            configurations = [optic.to_dict() for optic in self.configurations]
        return {"version": 1, "configurations": configurations, "links": links}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MultiConfiguration:
        """Create a multi-configuration system from a dictionary.

        Every configuration is rebuilt with :meth:`Optic.from_dict`. The
        pickups listed in ``"links"`` are then restored with their source
        configuration and applied, in configuration order.

        Args:
            data (dict[str, Any]): The dictionary created by :meth:`to_dict`.

        Returns:
            MultiConfiguration: The restored multi-configuration system.

        Raises:
            ValueError: If the version is not supported, there is no
                configuration, or a link refers to a configuration or pickup
                that does not exist.
        """
        from optiland.optic import Optic
        from optiland.pickup import Pickup

        version = data.get("version", 1)
        if version != 1:
            raise ValueError(
                f"Unsupported MultiConfiguration data version: {version!r}."
            )
        config_data = data.get("configurations", [])
        if not config_data:
            raise ValueError("MultiConfiguration data has no configurations.")

        num_configs = len(config_data)
        links_by_config: list[dict[int, int]] = [{} for _ in range(num_configs)]
        for config_idx, pickup_idx, source_idx in data.get("links", []):
            if not (0 <= config_idx < num_configs and 0 <= source_idx < num_configs):
                raise ValueError(
                    f"Link {[config_idx, pickup_idx, source_idx]} refers to a "
                    f"configuration outside 0..{num_configs - 1}."
                )
            num_pickups = len(config_data[config_idx]["pickups"])
            if not 0 <= pickup_idx < num_pickups:
                raise ValueError(
                    f"Link {[config_idx, pickup_idx, source_idx]} refers to a "
                    f"pickup outside 0..{num_pickups - 1} of configuration "
                    f"{config_idx}."
                )
            links_by_config[config_idx][pickup_idx] = source_idx

        # Build each optic without its cross-configuration pickups, so they
        # are never applied as self-pickups while loading.
        optics = []
        for optic_data, links in zip(config_data, links_by_config, strict=True):
            local = dict(optic_data)
            local["pickups"] = [
                p for i, p in enumerate(optic_data["pickups"]) if i not in links
            ]
            optics.append(Optic.from_dict(local))

        # Put the linked pickups back at their original positions.
        restored = []
        for optic, optic_data, links in zip(
            optics, config_data, links_by_config, strict=True
        ):
            local_pickups = iter(optic.pickups.pickups)
            pickups = []
            for i, pickup_data in enumerate(optic_data["pickups"]):
                if i in links:
                    pickup = Pickup.from_dict(optic, pickup_data)
                    pickup.source_optic = optics[links[i]]
                    pickups.append(pickup)
                    restored.append(pickup)
                else:
                    pickups.append(next(local_pickups))
            optic.pickups.pickups = pickups

        for pickup in restored:
            pickup.apply()

        multiconfig = cls(optics[0])
        multiconfig.configurations.extend(optics[1:])
        return multiconfig

    def analyze(
        self,
        analysis_cls: Callable[..., Any],
        *args: Any,
        configurations: list[int] | Literal["all"] = "all",
        **kwargs: Any,
    ) -> MultiConfigAnalysis:
        """Run one analysis on several configurations.

        Calls ``analysis_cls(optic, *args, **kwargs)`` for each selected
        configuration, e.g. ``mc.analyze(SpotDiagram, num_rings=6)``.

        Args:
            analysis_cls: The analysis class (or any callable taking the
                optic as its first argument).
            *args: Positional arguments passed after the optic.
            configurations: The configuration indices to analyse, or "all".
            **kwargs: Keyword arguments passed to ``analysis_cls``.

        Returns:
            MultiConfigAnalysis: The results, one per configuration.
        """
        from optiland.multiconfig.analysis import MultiConfigAnalysis

        indices, _ = self._resolve_configs(configurations)
        results = [
            analysis_cls(self.configurations[i], *args, **kwargs) for i in indices
        ]
        return MultiConfigAnalysis(results, indices)

    def summary(self) -> pd.DataFrame:
        """Tabulate the configurations side by side.

        One column per configuration: EFL, F/#, image height, total track and
        EPD, then every property whose value differs between configurations.
        See :func:`optiland.multiconfig.summary.configuration_summary`.

        Returns:
            pandas.DataFrame: The summary table.
        """
        from optiland.multiconfig.summary import configuration_summary

        return configuration_summary(self)

    @staticmethod
    def _config_title(base_title: str | None, index: int) -> str:
        if base_title:
            return f"{base_title} (Config {index})"
        return f"Configuration {index}"

    @staticmethod
    def _as_axes_list(axes: Any, num_configs: int) -> list:
        if num_configs == 1:
            return [axes]
        if hasattr(axes, "flat"):
            return axes.flatten()
        return axes

    def draw(
        self,
        figsize: tuple[float, float] | None = None,
        sharex: bool = True,
        sharey: bool = True,
        **kwargs,
    ):
        """Draw the multi-configuration system.

        Args:
            figsize: The size of the figure for a SINGLE configuration.
                The total figure height will be scaled by the number of configs.
                If None, uses the active theme's default figsize.
            sharex: If True, share the x-axis limits and labels.
            sharey: If True, share the y-axis limits and labels.
            **kwargs: Additional arguments passed to OpticViewer.view().
        """
        theme = get_active_theme()
        params = theme.parameters

        if figsize is None:
            figsize = params["figure.figsize"]

        num_configs = len(self.configurations)
        total_height = figsize[1] * num_configs
        fig, axes = plt.subplots(
            nrows=num_configs,
            figsize=(figsize[0], total_height),
            sharex=sharex,
            sharey=sharey,
        )
        fig.set_facecolor(params["figure.facecolor"])
        axes = self._as_axes_list(axes, num_configs)

        base_title = kwargs.get("title")
        for i, (optic, ax) in enumerate(zip(self.configurations, axes, strict=False)):
            ax.set_facecolor(params["axes.facecolor"])

            plot_kwargs = kwargs.copy()
            plot_kwargs["title"] = self._config_title(base_title, i)

            OpticViewer(optic).view(ax=ax, **plot_kwargs)

        plt.tight_layout()
        return fig, axes
