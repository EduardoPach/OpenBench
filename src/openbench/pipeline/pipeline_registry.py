# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

import importlib
from dataclasses import dataclass, field
from typing import Any, ClassVar

from ..types import PipelineType
from .base import Pipeline, PipelineConfig
from .pipeline_index import PIPELINE_INDEX


def _import_from_ref(ref: str, display_name: str) -> type[Pipeline]:
    """Import and return a pipeline class from a ``"module.path:ClassName"`` reference.

    Raises a clear :class:`ImportError` that names the pipeline and the failing
    module/dependency, so a missing optional dependency for a single pipeline
    doesn't surface as an opaque traceback.
    """
    module_path, _, class_name = ref.partition(":")
    try:
        module = importlib.import_module(module_path)
    except Exception as exc:  # noqa: BLE001 - re-raised with context below
        raise ImportError(
            f"Could not import pipeline '{display_name}' from module '{module_path}'. "
            f"This usually means an optional dependency for this pipeline is not installed. "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        return getattr(module, class_name)
    except AttributeError as exc:
        raise ImportError(
            f"Module '{module_path}' does not define pipeline class '{class_name}' "
            f"(required to resolve '{display_name}')."
        ) from exc


@dataclass
class PipelineAliasInfo:
    """Information about a pipeline alias.

    The pipeline class is resolved lazily: ``class_ref`` holds a
    ``"module.path:ClassName"`` reference and the underlying module is only
    imported when :attr:`pipeline_class` is accessed. Use
    :attr:`pipeline_class_name` when only the class name is needed (it never
    triggers an import).
    """

    default_config: dict[str, Any]
    description: str = ""
    pipeline_type: PipelineType | None = None
    class_ref: str | None = None
    _resolved_class: type[Pipeline] | None = field(default=None, repr=False, compare=False)

    @property
    def pipeline_class(self) -> type[Pipeline]:
        """Resolve (importing on demand) and return the pipeline class."""
        if self._resolved_class is None:
            self._resolved_class = _import_from_ref(self.class_ref, self.pipeline_class_name)
        return self._resolved_class

    @property
    def pipeline_class_name(self) -> str:
        """Return the pipeline class name without importing its module."""
        if self._resolved_class is not None:
            return self._resolved_class.__name__
        return self.class_ref.rsplit(":", 1)[-1]


class PipelineRegistry:
    """Registry for pipelines with support for aliases and default configurations.

    Resolution is lazy: listing/metadata queries are answered from a static
    index (:data:`~openbench.pipeline.pipeline_index.PIPELINE_INDEX`) without
    importing pipeline implementation modules. A pipeline module is imported
    only when a class is actually resolved or instantiated.
    """

    _pipelines: ClassVar[dict[str, type[Pipeline]]] = {}
    _aliases: ClassVar[dict[str, PipelineAliasInfo]] = {}

    @classmethod
    def register(cls, pipeline_class: type[Pipeline]) -> None:
        """Register a pipeline class by its class name.

        Called by the ``@register_pipeline`` decorator when a pipeline module is
        imported. Idempotent: re-registering the same class name is a no-op.
        """
        cls._pipelines[pipeline_class.__name__] = pipeline_class

    @classmethod
    def register_alias(
        cls,
        alias: str,
        pipeline: type[Pipeline] | str,
        default_config: dict[str, Any],
        description: str = "",
    ) -> None:
        """Register a pipeline alias with optional default configuration.

        ``pipeline`` may be either:

        * a pipeline class (eager registration, kept for backward compatibility), or
        * a class **name** string (lazy registration) whose module path and
          pipeline type are looked up from
          :data:`~openbench.pipeline.pipeline_index.PIPELINE_INDEX`. The module
          is not imported until the alias is actually resolved.
        """
        if isinstance(pipeline, str):
            class_name = pipeline
            if class_name not in PIPELINE_INDEX:
                raise ValueError(
                    f"Cannot register alias '{alias}': unknown pipeline class '{class_name}'. "
                    f"Add it to openbench.pipeline.pipeline_index.PIPELINE_INDEX."
                )
            class_ref, pipeline_type = PIPELINE_INDEX[class_name]
            resolved_class: type[Pipeline] | None = None
        else:
            class_name = pipeline.__name__
            class_ref = f"{pipeline.__module__}:{class_name}"
            pipeline_type = pipeline.pipeline_type
            resolved_class = pipeline

        # Prevent aliases from being the same as class names to avoid ambiguity
        if alias == class_name:
            raise ValueError(
                f"Alias '{alias}' cannot be the same as the pipeline class name '{class_name}'. "
                f"Please choose a different alias name."
            )

        # Check if alias already exists
        if alias in cls._aliases:
            raise ValueError(f"Alias '{alias}' is already registered.")

        info = PipelineAliasInfo(
            default_config=default_config,
            description=description,
            pipeline_type=pipeline_type,
            class_ref=class_ref,
        )
        info._resolved_class = resolved_class
        cls._aliases[alias] = info

    @classmethod
    def get_pipeline_class(cls, name: str) -> type[Pipeline]:
        """Get a pipeline class by name (class name or alias), importing on demand."""
        # First check if it's a registered alias
        if name in cls._aliases:
            return cls._aliases[name].pipeline_class

        # Then check if it's an already-imported pipeline class name
        if name in cls._pipelines:
            return cls._pipelines[name]

        # Finally fall back to the static index and import on demand
        if name in PIPELINE_INDEX:
            ref, _ = PIPELINE_INDEX[name]
            pipeline_class = _import_from_ref(ref, name)
            # `@register_pipeline` typically already populated `_pipelines` while
            # importing the module; make sure it's cached regardless.
            cls._pipelines.setdefault(name, pipeline_class)
            return pipeline_class

        raise ValueError(f"Unknown pipeline: {name}. Available: {cls.list_pipelines()}")

    @classmethod
    def create_pipeline(cls, name: str, config: dict[str, Any] | None = None) -> Pipeline:
        """Create a pipeline instance by name (class name or alias)."""
        pipeline_class = cls.get_pipeline_class(name)

        # Handle config merging for aliases
        if name in cls._aliases:
            # Start with default config
            final_config = cls._aliases[name].default_config.copy()
            # Override with provided config if any
            if config is not None:
                final_config.update(config)
        elif config is None:
            raise ValueError(
                f"No configuration provided for pipeline '{name}' and it's not a registered alias. "
                f"Please provide a configuration or use a registered alias with default config."
            )
        else:
            final_config = config

        # Create config instance using the pipeline's config class
        return pipeline_class.from_dict(final_config)

    @classmethod
    def get_pipeline_class_for_config(cls, config_type: type[PipelineConfig]) -> type[Pipeline]:
        """Return the registered Pipeline subclass whose `_config_class` is `config_type`.

        Lets a caller inspect a pipeline's type (e.g. `pipeline_type`) before
        paying the cost of instantiation.

        Note: this only considers pipeline classes that have already been
        imported. In practice a caller holding a typed config has already
        imported the module that defines both the config and its pipeline, so
        the pipeline is registered by then.
        """
        for pipeline_class in cls._pipelines.values():
            if pipeline_class._config_class is config_type:
                return pipeline_class
        raise ValueError(
            f"No registered pipeline has _config_class == {config_type.__name__}. "
            f"Registered configs: {[c._config_class.__name__ for c in cls._pipelines.values()]}"
        )

    @classmethod
    def create_pipeline_from_config(cls, config: PipelineConfig) -> Pipeline:
        """Instantiate the pipeline whose `_config_class` matches `type(config)`.

        Useful when a caller already has a typed config in hand (e.g. a metric
        that needs to spin up a transcription pipeline) and doesn't want to
        construct the Pipeline subclass directly.
        """
        return cls.get_pipeline_class_for_config(type(config))(config)

    @classmethod
    def get_pipeline_type(cls, name: str) -> PipelineType:
        """Get the pipeline type for a given pipeline name.

        Resolved from static metadata without importing the pipeline module.
        """
        if name in cls._aliases:
            info = cls._aliases[name]
            if info.pipeline_type is not None:
                return info.pipeline_type
            return info.pipeline_class.pipeline_type
        if name in PIPELINE_INDEX:
            return PIPELINE_INDEX[name][1]
        if name in cls._pipelines:
            return cls._pipelines[name].pipeline_type
        raise ValueError(f"Unknown pipeline: {name}. Available: {cls.list_pipelines()}")

    @classmethod
    def list_pipelines(cls) -> list[str]:
        """List all available pipeline names (class names and aliases)."""
        class_names = list(PIPELINE_INDEX.keys())
        # Include any eagerly-registered classes that aren't in the static index
        # (defensive; keeps behaviour correct if a class is registered directly).
        class_names.extend(name for name in cls._pipelines if name not in PIPELINE_INDEX)
        return class_names + list(cls._aliases.keys())

    @classmethod
    def list_pipelines_by_type(cls, pipeline_type: PipelineType) -> list[str]:
        """List pipeline names that match a specific pipeline type."""
        pipelines = []
        for name in cls.list_pipelines():
            if cls.get_pipeline_type(name) == pipeline_type:
                pipelines.append(name)
        return pipelines

    @classmethod
    def get_alias_info(cls, alias: str) -> PipelineAliasInfo:
        """Get the full info for a pipeline alias."""
        if alias not in cls._aliases:
            raise ValueError(f"Unknown pipeline alias: {alias}")
        return cls._aliases[alias]

    @classmethod
    def is_alias(cls, name: str) -> bool:
        """Check if a name is a registered alias."""
        return name in cls._aliases

    @classmethod
    def get_default_config(cls, name: str) -> dict[str, Any]:
        """Get the default configuration for a pipeline (if it's an alias)."""
        if name not in cls._aliases:
            raise ValueError(f"No default config available for pipeline: {name}")
        return cls._aliases[name].default_config.copy()
