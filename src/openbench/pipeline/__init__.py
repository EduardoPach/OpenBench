# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

"""Pipeline package with lazy (PEP 562) access to pipeline implementations.

Importing this package is cheap: it only imports the lightweight base classes,
the registry and the alias registrations (all of which avoid heavy optional
dependencies). Pipeline implementation classes (which pull in NeMo, torch,
coremltools, vendor SDKs, ...) are imported on demand the first time their name
is accessed, via the module-level ``__getattr__`` below.

Both of these keep working exactly as before::

    from openbench.pipeline import PyAnnotePipeline
    from openbench.pipeline.transcription import TranscriptionOutput
"""

import importlib
from typing import TYPE_CHECKING

# Importing pipeline_aliases registers all aliases as reference strings (it
# imports nothing heavy: no pipeline classes, no SDKs). It pulls in
# pipeline_registry itself, so import order here is not load-bearing.
from . import pipeline_aliases  # noqa: F401
from .base import PIPELINE_REGISTRY, Pipeline, PipelineConfig, PipelineOutput, register_pipeline
from .pipeline_registry import PipelineRegistry


# Mapping of every lazily-exported name -> the subpackage that defines it.
# Accessing the name imports that subpackage (which itself lazily imports the
# concrete module). This preserves `from openbench.pipeline import <Name>`.
_SUBPACKAGE_BY_NAME: dict[str, str] = {}


def _build_name_map() -> None:
    from . import (  # local import to read each subpackage's lazy export list
        diarization,
        orchestration,
        speech_generation,
        streaming_transcription,
        transcription,
    )

    for subpkg in (
        diarization,
        transcription,
        orchestration,
        streaming_transcription,
        speech_generation,
    ):
        for name in subpkg.__all__:
            _SUBPACKAGE_BY_NAME.setdefault(name, subpkg.__name__)


# Importing the subpackages here is cheap: their __init__ modules are lazy too
# (they only declare name -> module maps and a __getattr__). No heavy modules
# are imported until an actual pipeline name is accessed.
_build_name_map()


def __getattr__(name: str) -> object:
    subpkg = _SUBPACKAGE_BY_NAME.get(name)
    if subpkg is not None:
        module = importlib.import_module(subpkg)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_SUBPACKAGE_BY_NAME))


if TYPE_CHECKING:  # pragma: no cover - import-time type hints only
    from .diarization import *  # noqa: F401,F403
    from .orchestration import *  # noqa: F401,F403
    from .speech_generation import *  # noqa: F401,F403
    from .streaming_transcription import *  # noqa: F401,F403
    from .transcription import *  # noqa: F401,F403


__all__ = [
    "PIPELINE_REGISTRY",
    "Pipeline",
    "PipelineConfig",
    "PipelineOutput",
    "PipelineRegistry",
    "register_pipeline",
    *sorted(_SUBPACKAGE_BY_NAME),
]
