# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

"""Speech generation pipelines with lazy (PEP 562) imports.

Concrete pipeline modules (which pull in heavy optional dependencies) are
imported on demand the first time a name is accessed.
"""

import importlib
from typing import TYPE_CHECKING


# Public name -> module that defines it. Accessing the name imports that module.
_LAZY_IMPORTS: dict[str, str] = {
    "ArgmaxOpenSourceSpeechGenerationConfig": "openbench.pipeline.speech_generation.speech_generation_argmax_oss",
    "ArgmaxOpenSourceSpeechGenerationPipeline": "openbench.pipeline.speech_generation.speech_generation_argmax_oss",
}


def __getattr__(name: str) -> object:
    module_path = _LAZY_IMPORTS.get(name)
    if module_path is not None:
        return getattr(importlib.import_module(module_path), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_IMPORTS))


if TYPE_CHECKING:  # pragma: no cover - import-time type hints only
    from .speech_generation_argmax_oss import (
        ArgmaxOpenSourceSpeechGenerationConfig,
        ArgmaxOpenSourceSpeechGenerationPipeline,
    )


__all__ = sorted(_LAZY_IMPORTS)
