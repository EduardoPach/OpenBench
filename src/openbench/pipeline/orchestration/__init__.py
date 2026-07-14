# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

"""Orchestration (diarized-transcription) pipelines with lazy (PEP 562) imports.

Concrete pipeline modules (which pull in heavy optional dependencies) are
imported on demand the first time a name is accessed.
"""

import importlib
from typing import TYPE_CHECKING


# Public name -> module that defines it. Accessing the name imports that module.
_LAZY_IMPORTS: dict[str, str] = {
    "ArgmaxOpenSourceOrchestrationConfig": "openbench.pipeline.orchestration.orchestration_argmax_oss",
    "ArgmaxOpenSourceOrchestrationPipeline": "openbench.pipeline.orchestration.orchestration_argmax_oss",
    "DeepgramOrchestrationPipeline": "openbench.pipeline.orchestration.orchestration_deepgram",
    "DeepgramOrchestrationPipelineConfig": "openbench.pipeline.orchestration.orchestration_deepgram",
    "ElevenLabsOrchestrationPipeline": "openbench.pipeline.orchestration.orchestration_elevenlabs",
    "ElevenLabsOrchestrationPipelineConfig": "openbench.pipeline.orchestration.orchestration_elevenlabs",
    "NeMoMTParakeetPipeline": "openbench.pipeline.orchestration.nemo.orchestration_mt_parakeet",
    "NeMoMTParakeetPipelineConfig": "openbench.pipeline.orchestration.nemo.orchestration_mt_parakeet",
    "OpenAIOrchestrationPipeline": "openbench.pipeline.orchestration.orchestration_openai",
    "OpenAIOrchestrationPipelineConfig": "openbench.pipeline.orchestration.orchestration_openai",
    "PyannoteOrchestrationPipeline": "openbench.pipeline.orchestration.orchestration_pyannote",
    "PyannoteOrchestrationPipelineConfig": "openbench.pipeline.orchestration.orchestration_pyannote",
    "WhisperKitProOrchestrationConfig": "openbench.pipeline.orchestration.orchestration_whisperkitpro",
    "WhisperKitProOrchestrationPipeline": "openbench.pipeline.orchestration.orchestration_whisperkitpro",
    "WhisperXPipeline": "openbench.pipeline.orchestration.whisperx",
    "WhisperXPipelineConfig": "openbench.pipeline.orchestration.whisperx",
}


def __getattr__(name: str) -> object:
    module_path = _LAZY_IMPORTS.get(name)
    if module_path is not None:
        return getattr(importlib.import_module(module_path), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_IMPORTS))


if TYPE_CHECKING:  # pragma: no cover - import-time type hints only
    from .nemo.orchestration_mt_parakeet import NeMoMTParakeetPipeline, NeMoMTParakeetPipelineConfig
    from .orchestration_argmax_oss import (
        ArgmaxOpenSourceOrchestrationConfig,
        ArgmaxOpenSourceOrchestrationPipeline,
    )
    from .orchestration_deepgram import DeepgramOrchestrationPipeline, DeepgramOrchestrationPipelineConfig
    from .orchestration_elevenlabs import ElevenLabsOrchestrationPipeline, ElevenLabsOrchestrationPipelineConfig
    from .orchestration_openai import OpenAIOrchestrationPipeline, OpenAIOrchestrationPipelineConfig
    from .orchestration_pyannote import PyannoteOrchestrationPipeline, PyannoteOrchestrationPipelineConfig
    from .orchestration_whisperkitpro import WhisperKitProOrchestrationConfig, WhisperKitProOrchestrationPipeline
    from .whisperx import WhisperXPipeline, WhisperXPipelineConfig


__all__ = sorted(_LAZY_IMPORTS)
