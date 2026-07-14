# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

"""Streaming transcription pipelines with lazy (PEP 562) imports.

Concrete pipeline modules (which pull in heavy optional dependencies) are
imported on demand the first time a name is accessed.
"""

import importlib
from typing import TYPE_CHECKING


# Public name -> module that defines it. Accessing the name imports that module.
_LAZY_IMPORTS: dict[str, str] = {
    "AssemblyAIStreamingPipeline": "openbench.pipeline.streaming_transcription.assemblyai",
    "AssemblyAIStreamingPipelineConfig": "openbench.pipeline.streaming_transcription.assemblyai",
    "DeepgramStreamingPipeline": "openbench.pipeline.streaming_transcription.deepgram",
    "DeepgramStreamingPipelineConfig": "openbench.pipeline.streaming_transcription.deepgram",
    "FireworksStreamingPipeline": "openbench.pipeline.streaming_transcription.fireworks",
    "FireworksStreamingPipelineConfig": "openbench.pipeline.streaming_transcription.fireworks",
    "GladiaStreamingPipeline": "openbench.pipeline.streaming_transcription.gladia",
    "GladiaStreamingPipelineConfig": "openbench.pipeline.streaming_transcription.gladia",
    "OpenAIStreamingPipeline": "openbench.pipeline.streaming_transcription.openai",
    "OpenAIStreamingPipelineConfig": "openbench.pipeline.streaming_transcription.openai",
}


def __getattr__(name: str) -> object:
    module_path = _LAZY_IMPORTS.get(name)
    if module_path is not None:
        return getattr(importlib.import_module(module_path), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_IMPORTS))


if TYPE_CHECKING:  # pragma: no cover - import-time type hints only
    from .assemblyai import AssemblyAIStreamingPipeline, AssemblyAIStreamingPipelineConfig
    from .deepgram import DeepgramStreamingPipeline, DeepgramStreamingPipelineConfig
    from .fireworks import FireworksStreamingPipeline, FireworksStreamingPipelineConfig
    from .gladia import GladiaStreamingPipeline, GladiaStreamingPipelineConfig
    from .openai import OpenAIStreamingPipeline, OpenAIStreamingPipelineConfig


__all__ = sorted(_LAZY_IMPORTS)
