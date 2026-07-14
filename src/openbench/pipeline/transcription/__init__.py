# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

"""Transcription pipelines with lazy (PEP 562) imports.

Concrete pipeline modules (which pull in heavy optional dependencies) are
imported on demand the first time a name is accessed.
"""

import importlib
from typing import TYPE_CHECKING


# Public name -> module that defines it. Accessing the name imports that module.
_LAZY_IMPORTS: dict[str, str] = {
    "TranscriptionOutput": "openbench.pipeline.transcription.common",
    "SpeechAnalyzerConfig": "openbench.pipeline.transcription.apple_speech_analyzer",
    "SpeechAnalyzerPipeline": "openbench.pipeline.transcription.apple_speech_analyzer",
    "ArgmaxOpenSourceTranscriptionConfig": "openbench.pipeline.transcription.transcription_argmax_oss",
    "ArgmaxOpenSourceTranscriptionPipeline": "openbench.pipeline.transcription.transcription_argmax_oss",
    "AssemblyAITranscriptionPipeline": "openbench.pipeline.transcription.transcription_assemblyai",
    "AssemblyAITranscriptionPipelineConfig": "openbench.pipeline.transcription.transcription_assemblyai",
    "DeepgramTranscriptionPipeline": "openbench.pipeline.transcription.transcription_deepgram",
    "DeepgramTranscriptionPipelineConfig": "openbench.pipeline.transcription.transcription_deepgram",
    "ElevenLabsTranscriptionPipeline": "openbench.pipeline.transcription.transcription_elevenlabs",
    "ElevenLabsTranscriptionPipelineConfig": "openbench.pipeline.transcription.transcription_elevenlabs",
    "GroqTranscriptionConfig": "openbench.pipeline.transcription.transcription_groq",
    "GroqTranscriptionPipeline": "openbench.pipeline.transcription.transcription_groq",
    "NeMoTranscriptionPipeline": "openbench.pipeline.transcription.transcription_nemo",
    "NeMoTranscriptionPipelineConfig": "openbench.pipeline.transcription.transcription_nemo",
    "OpenAITranscriptionPipeline": "openbench.pipeline.transcription.transcription_openai",
    "OpenAITranscriptionPipelineConfig": "openbench.pipeline.transcription.transcription_openai",
    "PyannoteTranscriptionPipeline": "openbench.pipeline.transcription.transcription_pyannote",
    "PyannoteTranscriptionPipelineConfig": "openbench.pipeline.transcription.transcription_pyannote",
    "WhisperKitProTranscriptionConfig": "openbench.pipeline.transcription.transcription_whisperkitpro",
    "WhisperKitProTranscriptionPipeline": "openbench.pipeline.transcription.transcription_whisperkitpro",
    "WhisperOSSTranscriptionPipeline": "openbench.pipeline.transcription.transcription_oss_whisper",
    "WhisperOSSTranscriptionPipelineConfig": "openbench.pipeline.transcription.transcription_oss_whisper",
}


def __getattr__(name: str) -> object:
    module_path = _LAZY_IMPORTS.get(name)
    if module_path is not None:
        return getattr(importlib.import_module(module_path), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_IMPORTS))


if TYPE_CHECKING:  # pragma: no cover - import-time type hints only
    from .apple_speech_analyzer import SpeechAnalyzerConfig, SpeechAnalyzerPipeline
    from .common import TranscriptionOutput
    from .transcription_argmax_oss import (
        ArgmaxOpenSourceTranscriptionConfig,
        ArgmaxOpenSourceTranscriptionPipeline,
    )
    from .transcription_assemblyai import AssemblyAITranscriptionPipeline, AssemblyAITranscriptionPipelineConfig
    from .transcription_deepgram import DeepgramTranscriptionPipeline, DeepgramTranscriptionPipelineConfig
    from .transcription_elevenlabs import ElevenLabsTranscriptionPipeline, ElevenLabsTranscriptionPipelineConfig
    from .transcription_groq import GroqTranscriptionConfig, GroqTranscriptionPipeline
    from .transcription_nemo import NeMoTranscriptionPipeline, NeMoTranscriptionPipelineConfig
    from .transcription_openai import OpenAITranscriptionPipeline, OpenAITranscriptionPipelineConfig
    from .transcription_oss_whisper import WhisperOSSTranscriptionPipeline, WhisperOSSTranscriptionPipelineConfig
    from .transcription_pyannote import PyannoteTranscriptionPipeline, PyannoteTranscriptionPipelineConfig
    from .transcription_whisperkitpro import WhisperKitProTranscriptionConfig, WhisperKitProTranscriptionPipeline


__all__ = sorted(_LAZY_IMPORTS)
