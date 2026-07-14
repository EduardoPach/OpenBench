# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

"""Diarization pipelines with lazy (PEP 562) imports.

Concrete pipeline modules (which pull in heavy optional dependencies) are
imported on demand the first time a name is accessed.
"""

import importlib
from typing import TYPE_CHECKING


# Public name -> module that defines it. Accessing the name imports that module.
_LAZY_IMPORTS: dict[str, str] = {
    "AWSTranscribeConfig": "openbench.pipeline.diarization.aws",
    "AWSTranscribePipeline": "openbench.pipeline.diarization.aws",
    "ArgmaxOpenSourceDiarizationConfig": "openbench.pipeline.diarization.diarization_argmax_oss",
    "ArgmaxOpenSourceDiarizationPipeline": "openbench.pipeline.diarization.diarization_argmax_oss",
    "ArgmaxOpenSourceDiarizePipelineInput": "openbench.pipeline.diarization.diarization_argmax_oss",
    "DeepgramDiarizationPipeline": "openbench.pipeline.diarization.diarization_deepgram",
    "DeepgramDiarizationPipelineConfig": "openbench.pipeline.diarization.diarization_deepgram",
    "DiarizationAnnotation": "openbench.pipeline_prediction",
    "DiarizationOutput": "openbench.pipeline.diarization.common",
    "DiarizationPipelineConfig": "openbench.pipeline.diarization.common",
    "ElevenLabsDiarizationPipeline": "openbench.pipeline.diarization.elevenlabs",
    "ElevenLabsDiarizationPipelineConfig": "openbench.pipeline.diarization.elevenlabs",
    "NeMoSortformerPipeline": "openbench.pipeline.diarization.nemo.sortformer_pipeline",
    "NeMoSortformerPipelineConfig": "openbench.pipeline.diarization.nemo.sortformer_pipeline",
    "OracleSegmenterInference": "openbench.pipeline.diarization.pyannote.oracle_inference",
    "OracleSpeakerDiarization": "openbench.pipeline.diarization.pyannote.oracle_diarizer",
    "PicovoicePipeline": "openbench.pipeline.diarization.picovoice",
    "PicovoicePipelineConfig": "openbench.pipeline.diarization.picovoice",
    "PyAnnotePipeline": "openbench.pipeline.diarization.pyannote.pipeline",
    "PyAnnotePipelineConfig": "openbench.pipeline.diarization.pyannote.pipeline",
    "PyannoteApiConfig": "openbench.pipeline.diarization.pyannote_api",
    "PyannoteApiPipeline": "openbench.pipeline.diarization.pyannote_api",
    "SpeakerKitPipeline": "openbench.pipeline.diarization.speakerkit",
    "SpeakerKitPipelineConfig": "openbench.pipeline.diarization.speakerkit",
}


def __getattr__(name: str) -> object:
    module_path = _LAZY_IMPORTS.get(name)
    if module_path is not None:
        return getattr(importlib.import_module(module_path), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_IMPORTS))


if TYPE_CHECKING:  # pragma: no cover - import-time type hints only
    from ...pipeline_prediction import DiarizationAnnotation
    from .aws import AWSTranscribeConfig, AWSTranscribePipeline
    from .common import DiarizationOutput, DiarizationPipelineConfig
    from .diarization_argmax_oss import (
        ArgmaxOpenSourceDiarizationConfig,
        ArgmaxOpenSourceDiarizationPipeline,
        ArgmaxOpenSourceDiarizePipelineInput,
    )
    from .diarization_deepgram import DeepgramDiarizationPipeline, DeepgramDiarizationPipelineConfig
    from .elevenlabs import ElevenLabsDiarizationPipeline, ElevenLabsDiarizationPipelineConfig
    from .nemo.sortformer_pipeline import NeMoSortformerPipeline, NeMoSortformerPipelineConfig
    from .picovoice import PicovoicePipeline, PicovoicePipelineConfig
    from .pyannote.oracle_diarizer import OracleSpeakerDiarization
    from .pyannote.oracle_inference import OracleSegmenterInference
    from .pyannote.pipeline import PyAnnotePipeline, PyAnnotePipelineConfig
    from .pyannote_api import PyannoteApiConfig, PyannoteApiPipeline
    from .speakerkit import SpeakerKitPipeline, SpeakerKitPipelineConfig


__all__ = sorted(_LAZY_IMPORTS)
