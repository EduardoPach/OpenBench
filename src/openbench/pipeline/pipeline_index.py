# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

"""Static index of pipeline classes.

This module intentionally has **zero heavy imports** (it only depends on
``openbench.types``). It maps every registered pipeline class name to a tuple
of ``(reference_string, PipelineType)`` where the reference string has the form
``"module.path:ClassName"``.

The index lets the :class:`~openbench.pipeline.pipeline_registry.PipelineRegistry`
answer listing/metadata queries (``list_pipelines``, ``get_pipeline_type``,
alias descriptions, the CLI ``summary`` command, help-text generation, ...)
without importing the pipeline implementation modules — which pull in heavy
optional dependencies such as NeMo, torch, coremltools and various vendor SDKs.

A pipeline module is only imported when a pipeline is actually resolved or
created (see ``PipelineRegistry.get_pipeline_class`` / ``create_pipeline``).

This duplicates a little information that also lives on the pipeline classes
themselves (their ``pipeline_type``), which is the standard trade-off for an
entry-points-style lazy registry. Keep this index in sync when adding, moving,
or removing a pipeline class. It is validated against the live classes by the
test suite.
"""

from ..types import PipelineType


# class name -> ("module.path:ClassName", PipelineType)
PIPELINE_INDEX: dict[str, tuple[str, PipelineType]] = {
    "AWSTranscribePipeline": (
        "openbench.pipeline.diarization.aws:AWSTranscribePipeline",
        PipelineType.DIARIZATION,
    ),
    "ArgmaxOpenSourceDiarizationPipeline": (
        "openbench.pipeline.diarization.diarization_argmax_oss:ArgmaxOpenSourceDiarizationPipeline",
        PipelineType.DIARIZATION,
    ),
    "DeepgramDiarizationPipeline": (
        "openbench.pipeline.diarization.diarization_deepgram:DeepgramDiarizationPipeline",
        PipelineType.DIARIZATION,
    ),
    "ElevenLabsDiarizationPipeline": (
        "openbench.pipeline.diarization.elevenlabs:ElevenLabsDiarizationPipeline",
        PipelineType.DIARIZATION,
    ),
    "NeMoSortformerPipeline": (
        "openbench.pipeline.diarization.nemo.sortformer_pipeline:NeMoSortformerPipeline",
        PipelineType.DIARIZATION,
    ),
    "PicovoicePipeline": (
        "openbench.pipeline.diarization.picovoice:PicovoicePipeline",
        PipelineType.DIARIZATION,
    ),
    "PyAnnotePipeline": (
        "openbench.pipeline.diarization.pyannote.pipeline:PyAnnotePipeline",
        PipelineType.DIARIZATION,
    ),
    "PyannoteApiPipeline": (
        "openbench.pipeline.diarization.pyannote_api:PyannoteApiPipeline",
        PipelineType.DIARIZATION,
    ),
    "SpeakerKitPipeline": (
        "openbench.pipeline.diarization.speakerkit:SpeakerKitPipeline",
        PipelineType.DIARIZATION,
    ),
    "SpeechAnalyzerPipeline": (
        "openbench.pipeline.transcription.apple_speech_analyzer:SpeechAnalyzerPipeline",
        PipelineType.TRANSCRIPTION,
    ),
    "ArgmaxOpenSourceTranscriptionPipeline": (
        "openbench.pipeline.transcription.transcription_argmax_oss:ArgmaxOpenSourceTranscriptionPipeline",
        PipelineType.TRANSCRIPTION,
    ),
    "AssemblyAITranscriptionPipeline": (
        "openbench.pipeline.transcription.transcription_assemblyai:AssemblyAITranscriptionPipeline",
        PipelineType.TRANSCRIPTION,
    ),
    "DeepgramTranscriptionPipeline": (
        "openbench.pipeline.transcription.transcription_deepgram:DeepgramTranscriptionPipeline",
        PipelineType.TRANSCRIPTION,
    ),
    "ElevenLabsTranscriptionPipeline": (
        "openbench.pipeline.transcription.transcription_elevenlabs:ElevenLabsTranscriptionPipeline",
        PipelineType.TRANSCRIPTION,
    ),
    "GroqTranscriptionPipeline": (
        "openbench.pipeline.transcription.transcription_groq:GroqTranscriptionPipeline",
        PipelineType.TRANSCRIPTION,
    ),
    "NeMoTranscriptionPipeline": (
        "openbench.pipeline.transcription.transcription_nemo:NeMoTranscriptionPipeline",
        PipelineType.TRANSCRIPTION,
    ),
    "OpenAITranscriptionPipeline": (
        "openbench.pipeline.transcription.transcription_openai:OpenAITranscriptionPipeline",
        PipelineType.TRANSCRIPTION,
    ),
    "WhisperOSSTranscriptionPipeline": (
        "openbench.pipeline.transcription.transcription_oss_whisper:WhisperOSSTranscriptionPipeline",
        PipelineType.TRANSCRIPTION,
    ),
    "PyannoteTranscriptionPipeline": (
        "openbench.pipeline.transcription.transcription_pyannote:PyannoteTranscriptionPipeline",
        PipelineType.TRANSCRIPTION,
    ),
    "WhisperKitProTranscriptionPipeline": (
        "openbench.pipeline.transcription.transcription_whisperkitpro:WhisperKitProTranscriptionPipeline",
        PipelineType.TRANSCRIPTION,
    ),
    "NeMoMTParakeetPipeline": (
        "openbench.pipeline.orchestration.nemo.orchestration_mt_parakeet:NeMoMTParakeetPipeline",
        PipelineType.ORCHESTRATION,
    ),
    "ArgmaxOpenSourceOrchestrationPipeline": (
        "openbench.pipeline.orchestration.orchestration_argmax_oss:ArgmaxOpenSourceOrchestrationPipeline",
        PipelineType.ORCHESTRATION,
    ),
    "DeepgramOrchestrationPipeline": (
        "openbench.pipeline.orchestration.orchestration_deepgram:DeepgramOrchestrationPipeline",
        PipelineType.ORCHESTRATION,
    ),
    "ElevenLabsOrchestrationPipeline": (
        "openbench.pipeline.orchestration.orchestration_elevenlabs:ElevenLabsOrchestrationPipeline",
        PipelineType.ORCHESTRATION,
    ),
    "OpenAIOrchestrationPipeline": (
        "openbench.pipeline.orchestration.orchestration_openai:OpenAIOrchestrationPipeline",
        PipelineType.ORCHESTRATION,
    ),
    "PyannoteOrchestrationPipeline": (
        "openbench.pipeline.orchestration.orchestration_pyannote:PyannoteOrchestrationPipeline",
        PipelineType.ORCHESTRATION,
    ),
    "WhisperKitProOrchestrationPipeline": (
        "openbench.pipeline.orchestration.orchestration_whisperkitpro:WhisperKitProOrchestrationPipeline",
        PipelineType.ORCHESTRATION,
    ),
    "WhisperXPipeline": (
        "openbench.pipeline.orchestration.whisperx:WhisperXPipeline",
        PipelineType.ORCHESTRATION,
    ),
    "ArgmaxOpenSourceSpeechGenerationPipeline": (
        "openbench.pipeline.speech_generation.speech_generation_argmax_oss:ArgmaxOpenSourceSpeechGenerationPipeline",
        PipelineType.SPEECH_GENERATION,
    ),
    "AssemblyAIStreamingPipeline": (
        "openbench.pipeline.streaming_transcription.assemblyai:AssemblyAIStreamingPipeline",
        PipelineType.STREAMING_TRANSCRIPTION,
    ),
    "DeepgramStreamingPipeline": (
        "openbench.pipeline.streaming_transcription.deepgram:DeepgramStreamingPipeline",
        PipelineType.STREAMING_TRANSCRIPTION,
    ),
    "FireworksStreamingPipeline": (
        "openbench.pipeline.streaming_transcription.fireworks:FireworksStreamingPipeline",
        PipelineType.STREAMING_TRANSCRIPTION,
    ),
    "GladiaStreamingPipeline": (
        "openbench.pipeline.streaming_transcription.gladia:GladiaStreamingPipeline",
        PipelineType.STREAMING_TRANSCRIPTION,
    ),
    "OpenAIStreamingPipeline": (
        "openbench.pipeline.streaming_transcription.openai:OpenAIStreamingPipeline",
        PipelineType.STREAMING_TRANSCRIPTION,
    ),
}
