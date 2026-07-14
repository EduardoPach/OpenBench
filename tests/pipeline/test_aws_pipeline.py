# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

"""Tests for the AWS Transcribe diarization pipeline.

These tests run fully offline: ``boto3.client`` is monkeypatched with stubs so
no AWS credentials or network access are required. They cover
  * instantiation (the regression: ``build_pipeline`` was missing, making the
    class abstract and un-instantiable), and
  * a stubbed end-to-end call where the fake S3/Transcribe clients return a
    canned transcript that flows through ``parse_output`` to a
    ``DiarizationOutput``.

The live AWS path (real S3 upload + Transcribe job) is NOT exercised here and
cannot be verified without credentials.
"""

import json

import numpy as np
import pytest

from openbench.dataset.dataset_diarization import DiarizationSample
from openbench.pipeline.diarization import aws as aws_module
from openbench.pipeline.diarization.aws import (
    AWSTranscribeAPI,
    AWSTranscribeConfig,
    AWSTranscribePipeline,
)
from openbench.pipeline.diarization.common import DiarizationOutput
from openbench.pipeline_prediction import DiarizationAnnotation


# ---------------------------------------------------------------------------
# Stubs for boto3 clients
# ---------------------------------------------------------------------------

# A canned AWS Transcribe result payload with two speaker segments.
CANNED_TRANSCRIPT = {
    "results": {
        "speaker_labels": {
            "segments": [
                {"speaker_label": "spk_0", "start_time": "0.0", "end_time": "1.5"},
                {"speaker_label": "spk_1", "start_time": "1.5", "end_time": "3.0"},
            ]
        }
    }
}


class FakeS3Client:
    def __init__(self, transcript):
        self._transcript = transcript
        self.uploaded = []

    def upload_file(self, Filename, Bucket, Key):  # noqa: N803 (match boto3 kwargs)
        self.uploaded.append((Filename, Bucket, Key))

    def download_file(self, Bucket, Key, Filename):  # noqa: N803 (match boto3 kwargs)
        # Simulate downloading the transcript json to the requested local path.
        with open(Filename, "w") as f:
            json.dump(self._transcript, f)


class FakeTranscribeClient:
    def __init__(self):
        self.started_jobs = []

    def start_transcription_job(self, **kwargs):
        self.started_jobs.append(kwargs)
        return {}

    def get_transcription_job(self, TranscriptionJobName):  # noqa: N803
        return {"TranscriptionJob": {"TranscriptionJobStatus": "COMPLETED"}}


def make_fake_boto3_client(transcript=CANNED_TRANSCRIPT):
    """Return a ``boto3.client`` replacement plus a registry of created clients."""
    created = {}

    def fake_client(service_name, region_name=None, **kwargs):
        if service_name == "s3":
            client = FakeS3Client(transcript)
        elif service_name == "transcribe":
            client = FakeTranscribeClient()
        else:  # pragma: no cover - defensive
            raise ValueError(f"Unexpected service: {service_name}")
        created.setdefault(service_name, []).append(client)
        return client

    return fake_client, created


@pytest.fixture
def config():
    return AWSTranscribeConfig(
        bucket_name="test-bucket",
        region_name="us-east-2",
        max_speakers=30,
    )


@pytest.fixture
def diarization_sample():
    sample_rate = 16000
    waveform = np.zeros(sample_rate * 3, dtype=np.float32)
    return DiarizationSample(
        audio_name="fake_sample",
        waveform=waveform,
        sample_rate=sample_rate,
        reference=DiarizationAnnotation(),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_instantiation_without_credentials(config, monkeypatch):
    """The pipeline must instantiate without touching boto3 / AWS creds.

    This is the regression guard: previously ``build_pipeline`` was not
    implemented, so ``AWSTranscribePipeline(config)`` raised
    ``TypeError: Can't instantiate abstract class``.
    """

    # Fail loudly if instantiation constructs a boto3 client (it must be lazy).
    def boom(*args, **kwargs):
        raise AssertionError("boto3.client must not be called at instantiation time")

    monkeypatch.setattr(aws_module.boto3, "client", boom)

    pipeline = AWSTranscribePipeline(config)

    assert callable(pipeline.pipeline)
    assert isinstance(pipeline.api_client, AWSTranscribeAPI)
    # The API client stores the config but has not created any boto3 clients.
    assert pipeline.api_client.config is config


def test_from_dict_instantiation(monkeypatch):
    """The registry-style ``from_dict`` entry point should also work."""

    def boom(*args, **kwargs):
        raise AssertionError("boto3.client must not be called at instantiation time")

    monkeypatch.setattr(aws_module.boto3, "client", boom)

    pipeline = AWSTranscribePipeline.from_dict(
        {
            "bucket_name": "test-bucket",
            "region_name": "us-east-2",
            "max_speakers": 30,
        }
    )
    assert isinstance(pipeline, AWSTranscribePipeline)
    assert callable(pipeline.pipeline)


def test_end_to_end_stubbed(config, diarization_sample, monkeypatch, tmp_path):
    """A stubbed end-to-end call should flow through to a DiarizationOutput.

    Uses fake S3/Transcribe clients returning a canned transcript. Verifies the
    wiring parse_input -> pipeline -> parse_output, NOT real AWS behavior.
    """
    fake_client, created = make_fake_boto3_client()
    monkeypatch.setattr(aws_module.boto3, "client", fake_client)
    # Redirect the temp audio dir so we don't pollute the cwd.
    monkeypatch.setattr(aws_module, "TEMP_AUDIO_DIR", tmp_path / "audio_temp")

    pipeline = AWSTranscribePipeline(config)

    output = pipeline(diarization_sample)

    # Result type and content.
    assert isinstance(output, DiarizationOutput)
    prediction = output.prediction
    assert isinstance(prediction, DiarizationAnnotation)
    assert set(prediction.labels()) == {"spk_0", "spk_1"}
    assert sorted(prediction.timestamps_start.tolist()) == [0.0, 1.5]
    assert sorted(prediction.timestamps_end.tolist()) == [1.5, 3.0]

    # prediction_time is derived from the canned created/completed timestamps.
    assert output.prediction_time is not None
    assert output.prediction_time >= 0.0

    # The stubbed clients were actually used. Note the API creates a fresh set
    # of clients per operation, so search across all of them.
    assert any(c.uploaded for c in created["s3"]), "expected an S3 upload"
    assert any(c.started_jobs for c in created["transcribe"]), "expected a transcription job"

    # The temp audio file is cleaned up by parse_output.
    assert not pipeline._audio_path.exists()


def test_transcribe_job_settings(config, diarization_sample, monkeypatch, tmp_path):
    """max_speakers / bucket config should be forwarded into the AWS request."""
    fake_client, created = make_fake_boto3_client()
    monkeypatch.setattr(aws_module.boto3, "client", fake_client)
    monkeypatch.setattr(aws_module, "TEMP_AUDIO_DIR", tmp_path / "audio_temp")

    pipeline = AWSTranscribePipeline(config)
    pipeline(diarization_sample)

    started = [job for c in created["transcribe"] for job in c.started_jobs]
    assert len(started) == 1, "expected exactly one transcription job"
    job_kwargs = started[0]
    assert job_kwargs["OutputBucketName"] == "test-bucket"
    assert job_kwargs["Settings"]["ShowSpeakerLabels"] is True
    assert job_kwargs["Settings"]["MaxSpeakerLabels"] == 30
