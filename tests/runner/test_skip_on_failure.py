# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

"""Tests for the runner's on_sample_failure ("raise" / "skip") behavior.

These are the first tests for ``openbench.runner``. They exercise the
BenchmarkRunner end-to-end (via ``run()``) with a module-level dummy pipeline
and an in-memory dataset, entirely offline. W&B is disabled and the per-pipeline
W&B logger is replaced with a no-op so the tests stay focused on the runner's
success/failure bookkeeping. Metrics are stubbed to an empty dict.

The dummy pipeline and dataset are defined at module level so they can be
pickled by ``multiprocessing`` for the parallel-mode test (spawn start method).
"""

from typing import Any, Callable

import numpy as np
import pytest

from openbench.dataset import DatasetConfig
from openbench.dataset.dataset_registry import DatasetRegistry
from openbench.dataset.dataset_transcription import TranscriptionSample
from openbench.pipeline.base import Pipeline, PipelineConfig, PipelineOutput
from openbench.pipeline_prediction import Transcript
from openbench.runner import BenchmarkConfig, BenchmarkRunner, WandbConfig
from openbench.runner.data_models import FailedSample
from openbench.types import PipelineType


# Audio name of the single sample the dummy pipeline is rigged to fail on.
FAILING_AUDIO_NAME = "sample_boom"
FAILURE_MESSAGE = "boom while transcribing"


class DummyTranscriptionPipeline(Pipeline):
    """A minimal transcription pipeline that succeeds on every sample except the
    one whose ``audio_name`` matches ``FAILING_AUDIO_NAME``, on which it raises."""

    _config_class = PipelineConfig
    pipeline_type = PipelineType.TRANSCRIPTION

    def build_pipeline(self) -> Callable[[TranscriptionSample], Transcript]:
        # Return a bound method (picklable) rather than a closure/lambda.
        return self._predict

    def parse_input(self, input_sample: TranscriptionSample) -> TranscriptionSample:
        return input_sample

    def _predict(self, sample: TranscriptionSample) -> Transcript:
        if sample.audio_name == FAILING_AUDIO_NAME:
            raise ValueError(FAILURE_MESSAGE)
        return Transcript.from_words_info(words=["hello", "world"])

    def parse_output(self, output: Transcript) -> PipelineOutput:
        return PipelineOutput(prediction=output)


class InMemoryDataset:
    """A tiny dataset implementing just what the runner needs: len/getitem/iter."""

    def __init__(self, samples: list[TranscriptionSample]) -> None:
        self._samples = samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> TranscriptionSample:
        return self._samples[idx]

    def __iter__(self):
        return iter(self._samples)


class NoOpWandbLogger:
    """Replacement for the real W&B logger; does nothing so tests stay offline
    and don't choke on empty metric/task tables."""

    def __init__(self, output_dir: str | None = None) -> None:  # noqa: D401 - signature parity
        pass

    def __call__(self, global_results: Any, task_results: Any, sample_results: Any) -> dict:
        return {}


def _make_sample(audio_name: str) -> TranscriptionSample:
    return TranscriptionSample(
        audio_name=audio_name,
        waveform=np.zeros(16000, dtype=np.float32),
        sample_rate=16000,
        reference=Transcript.from_words_info(words=["hello", "world"]),
        extra_info={},
    )


def _build_runner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    on_sample_failure: str,
    num_worker_processes: int | None = None,
) -> BenchmarkRunner:
    """Build a BenchmarkRunner wired for offline testing.

    - metrics stubbed to {} (keeps things focused and offline)
    - W&B disabled and its logger replaced by a no-op
    - dataset resolution returns our in-memory dataset
    """
    samples = [
        _make_sample("sample_ok_0"),
        _make_sample(FAILING_AUDIO_NAME),
        _make_sample("sample_ok_2"),
    ]
    dataset = InMemoryDataset(samples)

    # Empty metrics: keeps the test offline and avoids pulling in metric deps.
    monkeypatch.setattr(BenchmarkRunner, "_get_metrics", lambda self, pipeline: {})
    # Route dataset construction to our in-memory dataset regardless of config.
    monkeypatch.setattr(
        DatasetRegistry,
        "get_dataset_for_pipeline",
        classmethod(lambda cls, pipeline_type, config: dataset),
    )

    pipeline_config = PipelineConfig(out_dir=str(tmp_path), num_worker_processes=num_worker_processes)
    pipeline = DummyTranscriptionPipeline(pipeline_config)

    benchmark_config = BenchmarkConfig(
        wandb_config=WandbConfig(project_name="test-project", is_active=False),
        metrics={},
        datasets={"dummy": DatasetConfig(dataset_id="dummy/dataset")},
        on_sample_failure=on_sample_failure,
    )

    runner = BenchmarkRunner(config=benchmark_config, pipelines=[pipeline])
    # Swap the real W&B logger for a no-op (picklable, module-level class).
    runner.logger_map = {PipelineType.TRANSCRIPTION: NoOpWandbLogger}
    return runner


def test_default_raise_aborts_run(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Default behavior ("raise"): a failing sample aborts the whole run."""
    runner = _build_runner(monkeypatch, tmp_path, on_sample_failure="raise")

    # Sanity: default preserves prior behavior.
    assert runner.config.on_sample_failure == "raise"

    with pytest.raises(RuntimeError) as exc_info:
        runner.run()

    assert FAILURE_MESSAGE in str(exc_info.value)


def test_skip_records_failure_and_completes(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """ "skip" mode: the run completes, the failing sample is excluded from
    results and recorded in ``failed_samples`` with the right id and error."""
    runner = _build_runner(monkeypatch, tmp_path, on_sample_failure="skip")

    result = runner.run()

    # Two of the three samples succeed.
    assert len(result.sample_results) == 2
    succeeded_names = {r.audio_name for r in result.sample_results}
    assert succeeded_names == {"sample_ok_0", "sample_ok_2"}

    # Exactly one failure recorded, with the correct id/name/error.
    assert len(result.failed_samples) == 1
    failure = result.failed_samples[0]
    assert isinstance(failure, FailedSample)
    assert failure.sample_id == 1
    assert failure.audio_name == FAILING_AUDIO_NAME
    assert failure.pipeline_name == "DummyTranscriptionPipeline"
    assert FAILURE_MESSAGE in failure.error


def test_skip_parallel_mode(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """ "skip" mode in parallel (multiprocessing) execution: the pool must
    survive the failing sample and the failure is reported back."""
    runner = _build_runner(monkeypatch, tmp_path, on_sample_failure="skip", num_worker_processes=2)

    result = runner.run()

    assert len(result.sample_results) == 2
    assert {r.audio_name for r in result.sample_results} == {"sample_ok_0", "sample_ok_2"}

    assert len(result.failed_samples) == 1
    failure = result.failed_samples[0]
    assert failure.sample_id == 1
    assert failure.audio_name == FAILING_AUDIO_NAME
    assert FAILURE_MESSAGE in failure.error
