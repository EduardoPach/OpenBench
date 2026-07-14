# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

"""Orchestration-level tests for the evaluate and inference CLI commands.

These tests stay fully offline and fast: real pipelines and the benchmark
runner are replaced with lightweight fakes so we exercise only the CLI
orchestration logic (which pipelines get built and handed to the runner, and
how unsupported pipeline types are rejected).
"""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import typer

from openbench.cli.commands.inference import get_dummy_sample
from openbench.metric import MetricOptions
from openbench.runner import BenchmarkConfig, BenchmarkResult, WandbConfig
from openbench.types import PipelineType


# The commands package re-exports the `evaluate`/`inference` *functions*, which
# shadow the submodules of the same name as package attributes. Import the real
# module objects via importlib so we can monkeypatch their module-level symbols.
evaluate_module = importlib.import_module("openbench.cli.commands.evaluate")
EvaluationConfig = evaluate_module.EvaluationConfig
run_config_file_mode = evaluate_module.run_config_file_mode


class _FakePipeline(SimpleNamespace):
    """Stand-in for a real pipeline. Carries just enough to satisfy the CLI."""


class _FakeRegistry:
    """Records every create_pipeline call and returns a fake pipeline."""

    created: list[_FakePipeline] = []

    @staticmethod
    def create_pipeline(name: str, config: dict | None = None) -> _FakePipeline:
        pipe = _FakePipeline(name=name, config=config or {}, pipeline_type=name)
        _FakeRegistry.created.append(pipe)
        return pipe


class _FakeRunner:
    """Stubbed BenchmarkRunner that records the pipelines it receives."""

    last_instance: "None | _FakeRunner" = None

    def __init__(self, config: BenchmarkConfig, pipelines: list) -> None:
        self.config = config
        self.pipelines = pipelines
        _FakeRunner.last_instance = self

    def run(self) -> BenchmarkResult:
        return BenchmarkResult(sample_results=[], task_results=[], global_results=[])


def _make_config(pipeline_config: dict[str, dict]) -> EvaluationConfig:
    """Build a minimal EvaluationConfig with an offline benchmark config."""
    benchmark_config = BenchmarkConfig(
        wandb_config=WandbConfig(project_name="test", is_active=False),
        metrics={MetricOptions.WER: {}},
        datasets={},
    )
    return EvaluationConfig(benchmark_config=benchmark_config, pipeline_config=pipeline_config)


@pytest.fixture
def patched_orchestration(monkeypatch):
    """Patch pipeline creation, the runner, and config loading with fakes."""
    _FakeRegistry.created = []
    _FakeRunner.last_instance = None
    monkeypatch.setattr(evaluate_module, "PipelineRegistry", _FakeRegistry)
    monkeypatch.setattr(evaluate_module, "BenchmarkRunner", _FakeRunner)
    return monkeypatch


class TestConfigFileMultiPipeline:
    """The config-file mode must build and run every pipeline in the config."""

    def test_two_pipeline_config_passes_both_to_runner(self, patched_orchestration, tmp_path):
        config = _make_config(
            {
                "PipelineA": {"foo": 1},
                "PipelineB": {"bar": 2},
            }
        )
        patched_orchestration.setattr(evaluate_module, "load_evaluation_config", lambda path, overrides: config)

        result = run_config_file_mode(
            evaluation_config_path=Path("dummy.yaml"),
            evaluation_config_overrides=None,
            output_dir=tmp_path,
            verbose=False,
        )

        # Both pipelines were created...
        assert [p.name for p in _FakeRegistry.created] == ["PipelineA", "PipelineB"]
        # ...and both were handed to the runner (not just the first).
        runner = _FakeRunner.last_instance
        assert runner is not None
        assert len(runner.pipelines) == 2
        assert [p.name for p in runner.pipelines] == ["PipelineA", "PipelineB"]
        assert isinstance(result, BenchmarkResult)

    def test_single_pipeline_config_still_works(self, patched_orchestration, tmp_path):
        config = _make_config({"PipelineA": {"foo": 1}})
        patched_orchestration.setattr(evaluate_module, "load_evaluation_config", lambda path, overrides: config)

        run_config_file_mode(
            evaluation_config_path=Path("dummy.yaml"),
            evaluation_config_overrides=None,
            output_dir=tmp_path,
            verbose=False,
        )

        runner = _FakeRunner.last_instance
        assert runner is not None
        assert len(runner.pipelines) == 1
        assert runner.pipelines[0].name == "PipelineA"

    def test_config_passed_through_to_create_pipeline(self, patched_orchestration, tmp_path):
        config = _make_config({"PipelineA": {"foo": 1}, "PipelineB": {"bar": 2}})
        patched_orchestration.setattr(evaluate_module, "load_evaluation_config", lambda path, overrides: config)

        run_config_file_mode(
            evaluation_config_path=Path("dummy.yaml"),
            evaluation_config_overrides=None,
            output_dir=tmp_path,
            verbose=False,
        )

        configs = {p.name: p.config for p in _FakeRegistry.created}
        assert configs == {"PipelineA": {"foo": 1}, "PipelineB": {"bar": 2}}


class TestGetDummySample:
    """get_dummy_sample must reject unsupported pipeline types loudly."""

    def test_speech_generation_raises_clear_error(self):
        with pytest.raises(typer.BadParameter) as ctx:
            get_dummy_sample(
                pipeline_type=PipelineType.SPEECH_GENERATION,
                audio_name="audio",
                waveform=np.zeros(16000, dtype=np.float32),
                sample_rate=16000,
            )
        message = str(ctx.value)
        assert "speech_generation" in message
        # Error lists the supported types so the user knows what to use instead.
        assert "transcription" in message
        assert "diarization" in message

    def test_transcription_returns_sample(self):
        sample = get_dummy_sample(
            pipeline_type=PipelineType.TRANSCRIPTION,
            audio_name="audio",
            waveform=np.zeros(16000, dtype=np.float32),
            sample_rate=16000,
        )
        assert sample is not None
        assert sample.audio_name == "audio"
