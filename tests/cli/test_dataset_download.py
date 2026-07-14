# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

"""Tests for the `dataset download` CLI command dispatch logic.

These tests monkeypatch dataset loading and the download helpers so nothing
touches the network or the filesystem beyond the temporary output directory.
"""

import importlib

import pytest
from typer.testing import CliRunner

from openbench.cli.commands.dataset import app


# `openbench.cli.commands.dataset.__init__` rebinds the name `download` to the
# command function, shadowing the submodule, so resolve the module explicitly.
download_module = importlib.import_module("openbench.cli.commands.dataset.download")


DUMMY_ALIAS = "dummy-dataset"


@pytest.fixture
def runner():
    """Create a CLI runner for testing."""
    return CliRunner()


class DummyDataset:
    """Stand-in for a real dataset; never touches the network."""


@pytest.fixture
def download_calls(monkeypatch):
    """Patch dataset loading and download helpers, recording which helper was called."""
    calls = {"by_id": [], "by_audio_name": [], "full": []}
    dummy_dataset = DummyDataset()

    class DummyRegistry:
        @staticmethod
        def list_aliases():
            return [DUMMY_ALIAS]

        @staticmethod
        def get_dataset_from_alias(alias, pipeline_type=None):
            assert alias == DUMMY_ALIAS
            return dummy_dataset

    monkeypatch.setattr(download_module, "DatasetRegistry", DummyRegistry)
    monkeypatch.setattr(
        download_module,
        "_download_sample_by_id",
        lambda dataset, sample_id, output_path: calls["by_id"].append((dataset, sample_id, output_path)),
    )
    monkeypatch.setattr(
        download_module,
        "_download_sample_by_audio_name",
        lambda dataset, audio_name, output_path: calls["by_audio_name"].append((dataset, audio_name, output_path)),
    )
    monkeypatch.setattr(
        download_module,
        "_download_full_dataset",
        lambda dataset, output_path: calls["full"].append((dataset, output_path)),
    )
    return calls


def test_sample_id_zero_dispatches_to_sample_download(runner, download_calls, tmp_path):
    """`--sample-id 0` must download sample 0, not fall through to the full dataset."""
    result = runner.invoke(
        app,
        ["--dataset-name", DUMMY_ALIAS, "--sample-id", "0", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert len(download_calls["by_id"]) == 1
    _, sample_id, _ = download_calls["by_id"][0]
    assert sample_id == 0
    assert download_calls["full"] == []
    assert download_calls["by_audio_name"] == []


def test_nonzero_sample_id_dispatches_to_sample_download(runner, download_calls, tmp_path):
    """A non-zero `--sample-id` also dispatches to the sample download helper."""
    result = runner.invoke(
        app,
        ["--dataset-name", DUMMY_ALIAS, "--sample-id", "3", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert len(download_calls["by_id"]) == 1
    _, sample_id, _ = download_calls["by_id"][0]
    assert sample_id == 3
    assert download_calls["full"] == []


def test_audio_name_dispatches_to_audio_name_download(runner, download_calls, tmp_path):
    """`--audio-name` dispatches to the audio-name download helper."""
    result = runner.invoke(
        app,
        ["--dataset-name", DUMMY_ALIAS, "--audio-name", "sample_001.wav", "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert len(download_calls["by_audio_name"]) == 1
    _, audio_name, _ = download_calls["by_audio_name"][0]
    assert audio_name == "sample_001.wav"
    assert download_calls["full"] == []
    assert download_calls["by_id"] == []


def test_no_selector_downloads_full_dataset(runner, download_calls, tmp_path):
    """With neither `--sample-id` nor `--audio-name`, the full dataset is downloaded."""
    result = runner.invoke(
        app,
        ["--dataset-name", DUMMY_ALIAS, "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 0
    assert len(download_calls["full"]) == 1
    assert download_calls["by_id"] == []
    assert download_calls["by_audio_name"] == []


@pytest.mark.parametrize("sample_id", ["0", "3"])
def test_sample_id_and_audio_name_conflict(runner, download_calls, tmp_path, sample_id):
    """Passing both `--sample-id` (including 0) and `--audio-name` must error out."""
    result = runner.invoke(
        app,
        [
            "--dataset-name",
            DUMMY_ALIAS,
            "--sample-id",
            sample_id,
            "--audio-name",
            "sample_001.wav",
            "--output-dir",
            str(tmp_path),
        ],
    )
    assert result.exit_code != 0
    assert "Cannot specify both --sample-id and --audio-name" in result.output
    assert download_calls["by_id"] == []
    assert download_calls["by_audio_name"] == []
    assert download_calls["full"] == []
