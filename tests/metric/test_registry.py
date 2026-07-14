# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

import unittest

# Importing the package triggers registration of all built-in metrics with
# MetricRegistry (via the decorators / register calls in the metric modules).
import openbench.metric  # noqa: F401
from openbench.metric import (
    ConcatenatedMinimumPermutationWER,
    KeywordFScore,
    KeywordPrecision,
    KeywordRecall,
    MetricOptions,
    MetricRegistry,
    SpeakerCountAccuracy,
    SpeakerCountingErrorRate,
    SpeakerCountMeanAbsoluteError,
    WordDiarizationErrorRate,
    WordErrorRate,
)
from openbench.types import PipelineType


class TestMetricRegistryGetMetric(unittest.TestCase):
    def test_diarization_returns_correct_classes(self) -> None:
        self.assertIsInstance(
            MetricRegistry.get_metric(PipelineType.DIARIZATION, MetricOptions.SCER),
            SpeakerCountingErrorRate,
        )
        self.assertIsInstance(
            MetricRegistry.get_metric(PipelineType.DIARIZATION, MetricOptions.SCMAE),
            SpeakerCountMeanAbsoluteError,
        )
        self.assertIsInstance(
            MetricRegistry.get_metric(PipelineType.DIARIZATION, MetricOptions.SCA),
            SpeakerCountAccuracy,
        )

    def test_transcription_returns_correct_classes(self) -> None:
        self.assertIsInstance(
            MetricRegistry.get_metric(PipelineType.TRANSCRIPTION, MetricOptions.WER),
            WordErrorRate,
        )
        self.assertIsInstance(
            MetricRegistry.get_metric(PipelineType.TRANSCRIPTION, MetricOptions.KEYWORD_FSCORE),
            KeywordFScore,
        )
        self.assertIsInstance(
            MetricRegistry.get_metric(PipelineType.TRANSCRIPTION, MetricOptions.KEYWORD_PRECISION),
            KeywordPrecision,
        )
        self.assertIsInstance(
            MetricRegistry.get_metric(PipelineType.TRANSCRIPTION, MetricOptions.KEYWORD_RECALL),
            KeywordRecall,
        )

    def test_orchestration_returns_correct_classes(self) -> None:
        self.assertIsInstance(
            MetricRegistry.get_metric(PipelineType.ORCHESTRATION, MetricOptions.WDER),
            WordDiarizationErrorRate,
        )
        self.assertIsInstance(
            MetricRegistry.get_metric(PipelineType.ORCHESTRATION, MetricOptions.CPWER),
            ConcatenatedMinimumPermutationWER,
        )

    def test_get_metric_returns_new_instances(self) -> None:
        """Each call constructs a fresh metric instance."""
        first = MetricRegistry.get_metric(PipelineType.DIARIZATION, MetricOptions.SCER)
        second = MetricRegistry.get_metric(PipelineType.DIARIZATION, MetricOptions.SCER)
        self.assertIsNot(first, second)

    def test_get_metric_passes_kwargs_to_constructor(self) -> None:
        """Extra kwargs are forwarded to the metric constructor."""
        metric = MetricRegistry.get_metric(
            PipelineType.TRANSCRIPTION,
            MetricOptions.WER,
            use_text_normalizer=False,
        )
        self.assertIsInstance(metric, WordErrorRate)


class TestMetricRegistryErrors(unittest.TestCase):
    def test_unknown_pipeline_type_raises_keyerror(self) -> None:
        """A pipeline type with no registered metrics raises KeyError."""
        with self.assertRaises(KeyError):
            MetricRegistry.get_metric(PipelineType.SPEECH_GENERATION, MetricOptions.SCER)

    def test_unknown_metric_for_known_pipeline_raises_keyerror(self) -> None:
        """A metric option not registered for an otherwise-known pipeline raises KeyError."""
        with self.assertRaises(KeyError):
            MetricRegistry.get_metric(PipelineType.DIARIZATION, MetricOptions.KEYWORD_FSCORE)

    def test_keyerror_message_mentions_metric_and_pipeline(self) -> None:
        with self.assertRaises(KeyError) as ctx:
            MetricRegistry.get_metric(PipelineType.DIARIZATION, MetricOptions.KEYWORD_FSCORE)
        message = str(ctx.exception)
        self.assertIn("KEYWORD_FSCORE", message)
        self.assertIn("DIARIZATION", message)


class TestMetricRegistryAvailableMetrics(unittest.TestCase):
    def test_diarization_available_metrics(self) -> None:
        available = set(MetricRegistry.get_available_metrics(PipelineType.DIARIZATION))
        # Assert on a few known members rather than the exhaustive list so this
        # test does not break when new diarization metrics are added.
        expected_subset = {
            MetricOptions.DER,
            MetricOptions.JER,
            MetricOptions.SCER,
            MetricOptions.SCMAE,
            MetricOptions.SCA,
        }
        self.assertTrue(expected_subset.issubset(available))

    def test_transcription_available_metrics(self) -> None:
        available = set(MetricRegistry.get_available_metrics(PipelineType.TRANSCRIPTION))
        expected_subset = {
            MetricOptions.WER,
            MetricOptions.KEYWORD_FSCORE,
            MetricOptions.KEYWORD_PRECISION,
            MetricOptions.KEYWORD_RECALL,
        }
        self.assertTrue(expected_subset.issubset(available))

    def test_available_metrics_returns_list(self) -> None:
        available = MetricRegistry.get_available_metrics(PipelineType.DIARIZATION)
        self.assertIsInstance(available, list)

    def test_speech_generation_available_metrics(self) -> None:
        """SPEECH_GENERATION registers a WER implementation (that transcribes first)."""
        available = set(MetricRegistry.get_available_metrics(PipelineType.SPEECH_GENERATION))
        self.assertIn(MetricOptions.WER, available)


if __name__ == "__main__":
    unittest.main()
