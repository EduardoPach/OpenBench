# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

import unittest
from collections import Counter

from openbench.metric import (
    MetricRegistry,
    ModelTimestampBasedConfirmedStreamingLatency,
    ModelTimestampBasedStreamingLatency,
)
from openbench.types import PipelineType


class TestStreamingMetricNames(unittest.TestCase):
    """Regression tests for metric name collisions.

    ``metric_name()`` is used by pyannote as the results column / reporting key,
    so two different metrics returning the same name silently collide.
    """

    def test_streaming_transcription_metric_names_are_unique(self) -> None:
        registered = MetricRegistry._metrics[PipelineType.STREAMING_TRANSCRIPTION]
        # metric_name() is a classmethod, so no instantiation is needed
        names = [metric_class.metric_name() for metric_class in registered.values()]
        duplicates = [name for name, count in Counter(names).items() if count > 1]
        self.assertEqual(
            duplicates,
            [],
            f"Duplicate metric_name() values across STREAMING_TRANSCRIPTION metrics: {duplicates}",
        )

    def test_model_timestamp_confirmed_and_unconfirmed_names_differ(self) -> None:
        self.assertNotEqual(
            ModelTimestampBasedConfirmedStreamingLatency.metric_name(),
            ModelTimestampBasedStreamingLatency.metric_name(),
        )


if __name__ == "__main__":
    unittest.main()
