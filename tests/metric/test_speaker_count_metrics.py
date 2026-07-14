# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

import unittest

from pyannote.core import Annotation, Segment

from openbench.metric import (
    SpeakerCountAccuracy,
    SpeakerCountingErrorRate,
    SpeakerCountMeanAbsoluteError,
)


def make_annotation(spans: list[tuple[float, float, str]]) -> Annotation:
    """Build a pyannote Annotation from (start, end, speaker_label) tuples.

    The speaker-count metrics only look at ``annotation.labels()``, so the exact
    timings do not matter for these tests -- only the set of distinct labels.
    """
    annotation = Annotation()
    for start, end, speaker in spans:
        annotation[Segment(start, end)] = speaker
    return annotation


class TestSpeakerCountingErrorRate(unittest.TestCase):
    def setUp(self) -> None:
        self.metric = SpeakerCountingErrorRate()

    def test_metric_name(self) -> None:
        self.assertEqual(self.metric.name, "speaker counting error rate")

    def test_exact_match(self) -> None:
        """SCER is 0.0 when reference and hypothesis have the same speaker count."""
        reference = make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C")])
        hypothesis = make_annotation([(0, 1, "X"), (1, 2, "Y"), (2, 3, "Z")])

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertEqual(detail["reference_speaker_count"], 3)
        self.assertEqual(detail["hypothesis_speaker_count"], 3)
        # SCER = |3 - 3| / 3 = 0.0
        self.assertAlmostEqual(detail[self.metric.name], 0.0, places=6)

    def test_over_estimation(self) -> None:
        """SCER for 2 reference speakers vs 4 hypothesis speakers = |4 - 2| / 2 = 1.0."""
        reference = make_annotation([(0, 1, "A"), (1, 2, "B")])
        hypothesis = make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C"), (3, 4, "D")])

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertEqual(detail["reference_speaker_count"], 2)
        self.assertEqual(detail["hypothesis_speaker_count"], 4)
        self.assertAlmostEqual(detail[self.metric.name], 1.0, places=6)

    def test_under_estimation(self) -> None:
        """SCER for 4 reference speakers vs 1 hypothesis speaker = |1 - 4| / 4 = 0.75."""
        reference = make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C"), (3, 4, "D")])
        hypothesis = make_annotation([(0, 4, "A")])

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertEqual(detail["reference_speaker_count"], 4)
        self.assertEqual(detail["hypothesis_speaker_count"], 1)
        self.assertAlmostEqual(detail[self.metric.name], 0.75, places=6)

    def test_empty_reference_returns_zero(self) -> None:
        """Documents current behavior: an empty (zero-speaker) reference yields SCER 0.0.

        The implementation short-circuits to 0.0 when the reference speaker count
        is 0 to avoid a division by zero, even though the hypothesis predicts
        speakers. This is existing behavior, not necessarily an ideal score.
        """
        reference = Annotation()
        hypothesis = make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C"), (3, 4, "D")])

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertEqual(detail["reference_speaker_count"], 0)
        self.assertEqual(detail["hypothesis_speaker_count"], 4)
        self.assertAlmostEqual(detail[self.metric.name], 0.0, places=6)

    def test_both_empty_returns_zero(self) -> None:
        """Documents current behavior: empty reference and hypothesis yields SCER 0.0."""
        reference = Annotation()
        hypothesis = Annotation()

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertEqual(detail["reference_speaker_count"], 0)
        self.assertEqual(detail["hypothesis_speaker_count"], 0)
        self.assertAlmostEqual(detail[self.metric.name], 0.0, places=6)


class TestSpeakerCountMeanAbsoluteError(unittest.TestCase):
    def setUp(self) -> None:
        self.metric = SpeakerCountMeanAbsoluteError()

    def test_metric_name(self) -> None:
        self.assertEqual(self.metric.name, "speaker count mean absolute error")

    def test_exact_match(self) -> None:
        """SCMAE is 0.0 when counts are equal (|3 - 3| / 1)."""
        reference = make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C")])
        hypothesis = make_annotation([(0, 1, "X"), (1, 2, "Y"), (2, 3, "Z")])

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertAlmostEqual(detail["absolute_error"], 0.0, places=6)
        self.assertEqual(detail["total_samples"], 1)
        self.assertAlmostEqual(detail[self.metric.name], 0.0, places=6)

    def test_over_estimation(self) -> None:
        """SCMAE for 2 vs 4 speakers = |4 - 2| / 1 = 2.0."""
        reference = make_annotation([(0, 1, "A"), (1, 2, "B")])
        hypothesis = make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C"), (3, 4, "D")])

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertAlmostEqual(detail["absolute_error"], 2.0, places=6)
        self.assertEqual(detail["total_samples"], 1)
        self.assertAlmostEqual(detail[self.metric.name], 2.0, places=6)

    def test_under_estimation(self) -> None:
        """SCMAE for 4 vs 1 speaker = |1 - 4| / 1 = 3.0."""
        reference = make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C"), (3, 4, "D")])
        hypothesis = make_annotation([(0, 4, "A")])

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertAlmostEqual(detail["absolute_error"], 3.0, places=6)
        self.assertAlmostEqual(detail[self.metric.name], 3.0, places=6)

    def test_empty_reference(self) -> None:
        """Documents current behavior: empty reference vs 4 hyp speakers gives absolute error 4.0.

        Unlike SCER, SCMAE has no zero-reference short circuit, so the absolute
        error is reported normally against the single sample.
        """
        reference = Annotation()
        hypothesis = make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C"), (3, 4, "D")])

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertAlmostEqual(detail["absolute_error"], 4.0, places=6)
        self.assertEqual(detail["total_samples"], 1)
        self.assertAlmostEqual(detail[self.metric.name], 4.0, places=6)


class TestSpeakerCountAccuracy(unittest.TestCase):
    def setUp(self) -> None:
        self.metric = SpeakerCountAccuracy()

    def test_metric_name(self) -> None:
        self.assertEqual(self.metric.name, "speaker count accuracy")

    def test_exact_match_is_correct(self) -> None:
        """SCA is 1.0 when reference and hypothesis speaker counts match exactly."""
        reference = make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C")])
        hypothesis = make_annotation([(0, 1, "X"), (1, 2, "Y"), (2, 3, "Z")])

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertEqual(detail["correct_predictions"], 1)
        self.assertEqual(detail["total_samples"], 1)
        self.assertAlmostEqual(detail[self.metric.name], 1.0, places=6)

    def test_mismatch_is_incorrect(self) -> None:
        """SCA is 0.0 when counts differ (2 vs 4)."""
        reference = make_annotation([(0, 1, "A"), (1, 2, "B")])
        hypothesis = make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C"), (3, 4, "D")])

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertEqual(detail["correct_predictions"], 0)
        self.assertEqual(detail["total_samples"], 1)
        self.assertAlmostEqual(detail[self.metric.name], 0.0, places=6)

    def test_both_empty_counts_as_correct(self) -> None:
        """Documents current behavior: two empty annotations both have count 0, so SCA = 1.0."""
        reference = Annotation()
        hypothesis = Annotation()

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertEqual(detail["correct_predictions"], 1)
        self.assertEqual(detail["total_samples"], 1)
        self.assertAlmostEqual(detail[self.metric.name], 1.0, places=6)

    def test_empty_reference_nonempty_hypothesis_incorrect(self) -> None:
        """Documents current behavior: empty reference (0) vs 4 hyp speakers is incorrect (SCA 0.0)."""
        reference = Annotation()
        hypothesis = make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C"), (3, 4, "D")])

        detail = self.metric(reference=reference, hypothesis=hypothesis, detailed=True)

        self.assertEqual(detail["correct_predictions"], 0)
        self.assertAlmostEqual(detail[self.metric.name], 0.0, places=6)


class TestSpeakerCountMetricAggregation(unittest.TestCase):
    """Verify the pyannote-style global aggregation across multiple samples."""

    def test_scer_global_aggregation(self) -> None:
        """Global SCER = |sum(hyp) - sum(ref)| / sum(ref) across accumulated samples."""
        metric = SpeakerCountingErrorRate()
        # Sample 1: ref 2, hyp 4  -> contributes |4-2| but aggregated over totals
        metric(
            reference=make_annotation([(0, 1, "A"), (1, 2, "B")]),
            hypothesis=make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C"), (3, 4, "D")]),
        )
        # Sample 2: ref 3, hyp 3
        metric(
            reference=make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C")]),
            hypothesis=make_annotation([(0, 1, "X"), (1, 2, "Y"), (2, 3, "Z")]),
        )
        # Global = |(4 + 3) - (2 + 3)| / (2 + 3) = |7 - 5| / 5 = 0.4
        self.assertAlmostEqual(abs(metric), 0.4, places=6)

    def test_sca_global_aggregation(self) -> None:
        """Global SCA = sum(correct) / total_samples across accumulated samples."""
        metric = SpeakerCountAccuracy()
        # Sample 1: correct
        metric(
            reference=make_annotation([(0, 1, "A"), (1, 2, "B")]),
            hypothesis=make_annotation([(0, 1, "X"), (1, 2, "Y")]),
        )
        # Sample 2: incorrect
        metric(
            reference=make_annotation([(0, 1, "A"), (1, 2, "B")]),
            hypothesis=make_annotation([(0, 1, "A"), (1, 2, "B"), (2, 3, "C")]),
        )
        # Global = 1 correct / 2 samples = 0.5
        self.assertAlmostEqual(abs(metric), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
