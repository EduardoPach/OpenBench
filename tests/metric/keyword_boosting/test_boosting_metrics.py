# For licensing see accompanying LICENSE.md file.
# Copyright (C) 2025 Argmax, Inc. All Rights Reserved.

import unittest

import pytest

from openbench.metric import KeywordFScore, KeywordPrecision, KeywordRecall
from openbench.pipeline_prediction import Transcript


def create_transcript(text: str) -> Transcript:
    """Create a Transcript from a plain string of space-separated words."""
    return Transcript.from_words_info(
        words=text.split(),
        start=None,
        end=None,
        speaker=None,
    )


# The metrics add a +1e-8 smoothing term to every denominator, so the results
# are never exactly 0.0 or 1.0. pytest.approx with a modest tolerance keeps the
# expectations readable while accounting for that smoothing.
APPROX = {"abs": 1e-6}


class TestKeywordStats(unittest.TestCase):
    """Exercise the shared compute_keyword_stats implementation directly."""

    def setUp(self) -> None:
        # Any of the three metrics share the same compute_keyword_stats.
        self.metric = KeywordFScore()

    def test_all_keywords_found(self) -> None:
        reference = create_transcript("the quick brown fox jumps")
        hypothesis = create_transcript("the quick brown fox jumps")
        stats = self.metric.compute_keyword_stats(reference, hypothesis, ["quick", "fox"])
        self.assertEqual(stats["true_positives"], 2)
        self.assertEqual(stats["ground_truth"], 2)
        self.assertEqual(stats["false_positives"], 0)

    def test_no_keywords_found_substituted(self) -> None:
        """Keywords present in reference but substituted in hypothesis -> false negatives."""
        reference = create_transcript("the quick brown fox")
        hypothesis = create_transcript("the slow brown dog")
        stats = self.metric.compute_keyword_stats(reference, hypothesis, ["quick", "fox"])
        self.assertEqual(stats["true_positives"], 0)
        self.assertEqual(stats["ground_truth"], 2)
        self.assertEqual(stats["false_positives"], 0)

    def test_false_positives(self) -> None:
        """Keywords absent from reference but hallucinated in hypothesis -> false positives."""
        reference = create_transcript("the slow brown dog")
        hypothesis = create_transcript("the quick brown fox")
        stats = self.metric.compute_keyword_stats(reference, hypothesis, ["quick", "fox"])
        self.assertEqual(stats["true_positives"], 0)
        self.assertEqual(stats["ground_truth"], 0)
        self.assertEqual(stats["false_positives"], 2)

    def test_partial_match(self) -> None:
        """One keyword recognized correctly, the other missed."""
        reference = create_transcript("the quick brown fox jumps")
        hypothesis = create_transcript("the quick brown dog jumps")  # fox -> dog
        stats = self.metric.compute_keyword_stats(reference, hypothesis, ["quick", "fox"])
        self.assertEqual(stats["true_positives"], 1)
        self.assertEqual(stats["ground_truth"], 2)
        self.assertEqual(stats["false_positives"], 0)

    def test_repeated_keyword_counts_all_occurrences(self) -> None:
        """A keyword occurring multiple times in the reference is counted per occurrence."""
        reference = create_transcript("fox fox fox")
        hypothesis = create_transcript("fox dog fox")  # middle fox missed
        stats = self.metric.compute_keyword_stats(reference, hypothesis, ["fox"])
        self.assertEqual(stats["true_positives"], 2)
        self.assertEqual(stats["ground_truth"], 3)
        self.assertEqual(stats["false_positives"], 0)

    def test_multi_word_keyword_found(self) -> None:
        """Multi-word keywords are matched as n-grams over the aligned words."""
        reference = create_transcript("please call john smith today")
        hypothesis = create_transcript("please call john smith today")
        stats = self.metric.compute_keyword_stats(reference, hypothesis, ["john smith"])
        self.assertEqual(stats["true_positives"], 1)
        self.assertEqual(stats["ground_truth"], 1)
        self.assertEqual(stats["false_positives"], 0)

    def test_multi_word_keyword_partial_miss(self) -> None:
        """A multi-word keyword only counts as a true positive when the full phrase matches."""
        reference = create_transcript("please call john smith today")
        hypothesis = create_transcript("please call john today")  # smith deleted
        stats = self.metric.compute_keyword_stats(reference, hypothesis, ["john smith"])
        self.assertEqual(stats["true_positives"], 0)
        self.assertEqual(stats["ground_truth"], 1)
        self.assertEqual(stats["false_positives"], 0)

    def test_empty_keyword_list_raises(self) -> None:
        """Documents current behavior: an empty keyword list raises ValueError.

        compute_keyword_stats computes max_ngram_order via max(...) over the
        (normalized) keyword list; an empty list makes max() raise
        "max() arg is an empty sequence".
        """
        reference = create_transcript("the quick brown fox")
        hypothesis = create_transcript("the quick brown fox")
        with pytest.raises(ValueError):
            self.metric.compute_keyword_stats(reference, hypothesis, [])


class TestKeywordPrecision(unittest.TestCase):
    def setUp(self) -> None:
        self.metric = KeywordPrecision()

    def test_metric_name(self) -> None:
        self.assertEqual(self.metric.name, "keyword_precision")

    def test_all_found_precision(self) -> None:
        reference = create_transcript("the quick brown fox jumps")
        hypothesis = create_transcript("the quick brown fox jumps")
        # precision = tp / (tp + fp + 1e-8) = 2 / (2 + 0 + 1e-8) ~ 1.0
        result = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"])
        assert result == pytest.approx(1.0, **APPROX)

    def test_partial_precision_no_false_positives(self) -> None:
        reference = create_transcript("the quick brown fox jumps")
        hypothesis = create_transcript("the quick brown dog jumps")  # fox missed, no FP
        # precision = 1 / (1 + 0 + 1e-8) ~ 1.0 (a miss lowers recall, not precision)
        result = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"])
        assert result == pytest.approx(1.0, **APPROX)

    def test_precision_with_false_positives(self) -> None:
        reference = create_transcript("the slow brown dog")
        hypothesis = create_transcript("the quick brown fox")
        # tp = 0, fp = 2 -> precision = 0 / (0 + 2 + 1e-8) ~ 0.0
        result = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"])
        assert result == pytest.approx(0.0, **APPROX)

    def test_detailed_components(self) -> None:
        reference = create_transcript("the quick brown fox jumps")
        hypothesis = create_transcript("the quick brown dog jumps")
        detail = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"], detailed=True)
        self.assertEqual(detail["true_positives"], 1)
        self.assertEqual(detail["false_positives"], 0)
        assert detail[self.metric.name] == pytest.approx(1.0, **APPROX)


class TestKeywordRecall(unittest.TestCase):
    def setUp(self) -> None:
        self.metric = KeywordRecall()

    def test_metric_name(self) -> None:
        self.assertEqual(self.metric.name, "keyword_recall")

    def test_all_found_recall(self) -> None:
        reference = create_transcript("the quick brown fox jumps")
        hypothesis = create_transcript("the quick brown fox jumps")
        # recall = tp / (gt + 1e-8) = 2 / (2 + 1e-8) ~ 1.0
        result = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"])
        assert result == pytest.approx(1.0, **APPROX)

    def test_partial_recall(self) -> None:
        reference = create_transcript("the quick brown fox jumps")
        hypothesis = create_transcript("the quick brown dog jumps")  # fox missed
        # recall = 1 / (2 + 1e-8) ~ 0.5
        result = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"])
        assert result == pytest.approx(0.5, **APPROX)

    def test_none_found_recall(self) -> None:
        reference = create_transcript("the quick brown fox")
        hypothesis = create_transcript("the slow brown dog")
        # tp = 0, gt = 2 -> recall = 0 / (2 + 1e-8) ~ 0.0
        result = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"])
        assert result == pytest.approx(0.0, **APPROX)

    def test_detailed_components(self) -> None:
        reference = create_transcript("the quick brown fox jumps")
        hypothesis = create_transcript("the quick brown dog jumps")
        detail = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"], detailed=True)
        self.assertEqual(detail["true_positives"], 1)
        self.assertEqual(detail["ground_truth"], 2)
        assert detail[self.metric.name] == pytest.approx(0.5, **APPROX)


class TestKeywordFScore(unittest.TestCase):
    def setUp(self) -> None:
        self.metric = KeywordFScore()

    def test_metric_name(self) -> None:
        self.assertEqual(self.metric.name, "keyword_fscore")

    def test_all_found_fscore(self) -> None:
        reference = create_transcript("the quick brown fox jumps")
        hypothesis = create_transcript("the quick brown fox jumps")
        # precision ~ 1.0, recall ~ 1.0 -> fscore ~ 1.0
        result = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"])
        assert result == pytest.approx(1.0, **APPROX)

    def test_partial_fscore(self) -> None:
        reference = create_transcript("the quick brown fox jumps")
        hypothesis = create_transcript("the quick brown dog jumps")  # fox missed
        # precision ~ 1.0, recall ~ 0.5
        # fscore = 2 * (p * r) / (p + r + 1e-8) ~ 2 * 0.5 / 1.5 = 0.6667
        result = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"])
        assert result == pytest.approx(2 / 3, **APPROX)

    def test_none_found_fscore(self) -> None:
        reference = create_transcript("the quick brown fox")
        hypothesis = create_transcript("the slow brown dog")
        # precision ~ 0.0, recall ~ 0.0 -> fscore ~ 0.0
        result = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"])
        assert result == pytest.approx(0.0, **APPROX)

    def test_detailed_components(self) -> None:
        reference = create_transcript("the quick brown fox jumps")
        hypothesis = create_transcript("the quick brown fox jumps")
        detail = self.metric(reference=reference, hypothesis=hypothesis, dictionary=["quick", "fox"], detailed=True)
        self.assertEqual(detail["true_positives"], 2)
        self.assertEqual(detail["ground_truth"], 2)
        self.assertEqual(detail["false_positives"], 0)
        assert detail[self.metric.name] == pytest.approx(1.0, **APPROX)


if __name__ == "__main__":
    unittest.main()
