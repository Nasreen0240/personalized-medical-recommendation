"""Unit tests for the TF-IDF NLP recommender and SQLite repository."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from recommender.database import MedicalKnowledgeRepository
from recommender.nlp import TFIDFRecommender, tokenize


class TestNLPRecommender(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = MedicalKnowledgeRepository(Path(self.tmp.name) / "test_med.db")
        self.engine = TFIDFRecommender(self.repo.list_guidance_items())

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_tokenize_filters_stopwords(self) -> None:
        tokens = list(tokenize("I have a mild cough and sore throat"))
        self.assertIn("cough", tokens)
        self.assertIn("throat", tokens)
        self.assertNotIn("and", tokens)

    def test_respiratory_query_ranks_respiratory_first(self) -> None:
        results = self.engine.recommend("cough sore throat mild fever")
        self.assertTrue(results)
        self.assertEqual(results[0].category, "Respiratory Care")
        self.assertGreater(results[0].similarity_score, 0.0)

    def test_category_filter_and_empty_query(self) -> None:
        self.assertEqual(self.engine.recommend(""), [])
        filtered = self.engine.recommend("headache fatigue", category_filter="Neurological Awareness")
        self.assertTrue(all(item.category == "Neurological Awareness" for item in filtered))

    def test_query_logging_and_analytics_joins(self) -> None:
        results = self.engine.recommend("insomnia poor sleep stress")
        self.repo.log_query("insomnia poor sleep", results[0].item_id, results[0].similarity_score)

        analytics = self.repo.category_analytics()
        recent = self.repo.recent_queries()

        self.assertEqual(len(recent), 1)
        sleep_row = next(row for row in analytics if row["category"] == "Sleep & Stress Hygiene")
        self.assertEqual(sleep_row["query_hits"], 1)


if __name__ == "__main__":
    unittest.main()
