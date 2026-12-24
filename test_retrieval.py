"""Offline regression tests for Chroma candidate scoring and filtering."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from config.settings import settings
from src.retrieval.chains import BorgesRAGChain
from src.retrieval.vector_store import ChromaVectorStore


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.collection = Mock()
        self.collection.query.return_value = {
            "documents": [["weak", "strong", "orthogonal"]],
            "metadatas": [[None, {"source": "story"}, {}]],
            "distances": [[0.1, 0.4, 2.0]],
            "embeddings": [np.array([[3., 4.], [2., 0.], [0., 1.]])],
        }
        self.store = ChromaVectorStore(self.collection)
        self.store._embedding_model = Mock()
        self.store._embedding_model.encode.return_value = np.array([1., 0.], dtype=np.float32)

    def test_configured_threshold_uses_cosine_not_l2_distance(self):
        with patch.object(settings, "score_threshold", 0.7):
            results = self.store.search("query", k=3)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["content"], "strong")
        self.assertEqual(results[0]["metadata"]["source"], "story")
        self.assertAlmostEqual(results[0]["score"], 1.0)
        self.assertEqual(results[0]["distance"], 0.4)
        self.assertEqual(self.collection.query.call_args.kwargs["n_results"], 3)

    def test_zero_override_includes_boundary_and_ranks_by_score(self):
        results = self.store.search("query", score_threshold=0)
        self.assertEqual([r["content"] for r in results], ["strong", "weak", "orthogonal"])
        self.assertAlmostEqual(results[1]["score"], 0.6)
        self.assertEqual(results[2]["score"], 0.0)

    def test_no_match_does_not_call_openai(self):
        chain = BorgesRAGChain(self.store)
        with patch.object(settings, "score_threshold", 0.7), patch.object(chain, "_get_llm") as get_llm:
            self.collection.query.return_value["embeddings"][0][1] = [0., 1.]
            result = chain.query("query")
            self.assertEqual(result["num_sources"], 0)
            self.assertNotIn("error", result)
            get_llm.assert_not_called()

    def test_empty_collection(self):
        self.collection.query.return_value = {"documents": [[]]}
        self.assertEqual(self.store.search("query"), [])

    def test_invalid_cutoffs_are_rejected_before_embedding(self):
        for threshold in (-0.1, 1.1):
            with self.assertRaises(ValueError):
                self.store.search("query", score_threshold=threshold)
        with self.assertRaises(ValueError):
            self.store.search("query", k=0)
        self.store._embedding_model.encode.assert_not_called()
