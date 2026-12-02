import unittest

import numpy as np
from src.analysis.topic_modeler import TopicModeler
from src.data_processing.data_validator import load_archive


class TopicTests(unittest.TestCase):
    def test_both_models(self):
        rows = load_archive()
        for method in ["lda", "nmf"]:
            m = TopicModeler(method).fit(rows)
            self.assertEqual(m.weights.shape, (len(rows), 4))
            self.assertTrue(np.allclose(m.weights.sum(axis=1), 1))
            self.assertTrue(np.allclose(m.evolution().iloc[:, :-1].sum(axis=1), 1))
            self.assertEqual(int(m.evolution().articles.sum()), len(rows))

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            TopicModeler("other")
