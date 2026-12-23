"""Unit tests with invented arrays; these are NOT real performance evidence."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from config import INSTRUMENTS, SAMPLE_RATE
from prepare_data import openmic_labels, irmas_labels, split_rows, verify_split
from extract_embeddings import one_second_windows, extract_seconds
from scoring import top3, smooth_activity, intervals
from train import tune_threshold
from tag import prediction_from_features
from compare_hand_labels import binary_timeline


class StubClassifier:
    def __init__(self, scores):
        self.scores = np.asarray(scores)

    def predict_proba(self, x):
        return np.column_stack([1 - self.scores, self.scores])


class CoreTests(unittest.TestCase):
    def test_masked_labels(self):
        y = openmic_labels({"voice": .8, "bass": .1, "guitar": .9})
        self.assertEqual(y[0], 1)
        self.assertEqual(y[2], 0)
        self.assertTrue(np.isnan(y[3]) and np.isnan(y[4]))
        self.assertEqual(openmic_labels({"guitar": .1})[3:5], [0, 0])
        y = irmas_labels("gac", "123__[gac][dru]__1.wav")
        self.assertEqual(y[1], 1)
        self.assertEqual(y[3], 1)
        self.assertEqual(y[4], 0)
        self.assertTrue(np.isnan(y[2]))

    def test_window_rounding(self):
        self.assertEqual(one_second_windows(np.zeros(int(2.49 * SAMPLE_RATE))).shape, (2, SAMPLE_RATE))
        windows = one_second_windows(np.ones(int(2.5 * SAMPLE_RATE)))
        self.assertEqual(windows.shape, (3, SAMPLE_RATE))
        self.assertEqual(windows[-1, -1], 0)
        def fake_model(window):
            return None, np.ones((2, 1024)), None
        self.assertEqual(extract_seconds(np.ones(SAMPLE_RATE * 5), fake_model).shape, (5, 1024))

    def test_activity(self):
        self.assertAlmostEqual(top3([.1, .6, .8, .9]), 2.3 / 3)
        self.assertEqual(intervals([False, True, True, False, True]), [(1, 3), (4, 5)])
        self.assertEqual(smooth_activity([False, True, False]).tolist(), [False, False, False])
        self.assertEqual(smooth_activity([True, False, True]).tolist(), [True, True, True])
        models = {k: StubClassifier([.1, .1, .1, .1, .1]) for k in INSTRUMENTS}
        models["drums"] = StubClassifier([.1, .8, .9, .85, .1])
        thresholds = {k: .5 for k in INSTRUMENTS}
        result = prediction_from_features(np.zeros((5, 1024)), models, thresholds, "test.wav", 5)
        self.assertEqual([x["name"] for x in result["instruments"]], ["drums"])
        self.assertEqual(result["timeline"], [{"instrument": "drums", "start_sec": 1, "end_sec": 4}])
        self.assertEqual(binary_timeline(result["timeline"], 5).sum(), 3)

    def test_threshold_ignores_unknown(self):
        threshold, score = tune_threshold(np.array([0, 1, np.nan]), np.array([.1, .7, .99]))
        self.assertEqual(score, 1.0)
        self.assertAlmostEqual(threshold, .5)

    def test_group_split(self):
        rng = np.random.default_rng(42)
        df = pd.DataFrame(rng.integers(0, 2, size=(1000, 8)), columns=INSTRUMENTS)
        df["clip_id"] = [f"clip{i}" for i in range(1000)]
        df["group_id"] = [f"artist{i//4}" for i in range(1000)]
        df["source"] = "mtg"
        df["split"] = split_rows(df, attempts=50)
        verify_split(df)
        self.assertGreaterEqual((df.split == "test").sum(), 200)


if __name__ == "__main__":
    unittest.main()
