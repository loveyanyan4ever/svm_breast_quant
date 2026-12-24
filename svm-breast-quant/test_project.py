"""Run after python run.py. All checks use the shipped model format and CSVs."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from rbf import RBFNetwork, WIDTHS, name, pack, unpack, quantize
from run import metrics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


class QuantTests(unittest.TestCase):
    def test_bit_packing(self):
        for b in range(2, 9):
            k = 2**(b-1)-1
            q = np.arange(-k, k+1, dtype=np.int16)
            data = pack(q, b)
            self.assertEqual(len(data), (b*len(q)+7)//8)
            np.testing.assert_array_equal(q, unpack(data, len(q), b))

    def test_error_bound_and_zeros(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(52, 30)).astype(np.float32)
        x[:, 1] = 0
        for b in range(2, 9):
            codes, scale = quantize(x, b)
            self.assertTrue(np.all(scale > 0))
            self.assertTrue(np.all(np.abs(x - codes*scale) <= scale*0.5+1e-6))
            self.assertTrue(np.all(codes[:, 1] == 0))

    def test_malignant_positive(self):
        y = np.array([0, 0, 1, 1])
        base = np.array([-1., 1., 1., 1.])
        other = np.array([1., -1., 1., 1.])
        m = metrics(y, other, base)
        self.assertEqual((m["fn"], m["new_fn"], m["corrected_fn"]), (1, 1, 1))
        self.assertFalse(m["passed"])

    def test_standalone_inference(self):
        x = pd.read_csv(ROOT/"datasets/test/X_test.csv")
        y = pd.read_csv(ROOT/"datasets/test/y_test.csv").target.to_numpy()
        preds = pd.read_csv(OUT/"test_predictions.csv")
        storage = pd.read_csv(OUT/"storage.csv").set_index("scheme")
        source = pd.read_csv(OUT/"equivalence.csv")
        for b in WIDTHS:
            path = ROOT/"models"/(name(b)+".rbq")
            self.assertEqual(path.stat().st_size, storage.loc[name(b), "file_bytes"])
            m = RBFNetwork.load(path)
            margin = m.decision_function(x)
            self.assertEqual(margin.dtype, np.float32)
            rows = preds[preds.scheme == name(b)]
            np.testing.assert_array_equal(rows.y_raw, y)
            np.testing.assert_array_equal(rows.pred_raw, margin >= 0)
            np.testing.assert_allclose(rows.margin_benign, margin, atol=1e-6)
            if b == 32:
                np.testing.assert_allclose(source.svm_margin, margin, rtol=0, atol=1e-4)
                np.testing.assert_array_equal(source.svm_label, margin >= 0)
            with self.assertRaises(ValueError):
                RBFNetwork.decode(path.read_bytes()[:-1])

    def test_split_and_metrics(self):
        index = json.loads((OUT/"split.json").read_text(encoding="utf-8"))
        self.assertFalse(set(index["train"]) & set(index["test"]))
        self.assertEqual(set(index["train"]+index["test"]), set(range(569)))
        for split, ids in [("oof", index["train"]), ("test", index["test"])]:
            p = pd.read_csv(OUT/f"{split}_predictions.csv")
            self.assertFalse(p.duplicated(["scheme","sample_id"]).any())
            self.assertEqual(len(p), len(WIDTHS)*len(ids))
            m = pd.read_csv(OUT/f"{split}_metrics.csv").set_index("scheme")
            base = p[p.scheme == "FP32"].pred_raw.to_numpy()
            for b in WIDTHS:
                rows = p[p.scheme == name(b)]
                np.testing.assert_array_equal(rows.sample_id, ids)
                y, z = rows.y_raw.to_numpy(), rows.pred_raw.to_numpy()
                r = m.loc[name(b)]
                self.assertAlmostEqual(r.accuracy, np.mean(y == z))
                self.assertAlmostEqual(r.recall_mal, np.mean(z[y == 0] == 0))
                self.assertEqual(r.new_fn, np.sum((y == 0) & (base == 0) & (z == 1)))
                self.assertEqual(r.fp, np.sum((y == 1) & (z == 0)))
                self.assertEqual(r.fn, np.sum((y == 0) & (z == 1)))

    def test_selection(self):
        validation = pd.read_csv(OUT/"oof_metrics.csv")
        rule = json.loads((OUT/"selection.json").read_text(encoding="utf-8"))
        passed = validation[(validation.acc_drop_pp <= rule["max_acc_drop_pp"]) &
                            (validation.new_fn <= rule["max_new_fn"]) &
                            (validation.scheme != "FP32")].scheme.tolist()
        self.assertEqual(rule["candidate"], passed[-1] if passed else None)


if __name__ == "__main__":
    unittest.main()
