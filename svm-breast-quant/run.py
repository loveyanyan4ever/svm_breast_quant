"""Reproduce the previous SVM, select a width on training folds and evaluate once."""
from pathlib import Path
import json
import platform
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from original.train import grid_search_best_model, load_train_data
from rbf import RBFNetwork, WIDTHS, name

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
MODELS = ROOT / "models"
# Define before inspecting any test predictions. Thresholds are coursework assumptions.
MAX_ACC_DROP_PP = 1.0
MAX_NEW_FN = 0


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def save_csv(path, data):
    pd.DataFrame(data).to_csv(path, index=False, encoding="utf-8-sig", float_format="%.10g")


def metrics(y, margin, ref):
    # Original labels and sign are unchanged. Use malignant as the positive class.
    pred = (margin >= 0).astype(int)
    base = (ref >= 0).astype(int)
    tp, fn, fp, tn = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    acc = (tp + tn) / len(y)
    drop = 100.0 * (int((base == y).sum()) - (tp + tn)) / len(y)
    new_fn = int(((y == 0) & (base == 0) & (pred == 1)).sum())
    return dict(accuracy=acc, precision_mal=tp / max(tp+fp, 1), recall_mal=tp/(tp+fn),
                f1_mal=2*tp/max(2*tp+fp+fn, 1), auc_mal=roc_auc_score(y == 0, -margin),
                tp=tp, fn=fn, fp=fp, tn=tn, acc_drop_pp=drop, new_fn=new_fn,
                corrected_fn=int(((y == 0) & (base == 1) & (pred == 0)).sum()),
                flips=int((pred != base).sum()), max_abs_diff=float(np.max(np.abs(margin-ref))),
                passed=drop <= MAX_ACC_DROP_PP and new_fn <= MAX_NEW_FN)


def evaluate(split, ids, y, scores, folds=None):
    rows, records = [], []
    ref = scores[32]
    for bits, margin in scores.items():
        scheme = name(bits)
        rows.append(dict(scheme=scheme, **metrics(y, margin, ref)))
        records.append(pd.DataFrame(dict(
            sample_id=ids, fold=folds if folds is not None else 0, scheme=scheme,
            y_raw=y, margin_benign=margin, pred_raw=(margin >= 0).astype(int),
            flipped=(margin >= 0) != (ref >= 0))))
    save_csv(OUT / f"{split}_predictions.csv", pd.concat(records, ignore_index=True))
    save_csv(OUT / f"{split}_metrics.csv", rows)
    return rows


def choose_width(estimator, X, y, ids):
    # Same tuned hyperparameters; every prediction comes from a fold excluding that row.
    folds = np.zeros(len(y), dtype=int)
    scores = {b: np.empty(len(y), np.float32) for b in WIDTHS}
    for fold, (tr, va) in enumerate(StratifiedKFold(5).split(X, y), 1):
        fitted = clone(estimator).fit(X.iloc[tr], y[tr])
        network = RBFNetwork.from_svm(fitted)
        folds[va] = fold
        for b in WIDTHS:
            scores[b][va] = RBFNetwork.decode(network.encode(b)).decision_function(X.iloc[va])
    assert folds.min() == 1
    rows = evaluate("oof", ids, y, scores, folds)
    accepted = [r["scheme"] for r in rows if r["passed"] and r["scheme"] != "FP32"]
    selection = dict(max_acc_drop_pp=MAX_ACC_DROP_PP, max_new_fn=MAX_NEW_FN,
                     validation="five training folds, fixed SVM hyperparameters",
                     accepted=accepted, candidate=accepted[-1] if accepted else None)
    save_json(OUT / "selection.json", selection)
    return selection


def main():
    MODELS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    subprocess.run([sys.executable, str(ROOT/"original"/"data.py")], cwd=ROOT, check=True)
    X, y = load_train_data(ROOT / "datasets/train")
    data = load_breast_cancer()
    tr, te = train_test_split(np.arange(len(data.target)), test_size=0.2,
                              random_state=42, stratify=data.target)
    np.testing.assert_allclose(X, data.data[tr], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(y, data.target[tr])
    save_json(OUT / "split.json", dict(train=tr.tolist(), test=te.tolist(),
                                      features=list(X.columns), labels=["malignant", "benign"]))
    grid = grid_search_best_model(X, y, cv=5, n_jobs=1)
    save_csv(OUT / "grid_search.csv", grid.cv_results_)
    svm = grid.best_estimator_
    network = RBFNetwork.from_svm(svm)
    joblib.dump(svm, MODELS / "best_model.joblib")
    selection = choose_width(svm, X, y.to_numpy(), tr)
    print("Training-only width selection:", selection)
    test = pd.read_csv(ROOT / "datasets/test/X_test.csv")
    yt = pd.read_csv(ROOT / "datasets/test/y_test.csv")["target"].to_numpy()
    np.testing.assert_allclose(test, data.data[te], rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(yt, data.target[te])
    reference = svm.decision_function(test)
    original_prediction = svm.predict(test)
    scores, storage = {}, []
    n, d = network.centers.shape
    for bits in WIDTHS:
        path = MODELS / (name(bits) + ".rbq")
        path.write_bytes(network.encode(bits))
        loaded = RBFNetwork.load(path)
        scores[bits] = loaded.decision_function(test)
        center_bytes, weight_bytes = (n*d*bits+7)//8, (n*bits+7)//8
        scale_bytes = 4*(d+1) if bits <= 8 else 0
        shared_bytes = 4*(2*d+2)
        size = path.stat().st_size
        assert size == 8 + shared_bytes + scale_bytes + center_bytes + weight_bytes
        storage.append(dict(scheme=name(bits), bits=bits, center_bytes=center_bytes,
                            weight_bytes=weight_bytes, scale_bytes=scale_bytes,
                            shared_bytes=shared_bytes, header_bytes=8, file_bytes=size,
                            compression=(MODELS/"FP32.rbq").stat().st_size/size))
    err = float(np.max(np.abs(scores[32]-reference)))
    agreement = int(((scores[32] >= 0) == original_prediction).sum())
    if agreement != len(yt) or err > 1e-4:
        raise RuntimeError("FP32 baseline mismatch. Check preprocessing, gamma and coefficient sign.")
    save_csv(OUT / "storage.csv", storage)
    save_csv(OUT / "equivalence.csv", dict(sample_id=te, y_raw=yt, svm_label=original_prediction,
                                         svm_margin=reference, fp32_margin=scores[32]))
    rows = evaluate("test", te, yt, scores)
    save_json(OUT / "run.json", dict(
        python=platform.python_version(), sklearn=sklearn.__version__, numpy=np.__version__,
        pandas=pd.__version__, grid_size=len(grid.cv_results_["params"]),
        best_params=grid.best_params_, cv_f1_benign=grid.best_score_,
        n_support=svm["svc"].n_support_.tolist(), source_dtype=str(reference.dtype),
        source_accuracy=float((original_prediction == yt).mean()),
        fp32_matches=agreement, max_fp32_margin_error=err, test_n=len(te),
        candidate=selection["candidate"], test_pass=next(
            (r["passed"] for r in rows if r["scheme"] == selection["candidate"]), None)))
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(storage).to_string(index=False))
    from plot import plot
    plot()


if __name__ == "__main__":
    main()
