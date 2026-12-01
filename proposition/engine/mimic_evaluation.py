"""MIMIC9 comparison artifacts using the ordered test split and its IDs."""

from pathlib import Path
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def save_mimic_evaluation(result, test_csv, labels, output_dir):
    frame = pd.read_csv(test_csv)
    ids_path = Path(test_csv).with_name('ids_test.csv')
    ids = pd.read_csv(ids_path, dtype={'image_id': str})['image_id']
    gt = result.gt.numpy()
    scores = result.pred_proposition.numpy()
    if list(frame.columns[2:]) != list(labels) or not np.array_equal(gt, frame.iloc[:, 2:].to_numpy()):
        raise ValueError('Test labels or order do not match predictions')
    if len(ids) != len(frame) or ids.isna().any() or not (ids + '.png').equals(frame.iloc[:, 0].reset_index(drop=True)):
        raise ValueError('Test image IDs do not match test CSV image order')
    if scores.shape != gt.shape or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any() or (scores.sum(axis=1) <= 0).any():
        raise ValueError('Invalid sigmoid predictions')
    # Normalize in float64 so CSV round-tripping preserves row sums accurately.
    scores_for_normalization = scores.astype(np.float64)
    normalized = scores_for_normalization / scores_for_normalization.sum(axis=1, keepdims=True)
    y = gt.argmax(axis=1)
    predicted = scores.argmax(axis=1)

    def macro_auc(values):
        auc = [roc_auc_score(gt[:, i], values[:, i]) if np.unique(gt[:, i]).size == 2 else None for i in range(len(labels))]
        return float(np.mean(auc)) if all(value is not None for value in auc) else None

    metrics = {
        'accuracy': float(accuracy_score(y, predicted)),
        'balanced_accuracy': float(balanced_accuracy_score(y, predicted)),
        'macro_f1': float(f1_score(y, predicted, labels=np.arange(len(labels)), average='macro', zero_division=0)),
        'macro_auroc_ovr': macro_auc(scores),
        'macro_auroc_ovr_normalized': macro_auc(normalized),
        'per_class_f1': dict(zip(labels, map(float, f1_score(y, predicted, labels=np.arange(len(labels)), average=None, zero_division=0)))),
    }
    predictions = pd.DataFrame({'image_id': ids, 'y_true': y, 'y_pred': predicted,
                                'true_class': [labels[i] for i in y], 'pred_class': [labels[i] for i in predicted]})
    for i, name in enumerate(labels):
        predictions['p_' + name] = normalized[:, i]
        predictions['s_' + name] = scores[:, i]
    output = Path(output_dir) / 'evaluation_best'
    output.mkdir(parents=True, exist_ok=True)
    csv_tmp = output / 'predictions_test.csv.tmp'
    json_tmp = output / 'metrics_test.json.tmp'
    predictions.to_csv(csv_tmp, index=False)
    with json_tmp.open('w', encoding='utf-8') as handle:
        json.dump(metrics, handle, indent=2, allow_nan=False)
        handle.write('\n')
    os.replace(csv_tmp, output / 'predictions_test.csv')
    os.replace(json_tmp, output / 'metrics_test.json')
    return metrics
