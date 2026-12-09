"""Exact unbinned PR metrics, explicit task grouping, fixed 40-term best proxy."""
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score
from data_pipeline import CATEGORIES

PROXY_METRICS = ('I-AP', 'I-F1-max', 'P-AP', 'P-F1-max')
TASKS = ('logical_anomalies', 'structural_anomalies')


def pr_metrics(labels, scores):
    labels, scores = np.asarray(labels).ravel(), np.asarray(scores).ravel()
    if labels.size == 0 or labels.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError('Invalid/empty prediction arrays')
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError('Both positive and negative targets are required')
    precision, recall, _ = precision_recall_curve(labels, scores)
    # Same non-interpolated AP as sklearn.average_precision_score, reuse one exact sort for F1.
    ap = -np.sum(np.diff(recall) * precision[:-1])
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(precision), where=(precision + recall) != 0)
    return {'AP': float(ap), 'F1-max': float(f1.max())}


def task_metrics(image_scores, pixel_scores, labels, masks, kinds, full=False):
    result = {}
    kinds = np.asarray(kinds)
    if not set(kinds).issubset({'good', *TASKS}):
        raise ValueError('Unknown defect type')
    for task in TASKS:
        select = (kinds == 'good') | (kinds == task)
        if not np.any(kinds == task) or not np.any(kinds == 'good'):
            raise ValueError(f'Missing normal or {task} test examples')
        y, scores = np.asarray(labels)[select], np.asarray(image_scores)[select]
        mask, pixels = np.asarray(masks)[select], np.asarray(pixel_scores)[select]
        metric = {f'I-{k}': v for k, v in pr_metrics(y, scores).items()}
        metric.update({f'P-{k}': v for k, v in pr_metrics(mask, pixels).items()})
        metric['I-AUC'] = float(roc_auc_score(y, scores))
        if full:
            from utils.metrics import compute_pro
            metric['P-AUC'] = float(roc_auc_score(mask.ravel(), pixels.ravel()))
            metric['AUPRO'] = float(compute_pro(pixels, mask)['PRO'])
        result[task] = metric
    result['Log-iAUC'] = result[TASKS[0]]['I-AUC']
    result['Str-iAUC'] = result[TASKS[1]]['I-AUC']
    result['mean-iAUC'] = (result['Log-iAUC'] + result['Str-iAUC']) / 2
    return result


def cheap_proxy(results):
    if set(results) != set(CATEGORIES):
        raise ValueError('Best selection requires exactly five categories')
    values = [results[c][t][m] for c in CATEGORIES for t in TASKS for m in PROXY_METRICS]
    if any(not np.isfinite(x) or not 0 <= x <= 1 for x in values):
        raise ValueError('Invalid selection metric; refusing to choose best')
    return float(np.mean(values))


def image_scores(anomaly_map, ratio):
    if not 0 <= ratio <= 1:
        raise ValueError('Invalid image-score ratio')
    flat = anomaly_map.flatten(1)
    if ratio == 0:
        return flat.max(dim=1).values
    k = int(flat.shape[1] * ratio)
    if k < 1:
        raise ValueError('Top-pixel fraction selects no pixels')
    # Exact same selected values as full descending sort; only selected top k are sorted.
    return flat.topk(k, dim=1, sorted=True).values.mean(dim=1)
