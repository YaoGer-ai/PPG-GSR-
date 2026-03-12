"""
Evaluation metrics for sleep staging models.
Computes Accuracy, Cohen's Kappa, Macro-F1, per-class metrics, and confusion matrix.
"""

import numpy as np


def compute_metrics(y_true, y_pred, class_names=None):
    """Compute comprehensive evaluation metrics.

    Args:
        y_true: ground truth labels, shape (N,)
        y_pred: predicted labels, shape (N,)
        class_names: list of class names (e.g., ['Wake', 'NREM', 'REM'])

    Returns:
        dict with all metrics
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    n_classes = max(y_true.max(), y_pred.max()) + 1
    if class_names is None:
        class_names = [f'Class_{i}' for i in range(n_classes)]

    # Confusion matrix
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    # Overall accuracy
    accuracy = np.trace(cm) / cm.sum()

    # Per-class precision, recall, f1
    precision = np.zeros(n_classes)
    recall = np.zeros(n_classes)
    f1 = np.zeros(n_classes)

    for i in range(n_classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp

        precision[i] = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall[i] = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1[i] = (2 * precision[i] * recall[i] / (precision[i] + recall[i])
                 if (precision[i] + recall[i]) > 0 else 0)

    macro_f1 = np.mean(f1)
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)

    # Cohen's Kappa
    total = cm.sum()
    po = accuracy  # observed agreement
    pe = 0
    for i in range(n_classes):
        pe += (cm[i, :].sum() * cm[:, i].sum()) / (total ** 2)
    kappa = (po - pe) / (1 - pe) if (1 - pe) > 0 else 0

    return {
        'accuracy': accuracy,
        'kappa': kappa,
        'macro_f1': macro_f1,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'per_class_f1': {class_names[i]: f1[i] for i in range(n_classes)},
        'per_class_precision': {class_names[i]: precision[i] for i in range(n_classes)},
        'per_class_recall': {class_names[i]: recall[i] for i in range(n_classes)},
        'confusion_matrix': cm,
        'class_names': class_names,
    }


def format_metrics(metrics, title=""):
    """Format metrics as a readable string."""
    lines = []
    if title:
        lines.append(f"{'='*60}")
        lines.append(f"  {title}")
        lines.append(f"{'='*60}")

    lines.append(f"  Accuracy:        {metrics['accuracy']:.4f}")
    lines.append(f"  Cohen's Kappa:   {metrics['kappa']:.4f}")
    lines.append(f"  Macro F1:        {metrics['macro_f1']:.4f}")
    lines.append(f"  Macro Precision: {metrics['macro_precision']:.4f}")
    lines.append(f"  Macro Recall:    {metrics['macro_recall']:.4f}")

    lines.append(f"\n  Per-class F1:")
    for name, val in metrics['per_class_f1'].items():
        lines.append(f"    {name:>10s}: {val:.4f}")

    cm = metrics['confusion_matrix']
    names = metrics['class_names']
    lines.append(f"\n  Confusion Matrix:")
    header = "  " + " " * 12 + "".join(f"{n:>8s}" for n in names)
    lines.append(header)
    for i, name in enumerate(names):
        row = f"  {name:>10s}  " + "".join(f"{cm[i, j]:>8d}" for j in range(len(names)))
        lines.append(row)

    lines.append(f"{'='*60}")
    return "\n".join(lines)
