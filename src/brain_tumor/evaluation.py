"""Calcul des métriques et des intervalles de confiance."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def classification_metrics(y, probabilities, class_names, threshold=0.5):
    y = np.asarray(y)
    p = np.asarray(probabilities, dtype=float)
    binary = len(class_names) == 2 and (p.ndim == 1 or p.shape[-1] == 1)
    p = p.reshape(-1) if binary else p
    labels = np.arange(len(class_names))
    # Vérification des entrées : labels entiers connus, probabilités entre 0 et 1.
    if (
        len(y) == 0
        or len(y) != len(p)
        or y.dtype.kind not in "iu"
        or not np.isin(y, labels).all()
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
    ):
        raise ValueError("Labels entiers et probabilités entre 0 et 1 attendus")
    if not binary and not np.allclose(p.sum(axis=1), 1, atol=1e-4):
        raise ValueError("Les probabilités de chaque image doivent sommer à 1")
    pred = (p >= threshold).astype(int) if binary else p.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, pred, labels=labels, average="binary" if binary else "macro", zero_division=0
    )
    result = {
        "n": len(y),
        "class_names": class_names,
        "class_counts": np.bincount(y, minlength=len(labels)).tolist(),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "averaging": "positive_class" if binary else "macro_over_declared_classes",
        "balanced_accuracy": float(balanced_accuracy_score(y, pred))
        if len(np.unique(y)) > 1
        else None,
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y, pred, labels=labels, target_names=class_names, output_dict=True, zero_division=0
        ),
    }
    if binary:
        result.update(
            threshold=float(threshold),
            brier_score=float(brier_score_loss(y, p)),
            roc_auc=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
            average_precision=float(average_precision_score(y, p))
            if len(np.unique(y)) == 2
            else None,
        )
        bins = np.minimum((p * 10).astype(int), 9)
        result["ece_10_bins"] = float(
            sum(
                np.mean(bins == k) * abs(p[bins == k].mean() - y[bins == k].mean())
                for k in range(10)
                if np.any(bins == k)
            )
        )
        tn, fp, fn, tp = np.asarray(result["confusion_matrix"]).ravel()
        result["specificity"] = float(tn / (tn + fp)) if tn + fp else None
    return result


def group_bootstrap(y, pred, groups, n_classes, repetitions=2000, seed=42):
    """Bootstrap par groupe (patient) : on tire des patients, pas des images.

    Ces intervalles valent pour ce dataset et ce modèle, pas pour un usage clinique.
    """
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    if not (len(y) == len(pred) == len(groups)) or not len(y):
        raise ValueError("Matching nonempty arrays required")
    # Pourquoi par patient : les coupes d'un même patient se ressemblent, donc tirer
    # les images une par une donnerait des intervalles trop étroits (trop optimistes).
    unique, inverse = np.unique(groups, return_inverse=True)
    counts = np.zeros((len(unique), n_classes * n_classes), dtype=np.int64)
    np.add.at(counts, (inverse, y * n_classes + pred), 1)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repetitions):
        cm = (
            counts[rng.integers(0, len(unique), len(unique))]
            .sum(axis=0)
            .reshape(n_classes, n_classes)
        )
        tp = np.diag(cm)
        precision = np.divide(
            tp, cm.sum(axis=0), out=np.zeros(n_classes), where=cm.sum(axis=0) != 0
        )
        recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(n_classes), where=cm.sum(axis=1) != 0)
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros(n_classes),
            where=precision + recall != 0,
        )
        values.append(
            [
                tp.sum() / cm.sum(),
                precision[1] if n_classes == 2 else precision.mean(),
                recall[1] if n_classes == 2 else recall.mean(),
                f1[1] if n_classes == 2 else f1.mean(),
            ]
        )
    intervals = np.quantile(values, [0.025, 0.975], axis=0)
    return {
        "method": "percentile allocation-group bootstrap",
        "repetitions": repetitions,
        "seed": seed,
        "groups": len(unique),
        "confidence_level": 0.95,
        "intervals": {
            name: intervals[:, i].tolist()
            for i, name in enumerate(("accuracy", "precision", "recall", "f1"))
        },
    }


def select_threshold(y_validation, probabilities):
    """Ancienne règle : maximiser le rappel sur la validation, puis la précision, puis le F1.

    Ça choisit un seuil de décision, ça ne calibre pas les probabilités.
    """
    scores = []
    for threshold in np.arange(0.20, 0.81, 0.01):
        result = classification_metrics(
            y_validation, probabilities, ["no_tumor", "tumor"], threshold
        )
        scores.append(((result["recall"], result["precision"], result["f1"]), float(threshold)))
    return max(scores, key=lambda x: x[0])[1]


def select_threshold_youden(y_validation, probabilities):
    """Choisit le seuil qui maximise sensibilité + spécificité - 1 sur la validation (indice de Youden)."""
    y = np.asarray(y_validation)
    p = np.asarray(probabilities, dtype=float).ravel()
    best = None
    for threshold in np.arange(0.05, 0.96, 0.01):
        pred = p >= threshold
        youden = pred[y == 1].mean() + (~pred[y == 0]).mean() - 1
        if best is None or youden > best[0] + 1e-12:
            best = (youden, float(threshold))
    return best[1]
