import logging

import numpy as np
from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .data import ACOUSTIC, TARGET

GRID = {
    "mlp__hidden_layer_sizes": [(100,), (50, 50), (100, 50)],
    "mlp__learning_rate": ["constant", "adaptive"],
    "mlp__alpha": [0.0001, 0.001],
}


class BalancedMLP(MLPClassifier):
    def fit(self, X, y):
        return super().fit(X, y, sample_weight=compute_sample_weight("balanced", y))


def run_mlp(frame, seed):
    if not np.isfinite(frame[ACOUSTIC].to_numpy(dtype=float)).all():
        raise ValueError("The MLP baseline requires finite MFCC and F0 features")
    for patient in frame.Patient_ID.unique():
        held_out = frame.Patient_ID == patient
        train = frame.loc[~held_out]
        test = frame.loc[held_out].sort_values("Session")
        x, y = train[ACOUSTIC], train[TARGET]
        groups = train.Patient_ID
        per_class = train.groupby(TARGET).Patient_ID.nunique()
        if len(per_class) < 2 or per_class.min() < 2:
            raise ValueError("Each MLP training fold needs at least two patients contributing to each class")
        split_count = min(5, int(per_class.min()))
        folds = list(StratifiedGroupKFold(n_splits=split_count, shuffle=True, random_state=seed).split(x, y, groups))
        if any(y.iloc[indices].value_counts().reindex([0, 1], fill_value=0).min() < 2 for indices, _ in folds):
            raise ValueError("Insufficient examples per class for MLP inner folds")
        logging.info("Training MLP fold")
        estimator = Pipeline([("scale", StandardScaler()), ("mlp", BalancedMLP(random_state=seed, early_stopping=True))])
        grid = GridSearchCV(estimator, GRID, scoring="f1_macro", cv=folds, error_score="raise")
        grid.fit(x, y)
        train_probs = grid.predict_proba(x)[:, 1]
        thresholds = np.linspace(0.15, 0.95, 19)
        scores = [fbeta_score(y, train_probs >= tau, beta=2, zero_division=0) for tau in thresholds]
        tau = float(max(thresholds[np.argmax(scores)], np.quantile(train_probs, 0.90)))
        probs = grid.predict_proba(test[ACOUSTIC])[:, 1]
        pred = (probs >= tau).astype(int)
        true = test[TARGET].to_numpy(dtype=int)
        recall = recall_score(true, pred, pos_label=1, zero_division=0)
        specificity = recall_score(true, pred, pos_label=0, zero_division=0)
        yield {
            "Model": "MLPClassifier", "Patient_ID": patient, "Session": test.Session.tolist(), "tau": tau,
            "Best_Params": {k.removeprefix("mlp__"): v for k, v in grid.best_params_.items()},
            "y_true": true.tolist(), "y_pred": pred.tolist(), "y_prob": probs.tolist(),
            "Accuracy": float(np.mean(pred == true)), "Recall": (recall + specificity) / 2,
            "BalancedAccuracy": (recall + specificity) / 2, "Recall_Pos": recall, "Specificity": specificity,
            "Precision": precision_score(true, pred, zero_division=0), "F1_Score": f1_score(true, pred, zero_division=0),
        }
