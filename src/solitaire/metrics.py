import numpy as np


def fbeta_from_probs(y_true, y_prob, beta=2.0, tau=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= tau).astype(int)
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    b2 = beta * beta
    return (1+b2) * prec * rec / (b2 * prec + rec) if (prec + rec) else 0.0


def calibrate_tau_f2(y_true_train, y_prob_train, beta=2.0):
    y_true_train = np.asarray(y_true_train).astype(int)
    y_prob_train = np.asarray(y_prob_train).astype(float)

    # 1) guard: no positives -> fallback
    if y_true_train.sum() == 0:
        return 0.5, 0.0

    taus = np.linspace(0.05, 0.95, 19)
    scores = [fbeta_from_probs(y_true_train, y_prob_train, beta=beta, tau=t) for t in taus]
    best = np.max(scores)

    # 2) tie-break: choose *smallest* tau among ties (favor recall)
    best_taus = taus[np.where(np.isclose(scores, best))[0]]
    best_tau = float(np.min(best_taus))
    return best_tau, float(best)


def calibrate_tau_quantile(y_prob_train, q=0.85):
    y_prob_train = np.asarray(y_prob_train, dtype=float)
    y_prob_train = y_prob_train[np.isfinite(y_prob_train)]
    if y_prob_train.size == 0:
        return 0.6
    return float(np.quantile(y_prob_train, q))


def has_k_consecutive_above(y_prob, tau, k=2):
    flags = (np.asarray(y_prob) >= tau).astype(int)
    run = 0
    for f in flags:
        run = run + 1 if f else 0
        if run >= k:
            return True
    return False
