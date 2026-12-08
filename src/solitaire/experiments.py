from itertools import product

import numpy as np
import pandas as pd

from .baseline import run_mlp
from .data import ACOUSTIC, ENGAGEMENT, load_sessions
from .neural import run_lopo

FEATURES = {"embeddings": [], "acoustic": ACOUSTIC, "engagement": ACOUSTIC + ENGAGEMENT}
PRESETS = {
    "exp1-gru": ("Exp1_GRU", 32, 8, [("embeddings", "fixed", "fixed"), ("acoustic", "fixed", "fixed")]),
    "exp2-gru": ("Exp2_GRU", 40, 10, list(product(["acoustic"], ["f2", "quant"], ["2Session", "Consec", "30perc"]))),
    "exp3-eng": ("Exp3_GRU", 40, 10, [("engagement", "f2", "30perc")]),
    "exp1-mlp": ("MLP", None, None, []),
}


def summarize_patients(results):
    true = np.array([row["y_patient_true"] for row in results], dtype=int)
    pred = np.array([row["y_patient_pred"] for row in results], dtype=int)
    tp = int(((true == 1) & (pred == 1)).sum())
    tn = int(((true == 0) & (pred == 0)).sum())
    positives, negatives = int(true.sum()), int((true == 0).sum())
    recall = tp / positives if positives else np.nan
    spec = tn / negatives if negatives else np.nan
    precision = tp / pred.sum() if pred.any() else np.nan
    denom = positives + int(pred.sum())
    return {"Accuracy_Macro_Mean": (true == pred).mean(), "BalAcc_Mean": (recall + spec) / 2,
            "Recall_Pos_Mean": recall, "Spec_Pos_Mean": spec, "Precision_Pos_Mean": precision,
            "F1_Pos_Mean": 2 * tp / denom if denom else np.nan,
            "TP": tp, "TN": tn, "FP": negatives - tn, "FN": positives - tp}


def run_experiment(args, device):
    stem, batch_size, epochs, variants = PRESETS[args.preset]
    if args.preset == "exp1-mlp":
        frame = load_sessions(args.table, tab_cols=ACOUSTIC, embeddings=False, exclude=args.exclude)
        results = pd.DataFrame(run_mlp(frame, args.seed))
        metrics = ["Recall", "Accuracy", "BalancedAccuracy", "Recall_Pos", "Specificity", "Precision", "F1_Score", "tau"]
        summary = {f"{metric}_{stat}": getattr(results[metric], stat)() for metric in metrics for stat in ("mean", "std")}
        results.to_excel(args.output / f"{stem}.xlsx", index=False)
        pd.DataFrame([summary]).to_excel(args.output / f"{stem}_SUMMARY.xlsx", index=False)
        return
    cache, results, summaries = {}, [], []
    for idx, (feature_set, calibration, rule) in enumerate(variants, 1):
        tabs = FEATURES[feature_set]
        frame = load_sessions(args.table, tab_cols=tabs, embedding_root=args.embedding_root,
                              engagement=args.engagement if feature_set == "engagement" else None, exclude=args.exclude)
        rows = list(run_lopo(frame, tabs, batch_size=args.batch_size or batch_size, epochs=args.epochs or epochs,
                             calibration=calibration, rule=rule, device=device, cache=cache))
        metadata = {"Dataset_Index": idx, "Features": feature_set, "Calibrate_tau": calibration, "Warn_rule": rule}
        summary = summarize_patients(rows)
        if args.preset in {"exp2-gru", "exp3-eng"}:
            summary.update(warning_summary(rows))
        summaries.append({**metadata, **summary})
        results.extend({**metadata, **row} for row in rows)
    summary_frame = pd.DataFrame(summaries)
    pd.DataFrame(results).to_excel(args.output / f"{stem}.xlsx", index=False)
    summary_frame.to_excel(args.output / f"{stem}_SUMMARY.xlsx", index=False)
    if args.preset in {"exp2-gru", "exp3-eng"}:
        from .warning import plot_three_risk_curves_informative, plt

        eligible = summary_frame.loc[summary_frame.Spec_Pos_Mean >= 0.50]
        if eligible.empty:
            eligible = summary_frame
        best = eligible.sort_values(["rate_lead_ge_1", "BalAcc_Mean", "F1_Pos_Mean"], ascending=False).iloc[0]
        selected = [row for row in results if row["Dataset_Index"] == best.Dataset_Index]
        fig = plot_three_risk_curves_informative(selected)
        fig.savefig(args.output / f"{stem}_RISK.png", dpi=150)
        plt.close(fig)
        best.to_frame().T.to_excel(args.output / f"{stem}_SELECTED.xlsx", index=False)


def warning_summary(rows):
    from .warning import build_risk_curve_df_from_result, early_warning_metrics_for_patient, summarize_early_warning

    metrics = [{"is_dropout": int(row["dropout_session"] is not None),
                **early_warning_metrics_for_patient(build_risk_curve_df_from_result(row), row["tau"], row["dropout_session"])}
               for row in rows]
    return summarize_early_warning(metrics)
