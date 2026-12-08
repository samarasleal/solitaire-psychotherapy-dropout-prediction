import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_risk_curve_df_from_result(res):
    return pd.DataFrame({
        "Patient_ID": res["Patient_ID"],
        "Session":    res["Session"],
        "p_next":     res["y_prob"],
        "y_h2":       res.get("y_true", None)
    }).sort_values("Session")


def early_warning_metrics_for_patient(risk_curve_df, tau, dropout_session):
    crossed = risk_curve_df[risk_curve_df["p_next"] >= tau]
    warn_t = int(crossed["Session"].min()) if len(crossed) else None
    if dropout_session is None or (isinstance(dropout_session, float) and np.isnan(dropout_session)):
        return {"warn_t": warn_t, "lead_sessions": None, "detected": None}
    event_prev = int(dropout_session) - 1  
    if warn_t is None:
        return {"warn_t": None, "lead_sessions": None, "detected": 0}
    lead = event_prev - warn_t
    detected = 1 if lead >= 0 else 0
    return {"warn_t": warn_t, "lead_sessions": lead, "detected": detected}


def summarize_early_warning(all_patient_metrics):
    dropouts = [m for m in all_patient_metrics if m.get("is_dropout") == 1]

    any_alert = [1 if m.get("warn_t") is not None else 0 for m in dropouts]
    any_alert_rate = float(np.mean(any_alert)) if any_alert else 0.0

    def lead_val(m):
        ls = m.get("lead_sessions", None)
        if ls is None: 
            return None
        if isinstance(ls, float) and np.isnan(ls):
            return None
        return int(ls)

    leads_all = [lead_val(m) for m in dropouts]

    def rate_ge(k):
        vals = []
        for l in leads_all:
            vals.append(1 if (l is not None and l >= k) else 0)
        return float(np.mean(vals)) if vals else 0.0

    timely_detection_rate = rate_ge(0)
    rate_lead_ge_1 = rate_ge(1)
    rate_lead_ge_2 = rate_ge(2)

    leads_timely = [l for l in leads_all if (l is not None and l >= 0)]
    mean_lead_timely = float(np.mean(leads_timely)) if leads_timely else None

    return {
        "any_alert_rate": any_alert_rate,
        "timely_detection_rate": timely_detection_rate,  # = rate_lead_ge_0
        "rate_lead_ge_0": timely_detection_rate,
        "rate_lead_ge_1": rate_lead_ge_1,
        "rate_lead_ge_2": rate_lead_ge_2,
        "mean_lead_sessions_detected": mean_lead_timely
    }


def select_three_examples_informative(results):
    """
    Returns:
      best_early: dropout with max lead (detected==1)
      worst_or_missed: dropout with detected==0 if exists, else detected with min lead
      hard_completer: completer with highest max p_next (likely FP-ish)
    """
    dropouts = [r for r in results if r and r.get("dropout_session") is not None]
    completers = [r for r in results if r and r.get("dropout_session") is None]

    # compute EW stats for dropouts
    scored_dropouts = []
    for r in dropouts:
        curve = build_risk_curve_df_from_result(r)
        tau = r.get("tau", 0.6)
        m = early_warning_metrics_for_patient(curve, tau, r.get("dropout_session"))
        scored_dropouts.append((r, m))

    # best early = detected with max lead
    detected = [(r, m) for (r, m) in scored_dropouts if m["detected"] == 1 and m["lead_sessions"] is not None]
    if detected:
        best_early = max(detected, key=lambda x: x[1]["lead_sessions"])[0]
    else:
        # fallback: just pick any dropout
        best_early = scored_dropouts[0][0] if scored_dropouts else None

    # worst = missed if exists; else min lead among detected
    missed = [(r, m) for (r, m) in scored_dropouts if m["detected"] == 0]
    if missed:
        worst_or_missed = missed[0][0]  # any missed; could also pick one with largest dropout_session
    else:
        if detected:
            worst_or_missed = min(detected, key=lambda x: x[1]["lead_sessions"])[0]
        else:
            worst_or_missed = scored_dropouts[-1][0] if scored_dropouts else None

    # hard completer = highest max risk (most likely FP / alarming)
    if completers:
        def completer_score(r):
            y_prob = np.asarray(r.get("y_prob", []), dtype=float)
            if y_prob.size == 0:
                return -1.0
            return float(np.nanmax(y_prob))
        hard_completer = max(completers, key=completer_score)
    else:
        hard_completer = None

    return best_early, worst_or_missed, hard_completer


def plot_three_risk_curves_informative(results):
    best, worst, comp = select_three_examples_informative(results)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
    for ax, res, title in zip(
        axes,
        [best, worst, comp],
        ["Best early-warning dropout", "Missed/late-warning dropout", "Hard completer (FP-like)"]
    ):
        if res is None:
            ax.set_title(title + "\n(None)")
            ax.set_xlim(1, 8)
            ax.set_ylim(0, 1)
            continue
        curve = build_risk_curve_df_from_result(res)
        ax.plot(curve["Session"], curve["p_next"], marker="o")
        tau = res.get("tau", None)
        if tau is not None:
            ax.axhline(y=tau, linestyle="--")
        ds = res.get("dropout_session", None)
        if ds is not None and not (isinstance(ds, float) and np.isnan(ds)):
            ax.axvline(x=int(ds), linestyle=":")
        ax.set_title(f"{title}\nPatient {res['Patient_ID']}")
        ax.set_xlabel("Session")
        ax.set_ylim(0, 1)
        ax.set_xlim(1, 8)
        ax.set_xticks(range(1, 9))
    axes[0].set_ylabel("p_next")
    plt.tight_layout()
    return fig
