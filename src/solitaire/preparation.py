import numpy as np
import pandas as pd


def create_hazard_df(df):
    last_session = df.groupby("Patient_ID")["Session"].max().reset_index()
    last_session.columns = ["Patient_ID", "Last_session"]
    df = df.merge(last_session, on="Patient_ID", how="left")

    df["Dropout_session"] = np.where(df["Last_session"] < 8, df["Last_session"], np.nan)

    # y_next = 1 if dropout happens in the next session
    df["y_next"] = ((df["Dropout_session"].notna()) & (df["Session"] + 1 == df["Dropout_session"])).astype(int)

    # Remove the last session (it's impossible to predict the "next" session)
    hazard_df = df[df["Session"] < df["Last_session"]].copy()

    # Remove columns that can cause leakage
    hazard_df = hazard_df.drop(columns=["Last_session", "Dropout_session"])
    return hazard_df


def create_horizon2(df):
    df = df.copy()
    df["Session"] = df["Session"].astype(int)

    # dropout_session: last observed session if < 8 else NaN (completed)
    last_sess = df.groupby("Patient_ID")["Session"].max().rename("last_session")
    df = df.merge(last_sess, on="Patient_ID", how="left")
    df["dropout_session"] = np.where(df["last_session"] < 8, df["last_session"], np.nan)

    # horizon-2: dropout at t+1 OR t+2
    df["y_h2"] = (
        df["dropout_session"].notna() &
        (
            (df["Session"] + 1 == df["dropout_session"]) |
            (df["Session"] + 2 == df["dropout_session"])
        )
    ).astype(int)
    # remove helper cols (avoid leakage)
    df = df.drop(columns=["last_session", "dropout_session"])
    return df


def engagement_long_from_wide(df):
    rows = []
    for _, r in df.iterrows():
        pid = r["Patient_ID"]
        dates = [r.get(f"Recording{i}_Date", pd.NaT) for i in range(1, 9)]
        s1_date = dates[0]
        gaps = []
        for t in range(1, 9):  # session t
            dt = dates[t-1]
            if pd.isna(dt):
                continue
            # elapsed_time_so_far(t)
            elapsed = (dt - s1_date).days
            if t == 1:
                mean_gap = 0.0
                std_gap = 0.0
            else:
                gap_col = f"Days_Between_Sessions_{t-1}and{t}"
                gap_val = r.get(gap_col, np.nan)
                if pd.notna(gap_val):
                    gaps.append(float(gap_val))
                # cumulative untill t
                mean_gap = float(np.mean(gaps)) if len(gaps) else 0.0
                std_gap  = float(np.std(gaps))  if len(gaps) else 0.0
            rows.append({
                "Patient_ID": pid,
                "Session": int(t),
                "elapsed_time_so_far": float(elapsed),
                "mean_gap_so_far": float(mean_gap),
                "std_gap_so_far": float(std_gap),
            })
    return pd.DataFrame(rows)
