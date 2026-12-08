import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from solitaire.data import ACOUSTIC, ENGAGEMENT, load_sessions
from solitaire.experiments import summarize_patients, warning_summary
from solitaire.neural import load_model, make_loader, patient_decision, score
from solitaire.preparation import create_horizon2


class Workflows(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(42)
        for size in (2, 3):
            np.save(self.root / f"{size}.npy", rng.normal(size=(size, 768)).astype(np.float32))
        rows = []
        for patient in range(10, 18):
            last = 6 if patient % 2 else 8
            for session in range(last, 0, -1):
                rows.append({"Patient_ID": patient, "Session": session, "Embedding_npy": f"{2 + session % 2}.npy",
                             **dict(zip(ACOUSTIC, rng.normal(size=len(ACOUSTIC))))})
        self.frame = create_horizon2(pd.DataFrame(rows))
        self.table = self.root / "sessions.xlsx"
        self.frame.to_excel(self.table, index=False)
        self.engagement = self.root / "engagement.csv"
        self.frame[["Patient_ID", "Session"]].assign(**{col: 0.0 for col in ENGAGEMENT}).to_csv(self.engagement, index=False)

    def cli(self, *args):
        process = subprocess.run([sys.executable, "-m", "solitaire.cli", *map(str, args)], capture_output=True,
                                 text=True, env={**os.environ, "MPLBACKEND": "Agg"})
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)

    def test_existing_gru_experiments(self):
        for preset, stem, variants in [("exp1-gru", "Exp1_GRU", 2), ("exp2-gru", "Exp2_GRU", 6),
                                       ("exp3-eng", "Exp3_GRU", 1)]:
            out = self.root / preset
            extra = ["--engagement", self.engagement] if preset == "exp3-eng" else []
            self.cli("evaluate", preset, "--table", self.table, "--output", out, "--epochs", 1, "--device", "cpu", *extra)
            rows = pd.read_excel(out / f"{stem}.xlsx")
            self.assertEqual(len(rows), 8 * variants)
            self.assertEqual(rows.Session.iloc[0], "[1, 2, 3, 4, 5, 6, 7, 8]")
            self.assertEqual(json.loads((out / "run.json").read_text())["resolved_device"], "cpu")
            if preset != "exp1-gru":
                self.assertGreater((out / f"{stem}_RISK.png").stat().st_size, 0)

    def test_mlp(self):
        out = self.root / "mlp"
        self.cli("evaluate", "exp1-mlp", "--table", self.table, "--output", out, "--device", "cpu")
        self.assertEqual(len(pd.read_excel(out / "MLP.xlsx")), 8)

    def test_checkpoint_round_trip_and_batch_order(self):
        checkpoint = self.root / "model.pt"
        self.cli("train", "--table", self.table, "--output", checkpoint, "--epochs", 1, "--device", "cpu")
        table = self.root / "prediction.csv"
        self.frame.drop(columns="y_h2").to_csv(table, index=False)
        out = self.root / "scores.csv"
        self.cli("predict", "--table", table, "--output", out, "--checkpoint", checkpoint, "--device", "cpu")
        self.assertEqual(len(pd.read_csv(out)), len(self.frame))
        torch.set_num_threads(1)
        model, bundle = load_model(checkpoint, "cpu")
        frame = load_sessions(table, tab_cols=bundle["tab_cols"], training=False)
        one = score(model, make_loader(frame, ACOUSTIC, 1, {}), "cpu")
        mixed = score(model, make_loader(frame, ACOUSTIC, 7, {}), "cpu")
        np.testing.assert_allclose(one, mixed, rtol=1e-6)

    def test_prepare_and_seeded_repeat(self):
        raw = self.root / "unlabeled.csv"
        self.frame.drop(columns="y_h2").to_csv(raw, index=False)
        prepared = self.root / "prepared.csv"
        self.cli("prepare", "horizon2", "--table", raw, "--output", prepared)
        self.assertEqual(pd.read_csv(prepared).y_h2.tolist(), self.frame.y_h2.tolist())
        args = ["evaluate", "exp1-gru", "--table", prepared, "--epochs", 1, "--device", "cpu"]
        for name in ("repeat1", "repeat2"):
            self.cli(*args, "--output", self.root / name)
        first = pd.read_excel(self.root / "repeat1" / "Exp1_GRU.xlsx")
        second = pd.read_excel(self.root / "repeat2" / "Exp1_GRU.xlsx")
        pd.testing.assert_frame_equal(first, second)

    def test_metric_denominators(self):
        rows = [{"y_patient_true": y, "y_patient_pred": p} for y, p in [(1, 1), (1, 0), (0, 0)]]
        self.assertEqual(summarize_patients(rows)["BalAcc_Mean"], 0.75)
        alerts = [{"Patient_ID": patient, "Session": [1], "y_prob": [p], "tau": 0.5, "dropout_session": 4}
                  for patient, p in [(10, 0.7), (11, 0.3)]]
        self.assertEqual(warning_summary(alerts)["rate_lead_ge_1"], 0.5)
        self.assertEqual(patient_decision(np.array([0.6, 0.7, 0.2]), 0.5, "Consec")[1], 1)

    def test_event_session_survives_embedding_filter(self):
        frame = self.frame.copy()
        frame.loc[(frame.Patient_ID == 10) & (frame.Session == 8), "Embedding_npy"] = None
        frame.to_excel(self.table, index=False)
        sessions = load_sessions(self.table, tab_cols=ACOUSTIC)
        self.assertEqual(sessions.loc[sessions.Patient_ID == 10, "event_session"].unique().tolist(), [8])


if __name__ == "__main__":
    unittest.main()
