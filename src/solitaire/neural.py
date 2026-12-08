import logging
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import TARGET, EmbeddingDataset, balanced_sampler, collate_sessions
from .metrics import calibrate_tau_f2, calibrate_tau_quantile, has_k_consecutive_above
from .models import SafeGRURegressor, SafeLSTMRegressor, SafeTinyTransformerEncoderReg

MODEL_TYPES = {"GRU": SafeGRURegressor, "LSTM": SafeLSTMRegressor, "TRANSFORMER": SafeTinyTransformerEncoderReg}


def seed_run(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if device == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def make_loader(frame, tab_cols, batch_size, cache, *, balanced=False):
    data = EmbeddingDataset(frame, tab_cols, cache)
    sampler = balanced_sampler(frame[TARGET].to_numpy(dtype=int)) if balanced else None
    return DataLoader(data, batch_size=batch_size, sampler=sampler, collate_fn=collate_sessions)


def forward_batch(model, batch, device):
    groups, order, targets, tabs = batch
    tabs = tabs.to(device)
    logits = [model(x.to(device), tabs[indices] if tabs.shape[1] else None) for indices, x in groups]
    return torch.cat(logits)[torch.as_tensor(order, device=device)], targets.to(device)


@torch.inference_mode()
def score(model, loader, device):
    model.eval()
    probs = [torch.sigmoid(forward_batch(model, batch, device)[0].clamp(-10, 10)).float().cpu() for batch in loader]
    return torch.cat(probs).numpy().reshape(-1)


def fit_model(frame, tab_cols, *, batch_size, epochs, calibration, device, cache, model_name="GRU"):
    model = MODEL_TYPES[model_name](tab_dim=len(tab_cols)).to(device)
    loader = make_loader(frame, tab_cols, batch_size, cache, balanced=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4,
                                  **({"fused": True} if device == "cuda" else {}))
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    for epoch in range(epochs):
        model.train()
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                logits, targets = forward_batch(model, batch, device)
                loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss at epoch {epoch + 1}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
    if calibration == "fixed":
        return model, 0.6
    probs = score(model, make_loader(frame, tab_cols, batch_size, cache), device)
    tau = calibrate_tau_f2(frame[TARGET].to_numpy(), probs)[0] if calibration == "f2" else calibrate_tau_quantile(probs)
    return model, tau


def patient_decision(probs, tau, rule):
    k = max(1, int(np.ceil(0.2 * len(probs))))
    risk = float(np.mean(np.partition(probs, -k)[-k:]))
    crossed = probs >= tau
    if rule == "2Session":
        prediction = crossed.sum() >= 2
    elif rule == "Consec":
        prediction = has_k_consecutive_above(probs, tau, k=2)
    elif rule == "30perc":
        prediction = crossed.mean() >= 0.30
    elif rule == "fixed":
        prediction = risk >= tau
    else:
        raise ValueError(f"Unknown warning rule: {rule}")
    return risk, int(prediction)


def run_lopo(frame, tab_cols, *, batch_size, epochs, calibration, rule, device, cache, model_name="GRU"):
    patients = frame.Patient_ID.unique()
    if len(patients) < 2:
        raise ValueError("LOPO requires at least two eligible patients")
    for index, patient in enumerate(patients, 1):
        logging.info("Training fold %d/%d", index, len(patients))
        held_out = frame.Patient_ID == patient
        train = frame.loc[~held_out]
        test = frame.loc[held_out].sort_values("Session")
        model, tau = fit_model(train, tab_cols, batch_size=batch_size, epochs=epochs, calibration=calibration,
                               device=device, cache=cache, model_name=model_name)
        probs = score(model, make_loader(test, tab_cols, max(1, batch_size // 4), cache), device)
        risk, pred = patient_decision(probs, tau, rule)
        labels = test[TARGET].to_numpy(dtype=int)
        true = int(labels.max())
        last = int(test.event_session.iloc[0])
        yield {
            "Model": model_name, "Patient_ID": patient, "Session": test.Session.tolist(), "y_true": labels.tolist(),
            "y_prob": probs.tolist(), "p_patient": risk, "y_patient_true": true, "y_patient_pred": pred,
            "tau": float(tau), "dropout_session": last if last < 8 else None,
            "REC": pred if true else np.nan, "SPEC": 1 - pred if not true else np.nan,
            "PREC": true if pred else np.nan, "F1": true * pred if true or pred else np.nan,
        }


def save_model(path, model, model_name, tab_cols, tau, rule):
    torch.save({"version": 1, "state_dict": model.state_dict(), "model": model_name,
                "tab_cols": list(tab_cols), "tau": float(tau), "rule": rule}, path)


def load_model(path, device):
    bundle = torch.load(path, map_location=device, weights_only=True)
    if bundle["version"] != 1:
        raise ValueError("Unsupported checkpoint version")
    model = MODEL_TYPES[bundle["model"]](tab_dim=len(bundle["tab_cols"])).to(device)
    model.load_state_dict(bundle["state_dict"])
    return model.eval(), bundle
