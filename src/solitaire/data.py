import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

KEYS = ["Patient_ID", "Session"]
ACOUSTIC = [f"MFCC{i}_mean" for i in range(1, 14)] + ["F0_mean", "F0_std"]
ENGAGEMENT = ["elapsed_time_so_far", "mean_gap_so_far", "std_gap_so_far"]
TARGET = "y_h2"


def read_table(path):
    return pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path)


def require_columns(frame, columns):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")


def load_sessions(path, *, tab_cols, embeddings=True, embedding_root=None, engagement=None, exclude=("2",), training=True):
    frame = read_table(path)
    require_columns(frame, KEYS + ([TARGET] if training else []) + (["Embedding_npy"] if embeddings else []))
    if training:
        frame = frame.loc[~frame.Patient_ID.astype(str).isin(exclude)].copy()
    if frame.Patient_ID.isna().any():
        raise ValueError("Patient_ID is required for every row")
    sessions = pd.to_numeric(frame.Session, errors="raise")
    if not sessions.isin(range(1, 9)).all():
        raise ValueError("Session must be an integer from 1 to 8")
    frame["Session"] = sessions.astype(int)
    if frame.duplicated(KEYS).any():
        raise ValueError("Expected one row per patient and session")
    if training:
        frame[TARGET] = pd.to_numeric(frame[TARGET], errors="raise")
        if not frame[TARGET].isin([0, 1]).all():
            raise ValueError("y_h2 must contain only binary targets")
        frame["event_session"] = frame.groupby("Patient_ID").Session.transform("max")
    if embeddings:
        present = frame.Embedding_npy.map(lambda value: isinstance(value, str) and bool(value.strip()))
        if not present.all():
            if not training:
                raise ValueError("Embedding_npy is required for every prediction row")
            logging.info("Skipping %d sessions without embeddings", (~present).sum())
        frame = frame.loc[present].copy()
        root = embedding_root or path.parent
        frame["Embedding_npy"] = frame.Embedding_npy.map(lambda value: str(root / Path(value.strip())))
    if engagement is not None:
        extra = read_table(engagement)
        require_columns(extra, KEYS + ENGAGEMENT)
        before = len(frame)
        frame = frame.merge(extra[KEYS + ENGAGEMENT], on=KEYS, validate="one_to_one", sort=False)
        if before != len(frame):
            if not training:
                raise ValueError("Engagement features are missing for one or more prediction rows")
            logging.warning("Engagement join dropped %d sessions", before - len(frame))
    require_columns(frame, tab_cols)
    frame[tab_cols] = frame[tab_cols].apply(pd.to_numeric, errors="raise")
    if frame.empty:
        raise ValueError("No eligible sessions")
    return frame.reset_index(drop=True)


class EmbeddingDataset(Dataset):
    def __init__(self, frame, tab_cols, cache, max_steps=256, embedding_dim=768):
        self.paths = frame.Embedding_npy.tolist()
        self.targets = frame[TARGET].to_numpy(dtype=np.float32) if TARGET in frame else np.zeros(len(frame), np.float32)
        self.tabs = frame[tab_cols].to_numpy(dtype=np.float32)
        self.cache = cache
        self.max_steps = max_steps
        self.embedding_dim = embedding_dim

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        key = (path, self.max_steps, self.embedding_dim)
        if key not in self.cache:
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.ndim != 2 or not len(array) or array.shape[1] != self.embedding_dim:
                raise ValueError(f"Expected nonempty [steps, {self.embedding_dim}] embedding: {path}")
            array = array[:self.max_steps].astype(np.float32)
            array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
            self.cache[key] = torch.from_numpy(array).clamp(-8, 8)
        return self.cache[key], self.targets[index], self.tabs[index]


def collate_sessions(batch):
    # Batch equal-length sequences together without inserting padding into the recurrent state.
    positions = {}
    for index, (sequence, _, _) in enumerate(batch):
        positions.setdefault(len(sequence), []).append(index)
    groups = [(indices, torch.stack([batch[i][0] for i in indices])) for indices in positions.values()]
    order = np.argsort([i for indices, _ in groups for i in indices])
    targets = torch.tensor([row[1] for row in batch], dtype=torch.float32).reshape(-1, 1)
    tabs = torch.from_numpy(np.stack([row[2] for row in batch]))
    return groups, order, targets, torch.nan_to_num(tabs, nan=0.0, posinf=0.0, neginf=0.0)


def balanced_sampler(labels):
    counts = np.bincount(labels, minlength=2)
    weights = 1.0 / counts[labels]
    return WeightedRandomSampler(weights, len(weights), replacement=True)
