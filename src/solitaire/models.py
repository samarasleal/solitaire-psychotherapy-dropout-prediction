import math

import torch
from torch import nn


class SafeGRURegressor(nn.Module):
    def __init__(self, emb_dim=768, hidden=64, layers=1, bidirectional=False, tab_dim=0, dropout=0.2):
        super().__init__()
        self.input_norm = nn.LayerNorm(emb_dim)
        self.rnn = nn.GRU(
            input_size=emb_dim,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if layers > 1 else 0.0)
        out_dim = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(out_dim + tab_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 1))
    def forward(self, x, tab=None):
        # x: [B, T, D]
        # 1) clamp + nan_to_num (safety)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = x.clamp(-5.0, 5.0)
        # 2) layernorm for stability
        x = self.input_norm(x)
        # 3) GRU
        _, h = self.rnn(x)   # h: [layers*D, B, hidden]
        if self.rnn.bidirectional:
            h_last = torch.cat([h[-2], h[-1]], dim=1)
        else:
            h_last = h[-1]   # [B, hidden]
        # 4) safety on h_last
        h_last = torch.nan_to_num(h_last, nan=0.0, posinf=0.0, neginf=0.0)
        h_last = h_last.clamp(-10.0, 10.0)
        if tab is not None:
            feat = torch.cat([h_last, tab], dim=1)
        else:
            feat = h_last
        out = self.head(feat)
        out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out


class SafeLSTMRegressor(nn.Module):
    def __init__(self, emb_dim=768, hidden=64, layers=1, bidirectional=False, tab_dim=0, dropout=0.2):
        super().__init__()
        self.input_norm = nn.LayerNorm(emb_dim)
        self.rnn = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden,
            num_layers=layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if layers > 1 else 0.0)
        out_dim = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.Linear(out_dim + tab_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 1))
    def forward(self, x, tab=None):
        # x: [B, T, D]
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = x.clamp(-5.0, 5.0)
        x = self.input_norm(x)
        _, (h, c) = self.rnn(x)  # h: [layers*D, B, hidden]
        if self.rnn.bidirectional:
            h_last = torch.cat([h[-2], h[-1]], dim=1)
        else:
            h_last = h[-1]  # [B, hidden]
        h_last = torch.nan_to_num(h_last, nan=0.0, posinf=0.0, neginf=0.0)
        h_last = h_last.clamp(-10.0, 10.0)
        if tab is not None:
            feat = torch.cat([h_last, tab], dim=1)
        else:
            feat = h_last
        out = self.head(feat)
        out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out


class SafePositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=300):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, T, d]
    def forward(self, x):
        # x: [B, T, d]
        return x + self.pe[:, : x.size(1), :]


class SafeTinyTransformerEncoderReg(nn.Module):
    def __init__(self, d_model=768, nhead=8, layers=1, dim_ff=1024, dropout=0.2, tab_dim=0):
        super().__init__()
        self.input_norm = nn.LayerNorm(d_model)
        self.pos = SafePositionalEncoding(d_model, max_len=300)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.head = nn.Sequential(
            nn.Linear(d_model + tab_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 1))
    def forward(self, x, tab=None):
        # safety on input
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = x.clamp(-5.0, 5.0)
        x = self.input_norm(x)
        z = self.encoder(self.pos(x))  # [B, T, d_model]
        z = torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        z = z.clamp(-10.0, 10.0)
        pooled = z.mean(dim=1)
        if tab is not None:
            feat = torch.cat([pooled, tab], dim=1)
        else:
            feat = pooled
        out = self.head(feat)
        out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        return out
