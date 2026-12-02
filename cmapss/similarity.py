"""Méthode par ressemblance (principe de Wang et al., gagnants du concours PHM08) : on résume l'usure d'un moteur par
quelques « indicateurs de santé » lissés, on cherche dans les moteurs d'entraînement les moments dont l'historique récent
ressemble le plus au sien, et on moyenne ce qu'il leur restait à vivre.

Indicateurs, appris sur les moteurs d'entraînement du pli : une combinaison linéaire des écarts au début de vie lissés qui
suit la RUL, puis les premières composantes principales de ce que cette combinaison n'explique pas.
"""
import time

import numpy as np

from .loader import DELTA_FEATURES
from .tab import _ewm
from .traj import AGE_SCALE


def _smoothed(tab, alpha):
    d = tab.values[:, tab.cols(DELTA_FEATURES)]
    S = np.empty_like(d)
    for s, n in zip(tab.start, tab.length):
        S[s:s + n] = _ewm(d[s:s + n], alpha)
    return S


def health(tab, ends, alpha=0.1, n_extra=2, cap=130, ridge=10.0):
    """Apprend les indicateurs de santé sur les lignes `ends`. Renvoie une fonction table -> (lignes, 1 + n_extra)."""
    S = _smoothed(tab, alpha)
    A = S[ends].astype(np.float64)
    mu = A.mean(0)
    A -= mu
    y = np.minimum(tab.rul[ends], cap).astype(np.float64)
    y -= y.mean()
    w = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ y)
    parts = [(w, 1.0 / (A @ w).std())]
    if n_extra:
        u = (A @ w) / np.linalg.norm(A @ w)
        R = A - np.outer(u, u @ A)
        _, vec = np.linalg.eigh(R.T @ R)
        for k in range(1, n_extra + 1):
            v = vec[:, -k]
            parts.append((v, 0.5 / (A @ v).std()))
    M = np.stack([v * c for v, c in parts], axis=1)

    def apply(tb):
        return ((_smoothed(tb, alpha) - mu) @ M).astype(np.float32)

    return apply


def predict(tab, ends, rows, query=None, length=60, stride=3, k=100, temperature=1.0, age_weight=1.0, cap=170, alpha=0.1,
            n_extra=2, device="cuda", batch=1024):
    """Prédiction aux lignes `rows` de `query` (par défaut `tab`), à partir des historiques de `tab` finissant aux lignes
    `ends` (moteurs d'entraînement)."""
    import torch
    t0 = time.perf_counter()
    model = health(tab, ends, alpha=alpha, n_extra=n_extra)
    back = torch.arange(length - 1, -1, -stride, device=device)

    def vectorizer(tb):
        H = torch.from_numpy(model(tb)).to(device)
        start = torch.from_numpy(tb.start[tb.engine]).to(device)
        age = torch.from_numpy((tb.cycle / AGE_SCALE).astype(np.float32)).to(device)

        def vectors(idx):
            pos = torch.maximum(idx.unsqueeze(1) - back.unsqueeze(0), start[idx].unsqueeze(1))
            v = H.index_select(0, pos.reshape(-1)).view(len(idx), -1) / (len(back) ** 0.5)
            return torch.cat([v, age_weight * age[idx].unsqueeze(1)], dim=1)

        return vectors

    train_vectors = vectorizer(tab)
    query_vectors = train_vectors if query is None else vectorizer(query)
    E = torch.from_numpy(np.asarray(ends)).to(device)
    C = train_vectors(E)
    c2 = (C ** 2).sum(1)
    target = torch.from_numpy(np.minimum(tab.rul[ends], cap).astype(np.float32)).to(device)
    R = torch.as_tensor(np.asarray(rows), device=device)
    out = []
    for i in range(0, len(R), batch):
        Q = query_vectors(R[i:i + batch])
        d2 = (Q ** 2).sum(1, keepdim=True) + c2.unsqueeze(0) - 2.0 * (Q @ C.T)
        top, j = torch.topk(d2, k, dim=1, largest=False)
        top = top.clamp(min=0.0)
        scale = top[:, k // 4:k // 4 + 1] + 1e-3
        w = torch.exp(-(top - top[:, :1]) / (temperature * scale))
        out.append((w * target[j]).sum(1) / w.sum(1))
    return torch.cat(out).cpu().numpy(), {"seconds": round(time.perf_counter() - t0, 1)}
