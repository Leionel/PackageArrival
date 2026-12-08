"""Stage V4-3b: Discrete-time survival hazard model family (`hazard`).

Strictly zero-leakage discrete hazard formulation over K=24 intervals:
  (0, 24], (24, 48], ..., (600, 720]
  - Signed samples (is_obs=True) receive mask=1, y=0 on survived buckets and y=1 on event bucket.
  - Censored samples (is_obs=False, c_i=elapsed_h=cutoff-issue_time) receive mask=1, y=0
    ONLY on buckets with right edge <= c_i, and mask=0 strictly on edges > c_i.
  - Inference outputs monotonic survival curve S_i(e_k) = prod_{j<=k} (1 - h_{i,j})
    inverted with GPD tail (>720h) to pred_mean and 11-quantile grid.
"""

from __future__ import annotations

import gc
import math
import time
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from src.sync_checkpoint import probe_hardware

HAZARD_EDGES: tuple[float, ...] = (
    24.0, 48.0, 72.0, 96.0, 120.0, 144.0,
    156.0, 168.0, 180.0, 192.0, 204.0, 216.0, 228.0, 240.0,
    264.0, 288.0, 312.0, 336.0, 384.0, 432.0, 480.0, 540.0, 600.0, 720.0,
)


def build_discrete_hazard_targets(
    y_lo: np.ndarray,
    is_obs: np.ndarray,
    elapsed_h: np.ndarray,
    edges: tuple[float, ...] | np.ndarray = HAZARD_EDGES,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal discrete hazard labels (y_haz, mask_haz) of shape (N, K)."""
    e_arr = np.asarray(edges, dtype=np.float64)
    n = len(is_obs)
    k_cnt = len(e_arr)
    obs = np.asarray(is_obs, dtype=bool)
    y_arr = np.asarray(y_lo, dtype=np.float64)
    el_arr = np.asarray(elapsed_h, dtype=np.float64)

    y_haz = np.zeros((n, k_cnt), dtype=np.float32)
    mask_haz = np.zeros((n, k_cnt), dtype=np.float32)

    # Signed samples: mask=1 through event bucket k* (all K if y_lo > e_arr[-1])
    if np.any(obs):
        obs_idx = np.flatnonzero(obs)
        k_star = np.searchsorted(e_arr, y_arr[obs_idx], side="left")  # 0..K
        grid_k = np.arange(k_cnt, dtype=np.int64)[None, :]
        mask_haz[obs_idx] = (grid_k <= k_star[:, None]).astype(np.float32)
        hit = k_star < k_cnt
        if np.any(hit):
            y_haz[obs_idx[hit], k_star[hit]] = 1.0

    # Censored samples: strictly mask=1, y=0 ONLY where edges[k] <= elapsed_h (never future!)
    cens = ~obs
    if np.any(cens):
        cens_idx = np.flatnonzero(cens)
        mask_haz[cens_idx] = (e_arr[None, :] <= el_arr[cens_idx, None]).astype(np.float32)

    return y_haz, mask_haz


def summarize_hazard_censoring(
    is_obs: np.ndarray,
    elapsed_h: np.ndarray,
    lgs_ids: np.ndarray,
    edges: tuple[float, ...] | np.ndarray = HAZARD_EDGES,
    y_lo: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize per-carrier observable risk-set exposure and right-censoring across edges."""
    e_arr = np.asarray(edges, dtype=np.float64)
    obs = np.asarray(is_obs, dtype=bool)
    el = np.asarray(elapsed_h, dtype=np.float64)
    lgs = np.asarray(lgs_ids, dtype=np.int64)

    if y_lo is None:
        # Exposure only depends on elapsed_h when censored; use elapsed_h proxy if y_lo omitted
        y_eff = el
    else:
        y_eff = np.asarray(y_lo, dtype=np.float64)
    _, mask = build_discrete_hazard_targets(y_eff, obs, el, e_arr)

    overall_exposure = mask.sum(axis=0).astype(np.int64).tolist()
    per_carrier: dict[str, Any] = {}
    for gid in np.unique(lgs):
        mg = lgs == gid
        exp_g = mask[mg].sum(axis=0).astype(np.int64)
        cens_rate_g = float(1.0 - np.mean(obs[mg]))
        per_carrier[str(int(gid))] = {
            "n_total": int(mg.sum()),
            "censored_frac": round(cens_rate_g, 5),
            "min_tail_exposure_240_720": int(exp_g[e_arr >= 240.0].min()) if np.any(e_arr >= 240.0) else int(exp_g.min()),
            "max_bucket_exposure_720": int(exp_g[-1]),
            "exposure_by_edge": [int(x) for x in exp_g.tolist()],
        }

    return {
        "edges": [float(x) for x in e_arr.tolist()],
        "n_total": int(len(obs)),
        "overall_censored_frac": round(float(1.0 - np.mean(obs)), 5),
        "overall_exposure_by_edge": overall_exposure,
        "carriers": per_carrier,
    }


def _enforce_monotonic_grid_local(
    mu: np.ndarray,
    q_mat: np.ndarray,
    taus: tuple[float, ...] | list[float],
    floor: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    taus_list = [float(t) for t in taus]
    m = np.maximum(mu, floor)
    q = np.maximum(q_mat.astype(np.float64, copy=True), floor[:, None])

    if 0.90 in taus_list and 0.97 in taus_list and 0.98 in taus_list:
        i90, i97, i98 = taus_list.index(0.90), taus_list.index(0.97), taus_list.index(0.98)
        cross = float(np.mean((q_mat[:, i97] < q_mat[:, i90]) | (q_mat[:, i98] < q_mat[:, i97])))
    else:
        cross = float(np.mean(np.any(np.diff(q_mat, axis=1) < 0.0, axis=1)))

    q = np.maximum.accumulate(q, axis=1)
    if 0.90 in taus_list:
        i90 = taus_list.index(0.90)
        q[:, i90:] = np.maximum(q[:, i90:], (m + 0.1)[:, None])
        q[:, i90:] = np.maximum.accumulate(q[:, i90:], axis=1)
    return m, q, cross


def survival_curves_to_quantiles_and_mean(
    s_curves: np.ndarray,
    edges: tuple[float, ...] | np.ndarray,
    taus: tuple[float, ...],
    pre_tg: np.ndarray,
    gpd_tail_xi: float = 0.20,
    max_rem_hours: float = 2000.0,
) -> dict[str, Any]:
    """Invert strictly monotonic survival curves S_i(e_k) + GPD tail (>edges[-1]) to pred_mean & quantiles."""
    e_arr = np.asarray(edges, dtype=np.float64)
    n, k_cnt = s_curves.shape
    if len(e_arr) != k_cnt:
        raise ValueError(f"edges len {len(e_arr)} != s_curves cols {k_cnt}")

    # Enforce strict bounds and monotonic non-increasing S_i across buckets
    s_mono = np.minimum.accumulate(np.clip(np.asarray(s_curves, dtype=np.float64), 0.0, 1.0), axis=1)
    x_grid = np.concatenate([[0.0], e_arr])  # (K+1,)
    s_full = np.column_stack([np.ones(n, dtype=np.float64), s_mono])  # (N, K+1)

    # Estimate per-package tail GPD scale from [e_ref, e_last] survival slope
    e_last = float(e_arr[-1])
    ref_idx = max(0, int(np.searchsorted(e_arr, e_last * 0.65, side="left")))
    e_ref = float(e_arr[ref_idx])
    s_ref = np.maximum(s_mono[:, ref_idx], 1e-6)
    s_anchor = np.clip(s_mono[:, -1], 0.0, 0.999)
    log_drop = np.maximum(np.log(np.maximum(s_ref / np.maximum(s_anchor, 1e-6), 1.0)), 0.05)
    sigma_tail = np.clip((e_last - e_ref) / log_drop, 12.0, 400.0)
    xi = float(np.clip(gpd_tail_xi, 0.0, 0.45))

    # Mean remaining hours: trapezoidal integration on [0, e_last] + capped GPD tail on [e_last, max_rem]
    dx = np.diff(x_grid)[None, :]
    int_body = np.sum(0.5 * (s_full[:, :-1] + s_full[:, 1:]) * dx, axis=1)
    u_cap = max(0.0, float(max_rem_hours) - e_last)
    if xi <= 1e-6:
        int_tail = s_anchor * sigma_tail * (1.0 - np.exp(-u_cap / sigma_tail))
    else:
        s_at_cap = s_anchor * np.power(1.0 + xi * u_cap / sigma_tail, -1.0 / xi)
        int_tail = (s_anchor * sigma_tail - s_at_cap * (sigma_tail + xi * u_cap)) / max(1.0 - xi, 1e-6)
    rem_mean = np.clip(int_body + int_tail, 1.0, float(max_rem_hours))

    # Quantiles: piecewise-linear inversion on [0, e_last], GPD inversion beyond e_last
    rem_qs = np.empty((n, len(taus)), dtype=np.float64)
    for j, tau in enumerate(taus):
        target_s = 1.0 - float(tau)
        q_col = np.empty(n, dtype=np.float64)
        in_body = target_s >= s_anchor
        if np.any(in_body):
            sb = s_full[in_body]
            # Find leftmost interval k where sb[:, k] >= target_s >= sb[:, k+1]
            # Count how many nodes have S > target_s (in 1..K)
            idx_k = np.clip(np.sum(sb > target_s, axis=1) - 1, 0, k_cnt - 1)
            rows_b = np.arange(sb.shape[0])
            s0 = sb[rows_b, idx_k]
            s1 = sb[rows_b, idx_k + 1]
            x0 = x_grid[idx_k]
            x1 = x_grid[idx_k + 1]
            denom = np.maximum(s0 - s1, 1e-9)
            frac = np.clip((s0 - target_s) / denom, 0.0, 1.0)
            q_col[in_body] = np.where((s0 - s1) > 1e-9, x0 + frac * (x1 - x0), x1)

        out_tail = ~in_body
        if np.any(out_tail):
            sa = np.maximum(s_anchor[out_tail], 1e-8)
            sig = sigma_tail[out_tail]
            ratio = np.maximum(sa / max(target_s, 1e-8), 1.0)
            if xi <= 1e-6:
                q_t = e_last + sig * np.log(ratio)
            else:
                q_t = e_last + (sig / xi) * (np.power(ratio, xi) - 1.0)
            q_col[out_tail] = np.clip(q_t, e_last, float(max_rem_hours))

        rem_qs[:, j] = np.clip(q_col, 1.0, float(max_rem_hours))

    pre = np.asarray(pre_tg, dtype=np.float64)
    mu, q_mat, cross = _enforce_monotonic_grid_local(pre + rem_mean, pre[:, None] + rem_qs, taus, pre + 1.0)
    return {
        "pred_mean": mu,
        "q_mat": q_mat,
        "raw_cross": cross,
        "s_mono": s_mono,
    }


_NNBase = nn.Module if nn is not None else object


class DiscreteHazardNet(_NNBase):
    """Lightweight PLR + CatDropout + 3-Block ResNet outputting K=24 discrete hazard logits."""

    def __init__(
        self,
        n_num: int,
        cat_cards: list[int],
        n_bins: int = len(HAZARD_EDGES),
        n_freq: int = 8,
        d_plr: int = 12,
        hidden: int = 256,
    ) -> None:
        if nn is None or torch is None:
            raise ImportError("PyTorch is required to instantiate DiscreteHazardNet")
        super().__init__()
        self.n_bins = int(n_bins)
        self.freq = nn.Parameter(torch.randn(n_num, n_freq) * 0.25)
        self.plr_proj = nn.Linear(n_num * (1 + 2 * n_freq), d_plr * 8)
        self.embs = nn.ModuleList()
        emb_tot = 0
        for card in cat_cards:
            dim = min(32, max(4, int(round(card ** 0.28 * 4))))
            self.embs.append(nn.Embedding(card + 1, dim))
            emb_tot += dim
        self.cat_dropout_p = 0.02

        in_dim = d_plr * 8 + emb_tot
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
            )
            for _ in range(3)
        ])
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, self.n_bins)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        ang = x_num.unsqueeze(-1) * self.freq.unsqueeze(0)
        plr = torch.cat([x_num, torch.sin(ang).flatten(1), torch.cos(ang).flatten(1)], dim=1)
        h_num = self.act(self.plr_proj(plr))

        emb_list = []
        for i, emb in enumerate(self.embs):
            idx = x_cat[:, i].clamp(0, emb.num_embeddings - 1)
            if self.training and self.cat_dropout_p > 0:
                mask = torch.rand_like(idx.float()) < self.cat_dropout_p
                idx = torch.where(mask, torch.zeros_like(idx), idx)
            emb_list.append(emb(idx))
        h = self.in_proj(torch.cat([h_num] + emb_list, dim=1))
        for blk in self.blocks:
            h = self.act(h + blk(h))
        return self.head(h)


def _masked_hazard_bce(
    logits: torch.Tensor,
    y_haz: torch.Tensor,
    mask_haz: torch.Tensor,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits.float(), y_haz.float(), reduction="none")
    masked = bce * mask_haz.float()
    return masked.sum() / torch.clamp(mask_haz.float().sum(), min=1.0)


def train_family_hazard(
    bundle: dict[str, Any],
    seed: int = 2026,
    epochs: int | None = None,
    max_train_rows: int = 1_800_000,
    batch_size: int = 4096,
    gpd_tail_xi: float = 0.20,
    aft_arrays: tuple[np.ndarray, ...] | None = None,
) -> dict[str, Any]:
    """Train K=24 discrete hazard network on full pre-cutoff (incl. censored) pool."""
    if torch is None or nn is None:
        raise ImportError("PyTorch is required to run train_family_hazard")

    from src.train_opt_suite import (
        LEGACY_QUANTILE_COLS,
        QUANTILE_COL_NAMES_V3,
        QUANTILE_GRID_V3,
        _build_or_load_aft_matrix,
    )

    t0 = time.time()
    tag = "OPT-HAZARD"
    use_v3_grid = bool(bundle.get("recipe", {}).get("use_v3_quantile_grid", False))
    eff_epochs = int(epochs if epochs is not None else 15)
    torch.manual_seed(seed + 409)
    np.random.seed(seed)

    hw = probe_hardware()
    use_gpu = bool(hw["gpu_available"])
    device = torch.device("cuda" if use_gpu else "cpu")
    if not use_gpu:
        torch.set_num_threads(min(8, int(hw["cpu_count"])))

    if aft_arrays is not None:
        X_num_all, X_cat_all, y_lo, _y_hi, is_obs, elapsed_h, lgs_ids = aft_arrays
    else:
        X_num_all, X_cat_all, y_lo, _y_hi, is_obs, elapsed_h, lgs_ids = _build_or_load_aft_matrix(bundle)

    n_all = len(y_lo)
    if (not use_gpu) and n_all > max_train_rows:
        rng_sub = np.random.default_rng(seed + 411)
        idx_sub = np.sort(rng_sub.choice(n_all, size=max_train_rows, replace=False))
        X_num_all = X_num_all[idx_sub]
        X_cat_all = X_cat_all[idx_sub]
        y_lo = y_lo[idx_sub]
        is_obs = is_obs[idx_sub]
        elapsed_h = elapsed_h[idx_sub]
        lgs_ids = lgs_ids[idx_sub]

    y_haz_all, mask_haz_all = build_discrete_hazard_targets(y_lo, is_obs, elapsed_h, HAZARD_EDGES)
    censor_summary = summarize_hazard_censoring(is_obs, elapsed_h, lgs_ids, HAZARD_EDGES, y_lo=y_lo)

    mu_x = X_num_all.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_num_all.std(axis=0, keepdims=True), 1e-4)
    X_tr_s = np.clip((X_num_all - mu_x) / sd_x, -8.0, 8.0).astype(np.float32)
    X_tg_s = np.clip((bundle["X_tg_num"] - mu_x) / sd_x, -8.0, 8.0).astype(np.float32)

    X_cat_clamped = X_cat_all.copy()
    cat_cards = [int(bundle["cat_card"][c]) for c in bundle["cat_cols"]]
    for j, card in enumerate(cat_cards):
        bad = (X_cat_clamped[:, j] < 0) | (X_cat_clamped[:, j] >= card)
        if np.any(bad):
            X_cat_clamped[bad, j] = 0

    rng = np.random.default_rng(seed + 413)
    va_mask = rng.random(len(y_lo)) < 0.08
    tr_idx = np.where(~va_mask)[0]
    va_idx = np.where(va_mask)[0]

    model = DiscreteHazardNet(
        n_num=X_tr_s.shape[1],
        cat_cards=cat_cards,
        n_bins=len(HAZARD_EDGES),
        hidden=256,
    ).to(device)

    # Empirical discrete hazard prior initialization on training split
    with torch.no_grad():
        tr_y_sum = y_haz_all[tr_idx].sum(axis=0)
        tr_m_sum = np.maximum(mask_haz_all[tr_idx].sum(axis=0), 1.0)
        p_init = np.clip(tr_y_sum / tr_m_sum, 1e-4, 0.999)
        logit_init = np.log(p_init / (1.0 - p_init)).astype(np.float32)
        model.head.bias.copy_(torch.from_numpy(logit_init).to(device))

    opt = torch.optim.AdamW(model.parameters(), lr=3.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(eff_epochs, 1), eta_min=2e-4)

    best_va = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    eff_bs = batch_size * 2 if use_gpu else batch_size
    print(
        f"[{tag}] Training DiscreteHazardNet(K={len(HAZARD_EDGES)}) ({device}, "
        f"n_tr={len(tr_idx):,}, obs={int(is_obs[tr_idx].sum()):,}, cens={int((~is_obs[tr_idx]).sum()):,}, epochs={eff_epochs})...",
        flush=True,
    )

    gpu_cached = False
    if use_gpu:
        try:
            X_tr_num_g = torch.from_numpy(X_tr_s).to(device)
            X_tr_cat_g = torch.from_numpy(X_cat_clamped).to(device)
            y_haz_g = torch.from_numpy(y_haz_all).to(device)
            m_haz_g = torch.from_numpy(mask_haz_all).to(device)
            gpu_cached = True
        except Exception as e:
            print(f"[{tag} INFO] GPU preload skipped ({e}), using host slicing.", flush=True)

    for ep in range(1, eff_epochs + 1):
        model.train()
        if gpu_cached:
            tr_t = torch.from_numpy(tr_idx).to(device)
            perm_g = tr_t[torch.randperm(len(tr_t), device=device)]
            for s in range(0, len(perm_g), eff_bs):
                b = perm_g[s : s + eff_bs]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(X_tr_num_g[b], X_tr_cat_g[b].long())
                loss = _masked_hazard_bce(logits, y_haz_g[b], m_haz_g[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        else:
            perm = rng.permutation(tr_idx)
            for s in range(0, len(perm), eff_bs):
                b = perm[s : s + eff_bs]
                xn = torch.from_numpy(X_tr_s[b]).to(device)
                xc = torch.from_numpy(X_cat_clamped[b]).long().to(device)
                yb = torch.from_numpy(y_haz_all[b]).to(device)
                mb = torch.from_numpy(mask_haz_all[b]).to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(xn, xc)
                loss = _masked_hazard_bce(logits, yb, mb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()

        model.eval()
        va_loss_num = 0.0
        va_mask_den = 0.0
        with torch.no_grad():
            if gpu_cached:
                va_t = torch.from_numpy(va_idx).to(device)
                for s in range(0, len(va_t), eff_bs * 2):
                    b = va_t[s : s + eff_bs * 2]
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        lg_va = model(X_tr_num_g[b], X_tr_cat_g[b].long())
                    bce = F.binary_cross_entropy_with_logits(lg_va.float(), y_haz_g[b].float(), reduction="none") * m_haz_g[b].float()
                    va_loss_num += float(bce.sum().item())
                    va_mask_den += float(m_haz_g[b].float().sum().item())
            else:
                for s in range(0, len(va_idx), eff_bs * 2):
                    b = va_idx[s : s + eff_bs * 2]
                    xn = torch.from_numpy(X_tr_s[b]).to(device)
                    xc = torch.from_numpy(X_cat_clamped[b]).long().to(device)
                    yb = torch.from_numpy(y_haz_all[b]).to(device)
                    mb = torch.from_numpy(mask_haz_all[b]).to(device)
                    bce = F.binary_cross_entropy_with_logits(model(xn, xc).float(), yb.float(), reduction="none") * mb.float()
                    va_loss_num += float(bce.sum().item())
                    va_mask_den += float(mb.float().sum().item())
        va_loss = va_loss_num / max(va_mask_den, 1.0)
        if va_loss < best_va:
            best_va = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep in (1, 5, 10, eff_epochs):
            print(f"  [{tag} ep={ep:02d}/{eff_epochs}] va_bce={va_loss:.5f} best={best_va:.5f} ({time.time()-t0:.1f}s)", flush=True)

    if gpu_cached:
        del X_tr_num_g, X_tr_cat_g, y_haz_g, m_haz_g
        torch.cuda.empty_cache()

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    n_tg = len(X_tg_s)
    s_curves = np.empty((n_tg, len(HAZARD_EDGES)), dtype=np.float64)
    X_tg_cat = bundle["X_tg_cat"].copy()
    for j, card in enumerate(cat_cards):
        bad = (X_tg_cat[:, j] < 0) | (X_tg_cat[:, j] >= card)
        if np.any(bad):
            X_tg_cat[bad, j] = 0

    with torch.no_grad():
        for s in range(0, n_tg, batch_size * 2):
            e = min(n_tg, s + batch_size * 2)
            xn = torch.from_numpy(X_tg_s[s:e]).to(device)
            xc = torch.from_numpy(X_tg_cat[s:e]).long().to(device)
            logits_tg = model(xn, xc).float()
            h_prob = torch.sigmoid(logits_tg).clamp(0.0, 1.0 - 1e-6)
            surv = torch.cumprod(1.0 - h_prob, dim=1)
            s_curves[s:e] = surv.cpu().numpy().astype(np.float64)

    taus = QUANTILE_GRID_V3 if use_v3_grid else (0.90, 0.97, 0.98)
    col_names = QUANTILE_COL_NAMES_V3 if use_v3_grid else LEGACY_QUANTILE_COLS
    inv = survival_curves_to_quantiles_and_mean(
        s_curves=s_curves,
        edges=HAZARD_EDGES,
        taus=taus,
        pre_tg=bundle["pre_tg"],
        gpd_tail_xi=gpd_tail_xi,
    )

    del model, X_tr_s, X_tg_s, y_haz_all, mask_haz_all
    gc.collect()
    print(
        f"[{tag} DONE] {bundle['split_name']} elapsed={time.time()-t0:.1f}s | raw_cross={inv['raw_cross']*100:.2f}%",
        flush=True,
    )
    out: dict[str, Any] = {
        "pred_mean": inv["pred_mean"],
        "raw_cross": inv["raw_cross"],
        "hazard_survival_curves": inv["s_mono"],
        "censoring_summary": censor_summary,
    }
    for j, cname in enumerate(col_names):
        out[cname] = inv["q_mat"][:, j]
    return out
