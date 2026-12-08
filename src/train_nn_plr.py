"""Phase 3 Family 3: PyTorch PLR-ResNet 保序三分位数深度网络（GPU 全显存 / CPU 自适应双模）。

四项核心防崩盘设计：
  1. 训练集独占 [0.1%, 99.9%] 截断 + 标准化 + missing_mask；GPU >=12GB 时全量张量驻留显存 + bfloat16；
     无 GPU 时自动降级多线程 CPU + 零拷贝大 Batch 切片采样；
  2. Category Dropout (p=0.02)：训练时随机将 2% 已知类别置为 0 (<UNK>)，根治测试集未见编码失真；
  3. 周期数值嵌入 (PLR: Periodic Sin/Cos Embeddings) + 3-Block Pre-Norm Tabular ResNet；
  4. Softplus 结构化无交叉三分位数头：数学保证 q97 > q90 > mean > 0（交叉率严格 0.00%），
     以 IPCW 加权的 0.2*Huber + Pinball(0.90) + Pinball(0.97) 端到端联合训练。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.evaluate_detail import evaluate_and_log
from src.sync_checkpoint import load_config, resolve_runtime_paths
from src.train_cat_xgb import _stratified_cap_for_cpu
from src.train_lgb import (
    MATURE_P_OBS_THRESHOLD,
    enforce_monotonicity,
    filter_clean_num_cols,
    filter_high_maturity_pool,
    pinball_loss,
    quantize_hist_features_df,
)

Y_SCALE = 100.0


class PeriodicNumericalEmbedding(nn.Module):
    """可学习周期正余弦数值嵌入（PLR: Gorishniy et al., NeurIPS 2022）。"""

    def __init__(self, n_num: int, n_freq: int = 4, sigma: float = 0.15) -> None:
        super().__init__()
        self.n_num = n_num
        self.n_freq = n_freq
        self.freqs = nn.Parameter(torch.randn(n_num, n_freq) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n_num) -> (B, n_num, n_freq) -> sin/cos concat -> (B, n_num * 2 * n_freq)
        proj = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return emb.reshape(x.shape[0], -1)


class TabularResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + h


class PLRResNetQuantile(nn.Module):
    def __init__(
        self,
        n_num: int,
        n_mask: int,
        cat_cardinalities: list[int],
        hidden_dim: int = 256,
        num_blocks: int = 3,
        cat_dropout: float = 0.02,
        n_freq: int = 4,
    ) -> None:
        super().__init__()
        self.cat_dropout = cat_dropout
        self.plr = PeriodicNumericalEmbedding(n_num=n_num, n_freq=n_freq)

        self.embeddings = nn.ModuleList()
        total_emb_dim = 0
        for card in cat_cardinalities:
            dim = min(24, max(4, int(round(1.6 * (card**0.56)))))
            self.embeddings.append(nn.Embedding(card + 1, dim))
            total_emb_dim += dim

        in_dim = n_num + n_num * 2 * n_freq + n_mask + total_emb_dim
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([TabularResBlock(hidden_dim, dropout=0.1) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 3)

        # 温和初始化输出偏置：初始 mean≈1.5(150h), gap90≈0.8(80h), gap97≈0.6(60h)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([1.2, 0.4, 0.2], dtype=torch.float32))

    def forward(self, x_num: torch.Tensor, x_mask: torch.Tensor, x_cat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.training and self.cat_dropout > 0.0:
            drop_mask = torch.rand_like(x_cat, dtype=torch.float32) < self.cat_dropout
            x_cat = torch.where(drop_mask, torch.zeros_like(x_cat), x_cat)

        plr_feat = self.plr(x_num)
        emb_list = [emb(x_cat[:, i].clamp(0, emb.num_embeddings - 1)) for i, emb in enumerate(self.embeddings)]
        parts = [x_num, plr_feat]
        if x_mask.shape[1] > 0:
            parts.append(x_mask)
        parts.extend(emb_list)
        h = self.in_proj(torch.cat(parts, dim=-1))
        for blk in self.blocks:
            h = blk(h)
        raw = self.head(self.out_norm(h))

        # Softplus 结构化无交叉三分位数头（在缩放空间 Y_SCALE=100 下保持 O(1) 稳定梯度）
        mu = (F.softplus(raw[:, 0]) + 0.01) * Y_SCALE
        q90 = mu + (F.softplus(raw[:, 1]) + 0.005) * Y_SCALE
        q97 = q90 + (F.softplus(raw[:, 2]) + 0.005) * Y_SCALE
        return mu, q90, q97


def _weighted_multihead_loss(
    mu: torch.Tensor,
    q90: torch.Tensor,
    q97: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    # 全部在 Y_SCALE 归一化空间计算，确保梯度平稳
    y_s = y / Y_SCALE
    mu_s, q90_s, q97_s = mu / Y_SCALE, q90 / Y_SCALE, q97 / Y_SCALE

    l_huber = F.huber_loss(mu_s, y_s, reduction="none", delta=0.24)
    d90 = y_s - q90_s
    l_q90 = torch.maximum(0.90 * d90, (0.90 - 1.0) * d90)
    d97 = y_s - q97_s
    l_q97 = torch.maximum(0.97 * d97, (0.97 - 1.0) * d97)

    total = 0.2 * l_huber + l_q90 + l_q97
    return (total * w).sum() / (w.sum() + 1e-8)


def _fit_transform_numeric(
    X_tr_raw: np.ndarray,
    X_val_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """严格仅在训练集拟合 [0.1%, 99.9%] 截断、中位数填补与标准化，同时抽出 missing_mask。"""
    n_cols = X_tr_raw.shape[1]
    tr_nan = np.isnan(X_tr_raw)
    val_nan = np.isnan(X_val_raw)

    # 仅对训练集或验证集存在缺失的列构造 missing_mask
    has_nan_cols = np.where(tr_nan.any(axis=0) | val_nan.any(axis=0))[0]
    tr_mask = tr_nan[:, has_nan_cols].astype(np.float32) if len(has_nan_cols) > 0 else np.zeros((len(X_tr_raw), 0), dtype=np.float32)
    val_mask = val_nan[:, has_nan_cols].astype(np.float32) if len(has_nan_cols) > 0 else np.zeros((len(X_val_raw), 0), dtype=np.float32)

    lo = np.zeros(n_cols, dtype=np.float32)
    hi = np.ones(n_cols, dtype=np.float32)
    med = np.zeros(n_cols, dtype=np.float32)
    mean = np.zeros(n_cols, dtype=np.float32)
    std = np.ones(n_cols, dtype=np.float32)

    X_tr_out = np.empty_like(X_tr_raw, dtype=np.float32)
    X_val_out = np.empty_like(X_val_raw, dtype=np.float32)

    for j in range(n_cols):
        col = X_tr_raw[:, j]
        valid = col[~tr_nan[:, j]]
        if len(valid) == 0:
            X_tr_out[:, j] = 0.0
            X_val_out[:, j] = 0.0
            continue
        q_lo, q_med, q_hi = np.quantile(valid, [0.001, 0.5, 0.999])
        lo[j], med[j], hi[j] = float(q_lo), float(q_med), float(q_hi)

        tr_c = np.where(tr_nan[:, j], q_med, col)
        tr_c = np.clip(tr_c, q_lo, q_hi)
        m_j = float(tr_c.mean())
        s_j = float(tr_c.std())
        if s_j < 1e-4:
            s_j = 1.0
        mean[j], std[j] = m_j, s_j
        X_tr_out[:, j] = ((tr_c - m_j) / s_j).astype(np.float32)

        val_c = np.where(val_nan[:, j], q_med, X_val_raw[:, j])
        val_c = np.clip(val_c, q_lo, q_hi)
        X_val_out[:, j] = ((val_c - m_j) / s_j).astype(np.float32)

    scaler_state = {
        "has_nan_cols": has_nan_cols.tolist(),
        "lo": lo.tolist(),
        "hi": hi.tolist(),
        "med": med.tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
    }
    return X_tr_out, tr_mask, X_val_out, val_mask, scaler_state


def run_train_nn_plr(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = resolve_runtime_paths(cfg)
    artifacts_dir = paths["artifacts_dir"]
    models_dir = paths["models_dir"]
    models_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg["project"]["seed"])
    nn_cfg = cfg["models"]["nn_plr"]

    torch.manual_seed(seed)
    np.random.seed(seed)

    device_cfg = str(cfg["project"].get("device", "auto")).lower()
    use_cuda = (device_cfg == "cuda") or (device_cfg == "auto" and torch.cuda.is_available())
    device = torch.device("cuda" if use_cuda else "cpu")
    full_vram_resident = False
    if use_cuda:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        full_vram_resident = vram_gb >= 12.0
    else:
        torch.set_num_threads(os.cpu_count() or 8)

    feat_man = json.loads((artifacts_dir / "feature_manifest.json").read_text(encoding="utf-8"))
    fg = feat_man["feature_groups"]
    use_stage4 = True
    lgb_sum_path = artifacts_dir / "lgb_ablation_summary.json"
    if lgb_sum_path.is_file():
        lgb_sum = json.loads(lgb_sum_path.read_text(encoding="utf-8"))
        use_stage4 = bool(lgb_sum.get("use_stage4_features", True))

    num_cols = filter_clean_num_cols(feat_man["num_cols"] if use_stage4 else fg["base_num"])
    cat_cols = feat_man["cat_cols"]
    card_dict = feat_man["cardinality"]
    cat_cards = [int(card_dict[c]) for c in cat_cols]

    batch_size = int(nn_cfg["batch_size"])
    epochs = int(nn_cfg["epochs"]) if use_cuda else 12
    lr = float(nn_cfg["lr"])
    hidden_dim = int(nn_cfg["hidden_dim"]) if use_cuda else 192
    num_blocks = int(nn_cfg["num_blocks"])
    cat_dropout = float(nn_cfg["cat_dropout"])
    cpu_max_rows = 1_000_000

    print(
        f"[NN-PLR] device={device} | full_vram={full_vram_resident} | epochs={epochs} | "
        f"batch={batch_size} | hidden={hidden_dim} | blocks={num_blocks} | cat_drop={cat_dropout} | "
        f"p_obs>={MATURE_P_OBS_THRESHOLD} | use_stage4={use_stage4} | num={len(num_cols)}, cat={len(cat_cols)}",
        flush=True,
    )

    summary: dict[str, Any] = {
        "device": str(device),
        "full_vram_resident": full_vram_resident,
        "mature_p_obs_threshold": MATURE_P_OBS_THRESHOLD,
        "use_stage4": use_stage4,
        "splits": {},
    }

    for split_name in ["val_clean", "val_main"]:
        t0 = time.time()
        print(f"\n{'=' * 76}\n[NN-PLR] 开始训练 {split_name} ({device})\n{'=' * 76}", flush=True)
        tr_pq = Path(feat_man["splits"][split_name]["train_parquet"])
        val_pq = Path(feat_man["splits"][split_name]["target_parquet"])
        truth_csv = artifacts_dir / f"{split_name}_truth.csv"

        df_tr = pl.read_parquet(tr_pq)
        df_val = pl.read_parquet(val_pq)

        df_tr, base_w = filter_high_maturity_pool(df_tr, MATURE_P_OBS_THRESHOLD)
        df_tr = quantize_hist_features_df(df_tr, num_cols)
        df_val = quantize_hist_features_df(df_val, num_cols)

        if not use_cuda:
            df_tr = df_tr.with_columns(pl.Series("_base_w", base_w))
            df_tr, sample_w = _stratified_cap_for_cpu(df_tr, max_rows=cpu_max_rows, seed=seed)
            w_all = (df_tr["_base_w"].to_numpy().astype(np.float32) * sample_w).astype(np.float32)
            w_all = w_all / float(np.mean(w_all))
            df_tr = df_tr.drop("_base_w")
            print(f"  [NN-CPU] 分层无偏抽样完成: {df_tr.height:,} 行 (小服务商 100% 保留)", flush=True)
        else:
            w_all = base_w

        X_tr_num_raw = df_tr.select(num_cols).to_numpy().astype(np.float32)
        X_val_num_raw = df_val.select(num_cols).to_numpy().astype(np.float32)
        X_tr_num, X_tr_mask, X_val_num, X_val_mask, scaler_state = _fit_transform_numeric(X_tr_num_raw, X_val_num_raw)

        X_tr_cat = df_tr.select(cat_cols).to_numpy().astype(np.int64)
        X_val_cat = df_val.select(cat_cols).to_numpy().astype(np.int64)
        y_tr_all = df_tr["y_rem_hours"].to_numpy().astype(np.float32)

        val_pkg = df_val["pkg_no"].to_numpy()
        val_lgs = df_val["lgs_company_nm_str"].to_numpy()
        val_pre = df_val["pre_issue_hours"].to_numpy().astype(np.float64)
        val_y_tot = df_val["y_total_hours"].to_numpy().astype(np.float64)

        del X_tr_num_raw, X_val_num_raw, df_tr, df_val
        gc.collect()

        # 内部 90/10 划分早停监控集（严格零泄漏，绝不碰外部 val_clean/val_main）
        n_total = len(y_tr_all)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_total)
        es_n = max(10_000, int(n_total * 0.10))
        es_idx, fit_idx = perm[:es_n], perm[es_n:]

        t_fit_num = torch.from_numpy(X_tr_num[fit_idx])
        t_fit_mask = torch.from_numpy(X_tr_mask[fit_idx])
        t_fit_cat = torch.from_numpy(X_tr_cat[fit_idx])
        t_fit_y = torch.from_numpy(y_tr_all[fit_idx])
        t_fit_w = torch.from_numpy(w_all[fit_idx])

        t_es_num = torch.from_numpy(X_tr_num[es_idx])
        t_es_mask = torch.from_numpy(X_tr_mask[es_idx])
        t_es_cat = torch.from_numpy(X_tr_cat[es_idx])
        t_es_y = torch.from_numpy(y_tr_all[es_idx])
        t_es_w = torch.from_numpy(w_all[es_idx])

        if full_vram_resident:
            t_fit_num = t_fit_num.to(device)
            t_fit_mask = t_fit_mask.to(device)
            t_fit_cat = t_fit_cat.to(device)
            t_fit_y = t_fit_y.to(device)
            t_fit_w = t_fit_w.to(device)

            t_es_num = t_es_num.to(device)
            t_es_mask = t_es_mask.to(device)
            t_es_cat = t_es_cat.to(device)
            t_es_y = t_es_y.to(device)
            t_es_w = t_es_w.to(device)

        model = PLRResNetQuantile(
            n_num=len(num_cols),
            n_mask=X_tr_mask.shape[1],
            cat_cardinalities=cat_cards,
            hidden_dim=hidden_dim,
            num_blocks=num_blocks,
            cat_dropout=cat_dropout,
            n_freq=4,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

        best_es_loss = float("inf")
        best_state = None
        patience = 4
        no_improve = 0
        n_fit = len(fit_idx)

        for ep in range(1, epochs + 1):
            t_ep = time.time()
            model.train()
            idx_order = torch.randperm(n_fit, device=device if full_vram_resident else None)
            tr_loss_sum = 0.0
            n_batches = 0

            for start in range(0, n_fit, batch_size):
                b_idx = idx_order[start : start + batch_size]
                bx_num = t_fit_num[b_idx]
                bx_mask = t_fit_mask[b_idx]
                bx_cat = t_fit_cat[b_idx]
                by = t_fit_y[b_idx]
                bw = t_fit_w[b_idx]
                if not full_vram_resident and use_cuda:
                    bx_num = bx_num.to(device, non_blocking=True)
                    bx_mask = bx_mask.to(device, non_blocking=True)
                    bx_cat = bx_cat.to(device, non_blocking=True)
                    by = by.to(device, non_blocking=True)
                    bw = bw.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                if use_cuda:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        mu, q90, q97 = model(bx_num, bx_mask, bx_cat)
                        loss = _weighted_multihead_loss(mu.float(), q90.float(), q97.float(), by, bw)
                else:
                    mu, q90, q97 = model(bx_num, bx_mask, bx_cat)
                    loss = _weighted_multihead_loss(mu, q90, q97, by, bw)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                tr_loss_sum += float(loss.item())
                n_batches += 1

            scheduler.step()

            # 内部 ES 验证
            model.eval()
            es_loss_num = 0.0
            es_w_sum = 0.0
            with torch.no_grad():
                for start in range(0, len(es_idx), batch_size * 2):
                    end = min(start + batch_size * 2, len(es_idx))
                    bx_num = t_es_num[start:end].to(device) if not full_vram_resident and use_cuda else t_es_num[start:end]
                    bx_mask = t_es_mask[start:end].to(device) if not full_vram_resident and use_cuda else t_es_mask[start:end]
                    bx_cat = t_es_cat[start:end].to(device) if not full_vram_resident and use_cuda else t_es_cat[start:end]
                    by = t_es_y[start:end].to(device) if not full_vram_resident and use_cuda else t_es_y[start:end]
                    bw = t_es_w[start:end].to(device) if not full_vram_resident and use_cuda else t_es_w[start:end]
                    mu, q90, q97 = model(bx_num, bx_mask, bx_cat)
                    bl = _weighted_multihead_loss(mu, q90, q97, by, bw)
                    w_b = float(bw.sum().item())
                    es_loss_num += float(bl.item()) * w_b
                    es_w_sum += w_b
            es_loss = es_loss_num / max(es_w_sum, 1e-8)

            if es_loss < best_es_loss - 1e-5:
                best_es_loss = es_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
                mark = "*"
            else:
                no_improve += 1
                mark = ""

            print(
                f"  [NN Ep {ep:02d}/{epochs}] tr_loss={tr_loss_sum/max(n_batches,1):.5f} | "
                f"es_loss={es_loss:.5f} {mark} | {time.time() - t_ep:.1f}s",
                flush=True,
            )
            if no_improve >= patience:
                print(f"  [NN EarlyStop] 连续 {patience} 轮无提升，于 Epoch {ep} 早停", flush=True)
                break

        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()

        # 保存权重与预处理参数
        ckpt_path = models_dir / f"nn_plr_{split_name}.pt"
        torch.save(
            {
                "state_dict": best_state,
                "scaler_state": scaler_state,
                "num_cols": num_cols,
                "cat_cols": cat_cols,
                "cat_cards": cat_cards,
                "hidden_dim": hidden_dim,
                "num_blocks": num_blocks,
            },
            ckpt_path,
        )

        # 外部验证集批量推理
        n_val = len(val_pkg)
        p_mu_rem = np.empty(n_val, dtype=np.float64)
        p_q90_rem = np.empty(n_val, dtype=np.float64)
        p_q97_rem = np.empty(n_val, dtype=np.float64)
        with torch.no_grad():
            for start in range(0, n_val, batch_size * 2):
                end = min(start + batch_size * 2, n_val)
                bx_num = torch.from_numpy(X_val_num[start:end]).to(device)
                bx_mask = torch.from_numpy(X_val_mask[start:end]).to(device)
                bx_cat = torch.from_numpy(X_val_cat[start:end]).to(device)
                mu, q90, q97 = model(bx_num, bx_mask, bx_cat)
                p_mu_rem[start:end] = mu.cpu().numpy()
                p_q90_rem[start:end] = q90.cpu().numpy()
                p_q97_rem[start:end] = q97.cpu().numpy()

        # 验证 Softplus 结构化输出原始交叉率必须严格为 0.0%
        raw_cross = float(np.mean(p_q97_rem < p_q90_rem))
        assert raw_cross == 0.0, f"Softplus 保序头出现交叉: {raw_cross}"

        min_floor = np.maximum(val_pre + 0.1, 0.5)
        p_mean, p_q90, p_q97, _ = enforce_monotonicity(
            val_pre + p_mu_rem, val_pre + p_q90_rem, val_pre + p_q97_rem, min_floor
        )
        pb90 = pinball_loss(val_y_tot, p_q90, 0.90)
        pb97 = pinball_loss(val_y_tot, p_q97, 0.97)
        mae_m = float(np.mean(np.abs(val_y_tot - p_mean)))

        oof_df = pl.DataFrame(
            {
                "pkg_no": val_pkg,
                "lgs_company_nm": val_lgs,
                "pre_issue_hours": val_pre.astype(np.float32),
                "y_total_hours": val_y_tot.astype(np.float32),
                "pred_mean": p_mean.astype(np.float32),
                "pred_q90": p_q90.astype(np.float32),
                "pred_q97": p_q97.astype(np.float32),
            }
        )
        oof_df.write_parquet(artifacts_dir / f"nn_oof_{split_name}.parquet", compression="zstd", compression_level=3)

        pred_csv = artifacts_dir / f"pred_V4c_nn_plr_{split_name}.csv"
        pd.DataFrame({"pkg_no": val_pkg, "pred_hours": p_q90}).to_csv(pred_csv, index=False)

        elapsed = time.time() - t0
        eval_out = evaluate_and_log(
            cfg=cfg,
            version="V4c_nn_plr_resnet",
            split_name=split_name,
            truth_csv=truth_csv,
            pred_csv=pred_csv,
            feature_set="full_feat+plr_resnet_softplus",
            elapsed_sec=elapsed,
            decision="family3_model",
            notes=f"dev={device}; pb90={pb90:.4f}; pb97={pb97:.4f}; mae_mean={mae_m:.4f}; raw_cross=0.00%",
        )
        summary["splits"][split_name] = {
            "metrics": eval_out["metrics"],
            "pinball90": round(pb90, 5),
            "pinball97": round(pb97, 5),
            "mae_mean": round(mae_m, 5),
            "raw_cross_rate": 0.0,
            "best_es_loss": round(best_es_loss, 6),
            "elapsed_sec": round(elapsed, 2),
        }

        del X_tr_num, X_tr_mask, X_tr_cat, X_val_num, X_val_mask, X_val_cat
        del t_fit_num, t_fit_mask, t_fit_cat, t_fit_y, t_fit_w
        del t_es_num, t_es_mask, t_es_cat, t_es_y, t_es_w, model
        if use_cuda:
            torch.cuda.empty_cache()
        gc.collect()

    (artifacts_dir / "nn_plr_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[NN-PLR ALL OK] Family 3 训练与双验证评估完成！", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 Family 3: PyTorch PLR-ResNet 保序三分位数网络")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_train_nn_plr(cfg)


if __name__ == "__main__":
    main()
