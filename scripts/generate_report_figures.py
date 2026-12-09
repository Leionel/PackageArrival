"""Generate publication-quality judge-facing figures for the SHEIN F4 report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8

NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#2A9D8F"
AMBER = "#E07A5F"
RED = "#C53030"
SLATE = "#64748B"
LIGHT_GRAY = "#E2E8F0"
GOLD = "#D97706"


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9.5, colors="#334155")


def make_fig1_carrier_tail_and_coldstart() -> None:
    """Fig 1: Carrier tail heterogeneity + test-set promised duration shift on normal vs cold-start routes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.patch.set_facecolor("white")

    carriers = ["LSP_0006", "LSP_0002", "LSP_0007", "LSP_0003", "LSP_0004", "LSP_0001", "LSP_0005", "LSP_0008"]
    test_share = np.array([50.31, 17.65, 17.21, 8.72, 2.71, 2.23, 0.74, 0.43])
    gpd_xi = np.array([0.034, 0.258, 0.264, 0.370, 0.211, 0.114, 0.158, 0.127])
    overdisp = np.array([25.5, 8.2, 15.9, 10.2, 4.9, 4.5, 5.0, 10.0])

    colors = [TEAL, BLUE, RED, BLUE, GOLD, AMBER, SLATE, SLATE]
    sizes = overdisp * 26.0 + 70.0

    ax1.scatter(test_share, gpd_xi, s=sizes, c=colors, alpha=0.72, edgecolors="#1E293B", linewidths=1.0, zorder=4)
    ax1.set_xscale("log")
    ax1.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    ax1.set_xticklabels(["0.5%", "1%", "2%", "5%", "10%", "20%", "50%"])
    ax1.xaxis.set_minor_formatter(plt.NullFormatter())
    ax1.set_xlim(0.28, 90)
    ax1.set_ylim(-0.01, 0.43)
    style_ax(ax1, grid_axis="both")

    ax1.axvspan(0.28, 3.5, color="#FEF2F2", alpha=0.55, zorder=1)
    ax1.text(
        0.32, 0.395, "小体量高罚分杠杆区\n(件量<3%，等权计罚敏感度极高)",
        fontsize=8.3, color="#991B1B", va="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#FECACA", alpha=0.92),
    )

    offsets = {
        "LSP_0006": (-12, 16, "right"),
        "LSP_0002": (10, -14, "left"),
        "LSP_0007": (-10, 16, "right"),
        "LSP_0003": (10, 4, "left"),
        "LSP_0004": (10, 6, "left"),
        "LSP_0001": (10, -16, "left"),
        "LSP_0005": (-8, 12, "right"),
        "LSP_0008": (8, -14, "left"),
    }
    extra_tag = {
        "LSP_0006": " (轻尾大盘 50.3%)",
        "LSP_0007": " (跨周恶化主源)",
        "LSP_0001": " (55.8%新线切换)",
        "LSP_0003": " (ξ=0.370)",
    }
    for name, x, y in zip(carriers, test_share, gpd_xi):
        dx, dy, ha = offsets[name]
        label = f"{name}{extra_tag.get(name, '')}"
        ax1.annotate(
            label,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if name in ("LSP_0006", "LSP_0007", "LSP_0001") else "normal",
            color="#1E293B",
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7) if abs(dx) > 9 or abs(dy) > 13 else None,
        )

    ax1.set_xlabel("测试集件量占比（%，对数刻度）", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_ylabel("超 P90 尾部 GPD 形状参数 ξ（越大越重尾）", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("(a) 8 家服务商尾部形态分化（气泡大小 = 支付日过离散倍数）", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)

    cats = ["全测试集\nALL", "LSP_0006\n(轻尾大盘)", "LSP_0007\n(重尾主力)", "LSP_0001\n新线 chnl=51", "LSP_0001\n未知 chnl=0"]
    m_early = np.array([259.88, 209.03, 288.69, 288.90, 275.69])
    m_prev = np.array([255.13, 202.24, 275.98, 322.22, 305.34])
    m_final = np.array([249.89, 197.06, 263.47, 355.38, 359.57])

    x = np.arange(len(cats))
    w = 0.25
    ax2.bar(x - w, m_early, width=w, color="#CBD5E1", edgecolor="#64748B", linewidth=0.6, label="早期多族校准")
    ax2.bar(x, m_prev, width=w, color=BLUE, alpha=0.82, label="上一版分布校准")
    ax2.bar(x + w, m_final, width=w, color=NAVY, label="最终提交方案")

    deltas = m_final - m_prev
    for i, (yf, d) in enumerate(zip(m_final, deltas)):
        color = TEAL if d < 0 else RED
        sign = "+" if d > 0 else ""
        y_pos = max(yf, m_prev[i]) + 6 if d < 0 else yf + 6
        ax2.text(x[i] + w * 0.95, y_pos, f"{sign}{d:.1f}h", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=color)

    ax2.hlines(324.4, 2.6, 4.45, colors=AMBER, linestyles="--", linewidth=1.2, label="chnl=51 训练集19单事后P97 (324.4h)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylim(0, 415)
    style_ax(ax2, grid_axis="y")
    ax2.set_ylabel("测试集预测承诺均值（小时，非实际送达时长）", fontsize=9.5, fontweight="bold", color=NAVY)
    ax2.set_title("(b) 测试集承诺对比：常规大盘收紧 vs 冷启动新线抬升", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax2.legend(frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=8.0, loc="upper left", ncol=2)

    plt.tight_layout(w_pad=2.2)
    out = FIG_DIR / "fig1_carrier_tail_and_coldstart.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def make_fig2_calibration_and_safety() -> None:
    """Fig 2: Production bucket calibration shifts + in-window calibration safety check."""
    cal = json.loads((ROOT / "calibration_params_prod_applied.json").read_text(encoding="utf-8"))
    diag = cal["v4_2d_carrier_diagnostics"]

    order = ["LSP_0006", "LSP_0002", "LSP_0007", "LSP_0003", "LSP_0004", "LSP_0001", "LSP_0005", "LSP_0008"]
    opt_shifts = np.array([diag[c]["mean_shift_h"] for c in order])
    guard_shifts = np.array([diag[c]["emp_guard_shift_h"] for c in order])
    r_after = np.array([diag[c]["r_emp_after"] * 100.0 for c in order])
    s_before = np.array([diag[c]["s_emp_before"] * 100.0 for c in order])
    s_after = np.array([diag[c]["s_emp_after"] * 100.0 for c in order])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.05, 1.1]})
    fig.patch.set_facecolor("white")

    y = np.arange(len(order))
    h = 0.34
    ax1.barh(y - h / 2, opt_shifts, height=h, color=BLUE, alpha=0.88, label="分桶数值优化均移")
    ax1.barh(y + h / 2, guard_shifts, height=h, color=AMBER, alpha=0.92, label="同窗经验安全线补足")
    ax1.axvline(0, color="#334155", linewidth=0.9)

    for i, (os_, gs_) in enumerate(zip(opt_shifts, guard_shifts)):
        if abs(os_) > 0.05:
            ha = "left" if os_ > 0 else "right"
            pad = 0.6 if os_ > 0 else -0.6
            ax1.text(os_ + pad, y[i] - h / 2, f"{os_:+.1f}h", va="center", ha=ha, fontsize=8.2, color=NAVY)
        if gs_ > 0.05:
            ax1.text(gs_ + 0.6, y[i] + h / 2, f"+{gs_:.2f}h", va="center", ha="left", fontsize=8.2, fontweight="bold", color=RED)

    ax1.set_yticks(y)
    ax1.set_yticklabels(order, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(-22, 31)
    style_ax(ax1, grid_axis="x")
    ax1.set_xlabel("相对经验锚点的校准偏移量（小时）", fontsize=10, fontweight="bold", color=NAVY)
    ax1.set_title("(a) 生产校准偏移拆解：分桶数值优化与安全线补足", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=8.5, loc="lower right")

    x = np.arange(len(order))
    w = 0.35
    ax2.bar(x - w / 2, s_before, width=w, color="#CBD5E1", edgecolor="#64748B", linewidth=0.6, label="安全线前严重超时率 s_g")
    ax2.bar(x + w / 2, s_after, width=w, color=TEAL, alpha=0.9, label="安全线后严重超时率 s_g")

    ax2.axhline(3.0, color=RED, linestyle="--", linewidth=1.2, label="官方 3.0% 计罚红线")
    ax2.axhline(2.7, color=GOLD, linestyle=":", linewidth=1.3, label="生产 2.7% 安全护栏")

    for i, (sb, sa, ra) in enumerate(zip(s_before, s_after, r_after)):
        if abs(sb - sa) > 0.05:
            ax2.text(x[i] - w / 2, sb + 0.08, f"{sb:.2f}%", ha="center", va="bottom", fontsize=7.6, color=RED, fontweight="bold")
        ax2.text(x[i] + w / 2, sa + 0.08, f"{sa:.2f}%", ha="center", va="bottom", fontsize=7.8, color=NAVY, fontweight="bold")
        ax2.text(
            x[i], 0.14, f"r={ra:.1f}%", ha="center", va="bottom", fontsize=7.2, color="white",
            bbox=dict(boxstyle="round,pad=0.18", facecolor=NAVY, alpha=0.78, edgecolor="none"),
        )

    ax2.set_xticks(x)
    ax2.set_xticklabels([c.replace("LSP_", "L") for c in order], fontsize=9)
    ax2.set_ylim(0, 4.15)
    style_ax(ax2, grid_axis="y")
    ax2.set_ylabel("严重超时占比 s_g（%，y - T > 24h）", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("(b) 校准期（val_main 同窗拟合）8 家服务商达标情况", fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax2.legend(frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=8.0, loc="upper right", ncol=2)

    plt.tight_layout(w_pad=2.2)
    out = FIG_DIR / "fig2_v5_calibration_offsets.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


def make_fig3_milestone_waterfall() -> None:
    """Fig 3: Strictly comparable zero-leakage method progression on val_main (904,093 rows)."""
    stages = [
        "历史 P90\n静态基线",
        "单族模型\n+ 零泄漏校准",
        "五族分布\n+ 经验校准",
        "分商融合 +\nGPD分桶校准",
        "子阶段特征 +\n跨期多族最终版",
    ]
    me = np.array([48.8133, 85.3895, 80.9407, 73.6812, 72.3788])
    pen_on = np.array([144.6109, 0.0, 0.0, 0.0, 0.0])
    pen_sev = np.array([185.0550, 12.5124, 9.7430, 10.1295, 8.7538])
    total_a = me + pen_on + pen_sev

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), gridspec_kw={"width_ratios": [1.05, 1.1]})
    fig.patch.set_facecolor("white")

    # Left panel: Full zero-leakage comparison
    x = np.arange(len(stages))
    w = 0.54
    ax1.bar(x, me, width=w, color=NAVY, label="主指标 ME（均值偏差）")
    ax1.bar(x, pen_on, width=w, bottom=me, color=AMBER, label="准时率罚分 Pen_ontime")
    ax1.bar(x, pen_sev, width=w, bottom=me + pen_on, color=RED, alpha=0.88, label="严重超时罚分 Pen_severe")

    for i, tot in enumerate(total_a):
        col = TEAL if i == len(stages) - 1 else "#1E293B"
        ax1.text(x[i], tot + 7, f"{tot:.2f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=8.4)
    ax1.set_ylim(0, 425)
    style_ax(ax1, grid_axis="y")
    ax1.set_ylabel("跨期开发验证严格总分 A（小时，越低越好）", fontsize=9.8, fontweight="bold", color=NAVY)
    ax1.set_title("(a) 跨期开发对照（非严格实时/隐藏测试成绩，val_main 90.4 万真值）", fontsize=9.8, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=8.3, loc="upper right")

    # Right panel: Zoom-in on calibrated methods
    z_idx = [1, 2, 3, 4]
    z_stages = stages[1:]
    z_me = me[z_idx]
    z_sev = pen_sev[z_idx]
    z_tot = total_a[z_idx]
    zx = np.arange(len(z_stages))

    ax2.bar(zx, z_me, width=0.5, color=BLUE, alpha=0.88, label="ME（即标准版 B，pen_on=0）")
    ax2.bar(zx, z_sev, width=0.5, bottom=z_me, color=RED, alpha=0.88, label="Pen_severe（严格版增量）")

    for i in range(len(z_stages)):
        ax2.text(zx[i], z_me[i] / 2, f"ME\n{z_me[i]:.2f}", ha="center", va="center", fontsize=8.2, color="white", fontweight="bold")
        ax2.text(zx[i], z_me[i] + z_sev[i] / 2, f"+{z_sev[i]:.2f}", ha="center", va="center", fontsize=7.8, color="white", fontweight="bold")
        delta_txt = "" if i == 0 else f" ({z_tot[i] - z_tot[i-1]:+.2f})"
        ax2.text(
            zx[i], z_tot[i] + 1.8, f"{z_tot[i]:.2f}{delta_txt}", ha="center", va="bottom",
            fontsize=8.5, fontweight="bold", color=TEAL if i == len(z_stages) - 1 else NAVY,
        )

    ax2.set_xticks(zx)
    ax2.set_xticklabels(z_stages, fontsize=8.5)
    ax2.set_ylim(0, 115)
    style_ax(ax2, grid_axis="y")
    ax2.set_ylabel("严格版总分 A（小时）", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_title("(b) 跨期开发校准阶段放大：97.90 → 81.13（仍有 8.75 严重超时罚分）", fontsize=9.8, fontweight="bold", color=NAVY, pad=10)
    ax2.legend(frameon=True, facecolor="white", edgecolor=LIGHT_GRAY, fontsize=8.2, loc="upper right")

    plt.tight_layout(w_pad=2.2)
    out = FIG_DIR / "fig3_milestone_waterfall.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out)


if __name__ == "__main__":
    make_fig1_carrier_tail_and_coldstart()
    make_fig2_calibration_and_safety()
    make_fig3_milestone_waterfall()
