"""Script phân tích đối chứng Ablation Study PPO (γ = 0.9 vs γ = 0.99) — Người 2 (Ngày 11–12).

Chức năng chính:
  1. Đọc `progress.csv` (và tùy chọn `evals.csv`) từ hai lần chạy Baseline và Ablation,
     cắt đồng bộ theo ngân sách bước tối đa `--max-steps` (mặc định: 2,000,000 bước).
  2. Tính toán bảng thống kê định lượng toàn đoạn và theo 3 chặng (`0–0.5M`, `0.5M–1.0M`, `1.0M–2.0M`):
     - Tốc độ hội tụ (`ep_return`, `x_pos`, `flag_rate`, bước đầu đạt `flag_rate >= 0.8`).
     - Phương sai và độ ổn định của Critic (`value_loss` TB, cực đại, std, var, tỷ số Mean L_vf)
       và Actor (`policy_loss` std, `approx_kl`, `clipfrac`, `entropy`).
  3. Xuất trọn bộ 4 hình chuẩn in A4 học thuật ở độ phân giải `300 DPI` dùng bảng màu Okabe–Ito
     phân biệt mù màu:
     - `ablation_convergence_3panel.png`       (1x3: ep_return, x_pos, flag_rate)
     - `ablation_actor_critic_loss_3panel.png` (1x3: Critic value_loss, Actor policy_loss ± 1σ, entropy)
     - `ablation_critic_variance_2panel.png`   (1x2: value_loss & rolling std σ(value_loss) + approx_kl)
     - `ablation_full_6panel.png`              (2x3: tổng hợp 6 biểu đồ cho Mục 4 Báo cáo 8 trang)

Ví dụ chạy:
  python scripts/plot_nguoi2_ablation.py ^
      --baseline-csv runs/1-1/run1/progress.csv ^
      --ablation-csv runs/ablation_gamma_099/progress.csv ^
      --out-dir results/ablation_gamma --max-steps 2000000
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REQUIRED_PROGRESS_COLUMNS = (
    "global_step",
    "policy_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "clipfrac",
    "ep_return",
    "x_pos",
    "flag_rate",
)

BASELINE_COLOR = "#0072B2"  # Okabe-Ito Blue
ABLATION_COLOR = "#D55E00"  # Okabe-Ito Vermilion
REF_GREEN = "#009E73"       # Okabe-Ito Bluish Green
REF_RED = "#B22222"


def _to_float(raw: str | None) -> float:
    if raw is None:
        return math.nan
    s = raw.strip()
    if not s or s.lower() == "nan":
        return math.nan
    return float(s)


def _resolve_run_paths(path_arg: Path) -> tuple[Path, Path | None]:
    """Chấp nhận đường dẫn tới `progress.csv` hoặc thư mục run chứa `progress.csv`."""
    if path_arg.is_dir():
        prog_path = path_arg / "progress.csv"
        eval_path = path_arg / "evals.csv"
    else:
        prog_path = path_arg
        eval_path = path_arg.parent / "evals.csv"
    return prog_path, (eval_path if eval_path.is_file() else None)


def load_progress_csv(csv_path: Path, max_steps: int | None = None) -> dict[str, np.ndarray]:
    """Đọc `progress.csv` bằng `csv` + `numpy` và cắt theo `global_step <= max_steps`."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp progress.csv: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"Tệp {csv_path} rỗng hoặc thiếu tiêu đề cột.")

        missing = [c for c in REQUIRED_PROGRESS_COLUMNS if c not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"Tệp {csv_path} thiếu các cột bắt buộc theo `mario_ppo/train.py`: {missing}. "
                f"Hiện có: {reader.fieldnames}"
            )

        columns: dict[str, list[float]] = {name: [] for name in reader.fieldnames}
        for row in reader:
            step = _to_float(row.get("global_step"))
            if math.isnan(step):
                continue
            if max_steps is not None and step > max_steps:
                continue
            for name in reader.fieldnames:
                columns[name].append(_to_float(row.get(name)))

    if not columns["global_step"]:
        raise ValueError(
            f"Tệp {csv_path} không có dòng dữ liệu nào trong khoảng [0, {max_steps}]."
        )

    return {k: np.asarray(v, dtype=np.float64) for k, v in columns.items()}


def load_evals_csv(csv_path: Path | None, max_steps: int | None = None) -> dict[str, np.ndarray] | None:
    """Đọc `evals.csv` (nếu có) và lọc trong khoảng `[0, max_steps]`."""
    if csv_path is None or not csv_path.is_file():
        return None

    steps: list[float] = []
    flag_rates: list[float] = []
    mean_xpos: list[float] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return None
        for row in reader:
            step = _to_float(row.get("global_step"))
            if math.isnan(step):
                continue
            if max_steps is not None and step > max_steps:
                continue
            fr = _to_float(row.get("flag_rate"))
            raw_x = (row.get("x_pos") or "").strip()
            xs = [float(tok) for tok in raw_x.split()] if raw_x else []
            steps.append(step)
            flag_rates.append(fr)
            mean_xpos.append(float(np.mean(xs)) if xs else math.nan)

    if not steps:
        return None

    return {
        "global_step": np.asarray(steps, dtype=np.float64),
        "flag_rate": np.asarray(flag_rates, dtype=np.float64),
        "mean_x_pos": np.asarray(mean_xpos, dtype=np.float64),
    }


def smooth_series(values: np.ndarray, window: int = 15, ema_alpha: float | None = None) -> np.ndarray:
    """Làm mượt chuỗi có hỗ trợ `NaN` bằng trung bình trượt hoặc EMA."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    if ema_alpha is not None:
        alpha = float(np.clip(ema_alpha, 1e-4, 1.0))
        prev = math.nan
        for i, v in enumerate(arr):
            if math.isnan(v):
                out[i] = prev
            elif math.isnan(prev):
                prev = v
                out[i] = v
            else:
                prev = alpha * v + (1.0 - alpha) * prev
                out[i] = prev
        return out

    w = max(1, min(int(window), n))
    for i in range(n):
        seg = arr[max(0, i - w + 1) : i + 1]
        valid = seg[~np.isnan(seg)]
        if len(valid) > 0:
            out[i] = float(np.mean(valid))
    return out


def rolling_std(values: np.ndarray, window: int = 15) -> np.ndarray:
    """Tính độ lệch chuẩn trượt (bỏ qua `NaN`) để lượng hóa độ dao động Critic/Actor loss."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    w = max(2, min(int(window), n))
    for i in range(n):
        seg = arr[max(0, i - w + 1) : i + 1]
        valid = seg[~np.isnan(seg)]
        if len(valid) >= 2:
            out[i] = float(np.std(valid, ddof=0))
        elif len(valid) == 1:
            out[i] = 0.0
    return out


def _safe_mean(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.mean(valid)) if len(valid) else math.nan


def _safe_std(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.std(valid, ddof=0)) if len(valid) else math.nan


def _safe_var(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.var(valid, ddof=0)) if len(valid) else math.nan


def _safe_max(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(np.max(valid)) if len(valid) else math.nan


def _safe_last(arr: np.ndarray) -> float:
    valid = arr[~np.isnan(arr)]
    return float(valid[-1]) if len(valid) else math.nan


def _first_step_reaching(steps: np.ndarray, values: np.ndarray, threshold: float) -> int | None:
    mask = (~np.isnan(values)) & (values >= threshold)
    idx = np.flatnonzero(mask)
    return int(steps[idx[0]]) if len(idx) else None


def compute_run_stats(prog: dict[str, np.ndarray]) -> dict[str, Any]:
    steps = prog["global_step"]
    last_step = float(steps[-1])
    tail_cutoff = max(float(steps[0]), 0.75 * last_step)
    tail_mask = steps >= tail_cutoff

    has_sps = "sps" in prog
    return {
        "rows": int(len(steps)),
        "first_step": int(steps[0]),
        "last_step": int(last_step),
        "first_flag_08": _first_step_reaching(steps, prog["flag_rate"], 0.8),
        "ep_return_last": _safe_last(prog["ep_return"]),
        "ep_return_max": _safe_max(prog["ep_return"]),
        "ep_return_tail_mean": _safe_mean(prog["ep_return"][tail_mask]),
        "x_pos_mean": _safe_mean(prog["x_pos"]),
        "x_pos_max": _safe_max(prog["x_pos"]),
        "x_pos_tail_mean": _safe_mean(prog["x_pos"][tail_mask]),
        "flag_rate_tail_mean": _safe_mean(prog["flag_rate"][tail_mask]),
        "flag_rate_max": _safe_max(prog["flag_rate"]),
        "value_loss_mean": _safe_mean(prog["value_loss"]),
        "value_loss_max": _safe_max(prog["value_loss"]),
        "value_loss_std": _safe_std(prog["value_loss"]),
        "value_loss_var": _safe_var(prog["value_loss"]),
        "policy_loss_mean": _safe_mean(prog["policy_loss"]),
        "policy_loss_std": _safe_std(prog["policy_loss"]),
        "entropy_init": float(prog["entropy"][0]) if not math.isnan(prog["entropy"][0]) else math.nan,
        "entropy_last": _safe_last(prog["entropy"]),
        "approx_kl_mean": _safe_mean(prog["approx_kl"]),
        "approx_kl_max": _safe_max(prog["approx_kl"]),
        "clipfrac_mean": _safe_mean(prog["clipfrac"]),
        "sps_mean": _safe_mean(prog["sps"]) if has_sps else math.nan,
    }


def _phase_ranges(max_step_val: float) -> list[tuple[float, float, str]]:
    if max_step_val >= 1_800_000:
        return [
            (0.0, 500_000.0, "0.0M–0.5M"),
            (500_000.0, 1_000_000.0, "0.5M–1.0M"),
            (1_000_000.0, max_step_val + 1.0, f"1.0M–{max_step_val / 1e6:.1f}M"),
        ]
    c1 = max_step_val / 3.0
    c2 = 2.0 * max_step_val / 3.0
    return [
        (0.0, c1, "Chặng 1 (1/3 đầu)"),
        (c1, c2, "Chặng 2 (1/3 giữa)"),
        (c2, max_step_val + 1.0, "Chặng 3 (1/3 cuối)"),
    ]


def build_ablation_summary(
    base_prog: dict[str, np.ndarray],
    abl_prog: dict[str, np.ndarray],
    base_label: str,
    abl_label: str,
    base_src: Path,
    abl_src: Path,
    max_steps: int,
) -> tuple[str, dict[str, Any]]:
    sb = compute_run_stats(base_prog)
    sa = compute_run_stats(abl_prog)

    vloss_ratio = (
        sa["value_loss_mean"] / sb["value_loss_mean"]
        if (math.isfinite(sb["value_loss_mean"]) and sb["value_loss_mean"] > 0)
        else math.nan
    )
    vstd_ratio = (
        sa["value_loss_std"] / sb["value_loss_std"]
        if (math.isfinite(sb["value_loss_std"]) and sb["value_loss_std"] > 0)
        else math.nan
    )
    pstd_ratio = (
        sa["policy_loss_std"] / sb["policy_loss_std"]
        if (math.isfinite(sb["policy_loss_std"]) and sb["policy_loss_std"] > 0)
        else math.nan
    )

    def _fmt_step(v: int | None) -> str:
        return f"{v:,}" if v is not None else "Chưa đạt"

    lines = [
        "=" * 84,
        f"BÁO CÁO ĐỐI CHỨNG ABLATION STUDY — {base_label} vs {abl_label}",
        f"- Nguồn Baseline: {base_src}",
        f"- Nguồn Ablation: {abl_src}",
        f"- Cửa sổ đồng bộ: 0 -> {max_steps:,} bước",
        "=" * 84,
        f"{'Chỉ số định lượng':<38} | {base_label:>19} | {abl_label:>19}",
        "-" * 84,
        f"{'Số cập nhật / Bước cuối':<38} | {sb['rows']:>5} / {sb['last_step']:>11,} | {sa['rows']:>5} / {sa['last_step']:>11,}",
        f"{'Bước đầu đạt flag_rate >= 0.8':<38} | {_fmt_step(sb['first_flag_08']):>19} | {_fmt_step(sa['first_flag_08']):>19}",
        f"{'ep_return (25% cuối / Cực đại)':<38} | {sb['ep_return_tail_mean']:>8.2f} / {sb['ep_return_max']:>8.2f} | {sa['ep_return_tail_mean']:>8.2f} / {sa['ep_return_max']:>8.2f}",
        f"{'x_pos (25% cuối / Cực đại)':<38} | {sb['x_pos_tail_mean']:>8.1f} / {sb['x_pos_max']:>8.1f} | {sa['x_pos_tail_mean']:>8.1f} / {sa['x_pos_max']:>8.1f}",
        f"{'flag_rate (25% cuối / Cực đại)':<38} | {sb['flag_rate_tail_mean']:>8.3f} / {sb['flag_rate_max']:>8.3f} | {sa['flag_rate_tail_mean']:>8.3f} / {sa['flag_rate_max']:>8.3f}",
        "-" * 84,
        f"{'Critic value_loss (TB / Cực đại)':<38} | {sb['value_loss_mean']:>8.4f} / {sb['value_loss_max']:>8.4f} | {sa['value_loss_mean']:>8.4f} / {sa['value_loss_max']:>8.4f}",
        f"{'Critic value_loss (Std / Var)':<38} | {sb['value_loss_std']:>8.4f} / {sb['value_loss_var']:>8.4f} | {sa['value_loss_std']:>8.4f} / {sa['value_loss_var']:>8.4f}",
        f"{'Actor policy_loss (TB / Std)':<38} | {sb['policy_loss_mean']:>8.5f} / {sb['policy_loss_std']:>7.5f} | {sa['policy_loss_mean']:>8.5f} / {sa['policy_loss_std']:>7.5f}",
        f"{'Policy Entropy (Đầu -> Cuối)':<38} | {sb['entropy_init']:>7.3f} -> {sb['entropy_last']:>8.3f} | {sa['entropy_init']:>7.3f} -> {sa['entropy_last']:>8.3f}",
        f"{'approx_kl (TB / Cực đại)':<38} | {sb['approx_kl_mean']:>8.4f} / {sb['approx_kl_max']:>8.4f} | {sa['approx_kl_mean']:>8.4f} / {sa['approx_kl_max']:>8.4f}",
        f"{'clipfrac TB / SPS TB':<38} | {sb['clipfrac_mean']:>8.4f} / {sb['sps_mean']:>8.1f} | {sa['clipfrac_mean']:>8.4f} / {sa['sps_mean']:>8.1f}",
        "-" * 84,
        f"TỶ SỐ PHƯƠNG SAI & LOSS (Ablation / Baseline):",
        f"  - Tỷ số Mean(value_loss) : {vloss_ratio:.2f}x",
        f"  - Tỷ số Std(value_loss)  : {vstd_ratio:.2f}x",
        f"  - Tỷ số Std(policy_loss) : {pstd_ratio:.2f}x",
        "-" * 84,
        "SO SÁNH THEO 3 CHẶNG TIẾN ĐỘ:",
    ]

    max_common = min(float(base_prog["global_step"][-1]), float(abl_prog["global_step"][-1]))
    for a, b, pname in _phase_ranges(max_common):
        mb = (base_prog["global_step"] > a) & (base_prog["global_step"] <= b)
        ma = (abl_prog["global_step"] > a) & (abl_prog["global_step"] <= b)
        lines.append(
            f"  {pname:<18}: "
            f"{base_label} [ret={_safe_mean(base_prog['ep_return'][mb]):5.1f}, "
            f"x={_safe_mean(base_prog['x_pos'][mb]):6.1f}, "
            f"fr={_safe_mean(base_prog['flag_rate'][mb]):.3f}, "
            f"L_vf={_safe_mean(base_prog['value_loss'][mb]):.4f}]  ||  "
            f"{abl_label} [ret={_safe_mean(abl_prog['ep_return'][ma]):5.1f}, "
            f"x={_safe_mean(abl_prog['x_pos'][ma]):6.1f}, "
            f"fr={_safe_mean(abl_prog['flag_rate'][ma]):.3f}, "
            f"L_vf={_safe_mean(abl_prog['value_loss'][ma]):.4f}]"
        )
    lines.append("=" * 84)

    metrics = {
        "baseline": sb,
        "ablation": sa,
        "vloss_mean_ratio": vloss_ratio,
        "vloss_std_ratio": vstd_ratio,
        "ploss_std_ratio": pstd_ratio,
    }
    return "\n".join(lines), metrics


def _step_formatter_and_label(max_step: float) -> tuple[float, str]:
    if max_step >= 1_000_000:
        return 1e6, "Bước tác tử (triệu bước)"
    if max_step >= 10_000:
        return 1e3, "Bước tác tử (nghìn bước)"
    return 1.0, "Bước tác tử"


def plot_ablation_figures(
    base_prog: dict[str, np.ndarray],
    abl_prog: dict[str, np.ndarray],
    base_evals: dict[str, np.ndarray] | None,
    abl_evals: dict[str, np.ndarray] | None,
    metrics: dict[str, Any],
    out_dir: Path,
    base_label: str,
    abl_label: str,
    smooth_window: int = 15,
    ema_alpha: float | None = None,
    dpi: int = 300,
    n_actions: int = 7,
) -> list[Path]:
    """Xuất 4 bộ biểu đồ đối chứng chuẩn in A4 ở độ phân giải 300 DPI."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Thiếu thư viện `matplotlib`. Cài bằng `pip install matplotlib` trước khi xuất PNG."
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    max_step_val = float(max(np.nanmax(base_prog["global_step"]), np.nanmax(abl_prog["global_step"])))
    scale, x_label = _step_formatter_and_label(max_step_val)
    xb = base_prog["global_step"] / scale
    xa = abl_prog["global_step"] / scale
    max_ent = math.log(n_actions)

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def _plot_pair(
        ax: Any,
        key: str,
        title: str,
        ylabel: str,
        refs: list[tuple[float, str, str, str]] | None = None,
        ylim: tuple[float | None, float | None] | None = None,
        eval_key: str | None = None,
        show_band: bool = False,
        annotate_ratio: str | None = None,
    ) -> None:
        yb_raw = base_prog[key]
        ya_raw = abl_prog[key]
        yb_sm = smooth_series(yb_raw, window=smooth_window, ema_alpha=ema_alpha)
        ya_sm = smooth_series(ya_raw, window=smooth_window, ema_alpha=ema_alpha)

        mb_raw, ma_raw = ~np.isnan(yb_raw), ~np.isnan(ya_raw)
        mb_sm, ma_sm = ~np.isnan(yb_sm), ~np.isnan(ya_sm)

        if np.any(mb_raw):
            ax.plot(xb[mb_raw], yb_raw[mb_raw], color=BASELINE_COLOR, alpha=0.16, linewidth=0.8)
        if np.any(ma_raw):
            ax.plot(xa[ma_raw], ya_raw[ma_raw], color=ABLATION_COLOR, alpha=0.16, linewidth=0.8)

        if show_band:
            sb_std = rolling_std(yb_raw, window=smooth_window)
            sa_std = rolling_std(ya_raw, window=smooth_window)
            mb_b = mb_sm & (~np.isnan(sb_std))
            ma_b = ma_sm & (~np.isnan(sa_std))
            if np.any(mb_b):
                ax.fill_between(
                    xb[mb_b], yb_sm[mb_b] - sb_std[mb_b], yb_sm[mb_b] + sb_std[mb_b],
                    color=BASELINE_COLOR, alpha=0.16, label=f"{base_label} (±1σ)",
                )
            if np.any(ma_b):
                ax.fill_between(
                    xa[ma_b], ya_sm[ma_b] - sa_std[ma_b], ya_sm[ma_b] + sa_std[ma_b],
                    color=ABLATION_COLOR, alpha=0.16, label=f"{abl_label} (±1σ)",
                )

        if np.any(mb_sm):
            ax.plot(xb[mb_sm], yb_sm[mb_sm], color=BASELINE_COLOR, linestyle="-", linewidth=2.0, label=base_label)
        if np.any(ma_sm):
            ax.plot(xa[ma_sm], ya_sm[ma_sm], color=ABLATION_COLOR, linestyle="--", linewidth=2.0, label=abl_label)

        if eval_key is not None:
            if base_evals is not None and eval_key in base_evals:
                ev = ~np.isnan(base_evals[eval_key])
                if np.any(ev):
                    ax.scatter(
                        base_evals["global_step"][ev] / scale, base_evals[eval_key][ev],
                        color=BASELINE_COLOR, edgecolor="black", marker="o", s=34, zorder=6,
                        label="Eval (Baseline)",
                    )
            if abl_evals is not None and eval_key in abl_evals:
                ev = ~np.isnan(abl_evals[eval_key])
                if np.any(ev):
                    ax.scatter(
                        abl_evals["global_step"][ev] / scale, abl_evals[eval_key][ev],
                        color=ABLATION_COLOR, edgecolor="black", marker="^", s=38, zorder=6,
                        label="Eval (Ablation)",
                    )

        if refs:
            for y_ref, ref_lbl, ref_col, ref_ls in refs:
                ax.axhline(y_ref, color=ref_col, linestyle=ref_ls, linewidth=1.2, label=ref_lbl)

        if annotate_ratio:
            ax.text(
                0.97, 0.93, annotate_ratio, transform=ax.transAxes,
                ha="right", va="top", fontsize=8.0,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
            )

        ax.set_title(title)
        ax.set_xlabel(x_label)
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.legend(loc="best", frameon=True, framealpha=0.88)

    vratio = metrics["vloss_mean_ratio"]
    vloss_note = (
        f"Mean L_vf (γ=0.99 / γ=0.90) = {vratio:.2f}×"
        if math.isfinite(vratio)
        else None
    )
    pratio = metrics["ploss_std_ratio"]
    ploss_note = (
        f"Std L_clip (γ=0.99 / γ=0.90) = {pratio:.2f}×"
        if math.isfinite(pratio)
        else None
    )

    saved: list[Path] = []

    # 1. Hình 1x3: Động học hội tụ (ep_return, x_pos, flag_rate)
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0), dpi=dpi)
    _plot_pair(axes[0], "ep_return", "(a) Lợi tức lượt chơi (Episode Return)", "Episode Return (thô)")
    _plot_pair(
        axes[1], "x_pos", "(b) Tọa độ ngang trung bình (x_pos)", "Tọa độ x_pos (pixel)",
        refs=[(400.0, "Ngưỡng ống nước (400)", "#555555", ":")], eval_key="mean_x_pos",
    )
    _plot_pair(
        axes[2], "flag_rate", "(c) Tỷ lệ chạm cờ (flag_rate)", "Tỷ lệ chạm cờ",
        refs=[(0.8, "Ngưỡng mục tiêu (0.8)", REF_GREEN, "-.")], ylim=(-0.03, 1.05), eval_key="flag_rate",
    )
    fig.suptitle(f"So sánh tốc độ hội tụ trên Màn 1-1: {base_label} vs {abl_label}", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    p1 = out_dir / "ablation_convergence_3panel.png"
    fig.savefig(p1, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Hình 1x3: Chuyên sâu Người 2 — Critic Loss, Actor Loss ± 1σ, Entropy
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.0), dpi=dpi)
    _plot_pair(
        axes[0], "value_loss", "(a) Critic Loss (MSE value_loss)", "Value Loss L_vf",
        annotate_ratio=vloss_note,
    )
    _plot_pair(
        axes[1], "policy_loss", "(b) Actor Surrogate Loss & ±1σ", "Policy Loss L_clip",
        show_band=True, annotate_ratio=ploss_note,
    )
    _plot_pair(
        axes[2], "entropy", "(c) Policy Entropy H(π)", "Entropy H(π)",
        refs=[
            (max_ent, f"Khởi tạo ln({n_actions}) ≈ {max_ent:.3f}", REF_GREEN, "--"),
            (0.1, "Sụp đổ (0.1)", REF_RED, ":"),
        ],
        ylim=(0.0, max(max_ent * 1.08, float(np.nanmax(base_prog["entropy"])) * 1.05)),
    )
    fig.suptitle(
        f"Ảnh hưởng của γ đến phương sai Critic, dao động Actor và khám phá: {base_label} vs {abl_label}",
        fontsize=11.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    p2 = out_dir / "ablation_actor_critic_loss_3panel.png"
    fig.savefig(p2, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Hình 1x2: Chuẩn cột đơn/đôi A4 — Critic Loss & Độ lệch chuẩn trượt σ(value_loss) + Approx KL
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), dpi=dpi)
    _plot_pair(
        axes[0], "value_loss", "(a) Critic Loss L_vf theo bước tác tử", "Value Loss L_vf",
        annotate_ratio=vloss_note,
    )
    std_vb = rolling_std(base_prog["value_loss"], window=smooth_window)
    std_va = rolling_std(abl_prog["value_loss"], window=smooth_window)
    mb_s, ma_s = ~np.isnan(std_vb), ~np.isnan(std_va)
    if np.any(mb_s):
        axes[1].plot(xb[mb_s], std_vb[mb_s], color=BASELINE_COLOR, linestyle="-", linewidth=2.0, label=f"σ(L_vf) — {base_label}")
    if np.any(ma_s):
        axes[1].plot(xa[ma_s], std_va[ma_s], color=ABLATION_COLOR, linestyle="--", linewidth=2.0, label=f"σ(L_vf) — {abl_label}")
    axes[1].set_title("(b) Độ lệch chuẩn trượt σ(value_loss) & Approx KL")
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel("Độ lệch chuẩn trượt σ(L_vf)")

    ax2 = axes[1].twinx()
    ax2.spines["top"].set_visible(False)
    kl_b_sm = smooth_series(base_prog["approx_kl"], window=smooth_window, ema_alpha=ema_alpha)
    kl_a_sm = smooth_series(abl_prog["approx_kl"], window=smooth_window, ema_alpha=ema_alpha)
    mkb, mka = ~np.isnan(kl_b_sm), ~np.isnan(kl_a_sm)
    if np.any(mkb):
        ax2.plot(xb[mkb], kl_b_sm[mkb], color=BASELINE_COLOR, linestyle=":", linewidth=1.4, alpha=0.85, label=f"Approx KL — {base_label}")
    if np.any(mka):
        ax2.plot(xa[mka], kl_a_sm[mka], color=ABLATION_COLOR, linestyle="-.", linewidth=1.4, alpha=0.85, label=f"Approx KL — {abl_label}")
    ax2.set_ylabel("Approx KL (nét chấm/chấm gạch)")

    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="best", frameon=True, framealpha=0.88, fontsize=7.5)

    fig.suptitle(f"Phân tích bất ổn phương sai mục tiêu R_t của Critic ({base_label} vs {abl_label})", fontsize=11.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    p3 = out_dir / "ablation_critic_variance_2panel.png"
    fig.savefig(p3, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3)

    # 4. Hình 2x3: Bảng tổng hợp toàn diện 6 panel cho Mục 4 Báo cáo 8 trang
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.5), dpi=dpi)
    _plot_pair(axes[0, 0], "ep_return", "(a) Episode Return", "Episode Return (thô)")
    _plot_pair(
        axes[0, 1], "x_pos", "(b) Tọa độ ngang x_pos", "Tọa độ x_pos (pixel)",
        refs=[(400.0, "Ngưỡng ống nước (400)", "#555555", ":")], eval_key="mean_x_pos",
    )
    _plot_pair(
        axes[0, 2], "flag_rate", "(c) Tỷ lệ chạm cờ (flag_rate)", "Tỷ lệ chạm cờ",
        refs=[(0.8, "Ngưỡng mục tiêu (0.8)", REF_GREEN, "-.")], ylim=(-0.03, 1.05), eval_key="flag_rate",
    )
    _plot_pair(
        axes[1, 0], "value_loss", "(d) Critic Loss (value_loss)", "Value Loss L_vf",
        annotate_ratio=vloss_note,
    )
    _plot_pair(
        axes[1, 1], "policy_loss", "(e) Actor Loss (policy_loss) ± 1σ", "Policy Loss L_clip",
        show_band=True, annotate_ratio=ploss_note,
    )
    _plot_pair(
        axes[1, 2], "entropy", "(f) Policy Entropy", "Entropy H(π)",
        refs=[
            (max_ent, f"Khởi tạo ln({n_actions}) ≈ {max_ent:.3f}", REF_GREEN, "--"),
            (0.1, "Sụp đổ (0.1)", REF_RED, ":"),
        ],
        ylim=(0.0, max(max_ent * 1.08, float(np.nanmax(base_prog["entropy"])) * 1.05)),
    )
    fig.suptitle(
        f"Thí nghiệm đối chứng Ablation Study (Màn 1-1): {base_label} vs {abl_label}",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    p4 = out_dir / "ablation_full_6panel.png"
    fig.savefig(p4, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4)

    return saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--baseline-csv", required=True, type=Path,
        help="Đường dẫn tới `progress.csv` hoặc thư mục run Baseline (mặc định γ = 0.90).",
    )
    p.add_argument(
        "--ablation-csv", required=True, type=Path,
        help="Đường dẫn tới `progress.csv` hoặc thư mục run Ablation (mặc định γ = 0.99).",
    )
    p.add_argument(
        "--out-dir", default=Path("results/ablation_gamma"), type=Path,
        help="Thư mục xuất 4 hình 300 DPI và `ablation_summary.txt` (mặc định: results/ablation_gamma).",
    )
    p.add_argument(
        "--max-steps", default=2_000_000, type=int,
        help="Cắt đồng bộ hai chuỗi dữ liệu theo số bước tối đa (mặc định: 2,000,000).",
    )
    p.add_argument("--baseline-label", default="Baseline (γ = 0.90)", help="Nhãn đường Baseline.")
    p.add_argument("--ablation-label", default="Ablation (γ = 0.99)", help="Nhãn đường Ablation.")
    p.add_argument("--smooth-window", default=15, type=int, help="Cửa sổ trung bình trượt / std (mặc định: 15).")
    p.add_argument("--ema-alpha", default=None, type=float, help="Nếu đặt, dùng làm mượt EMA thay trung bình trượt.")
    p.add_argument("--dpi", default=300, type=int, help="Độ phân giải ảnh xuất (mặc định: 300 DPI).")
    p.add_argument("--n-actions", default=7, type=int, help="Số hành động để vẽ tham chiếu ln(n_actions).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)

    base_prog_path, base_eval_path = _resolve_run_paths(args.baseline_csv)
    abl_prog_path, abl_eval_path = _resolve_run_paths(args.ablation_csv)

    base_prog = load_progress_csv(base_prog_path, max_steps=args.max_steps)
    abl_prog = load_progress_csv(abl_prog_path, max_steps=args.max_steps)
    base_evals = load_evals_csv(base_eval_path, max_steps=args.max_steps)
    abl_evals = load_evals_csv(abl_eval_path, max_steps=args.max_steps)

    summary_text, metrics = build_ablation_summary(
        base_prog=base_prog,
        abl_prog=abl_prog,
        base_label=args.baseline_label,
        abl_label=args.ablation_label,
        base_src=base_prog_path,
        abl_src=abl_prog_path,
        max_steps=args.max_steps,
    )
    print(summary_text)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "ablation_summary.txt"
    summary_path.write_text(summary_text + "\n", encoding="utf-8")

    saved = plot_ablation_figures(
        base_prog=base_prog,
        abl_prog=abl_prog,
        base_evals=base_evals,
        abl_evals=abl_evals,
        metrics=metrics,
        out_dir=args.out_dir,
        base_label=args.baseline_label,
        abl_label=args.ablation_label,
        smooth_window=args.smooth_window,
        ema_alpha=args.ema_alpha,
        dpi=args.dpi,
        n_actions=args.n_actions,
    )
    print(f"\nĐã xuất tóm tắt định lượng: {summary_path}")
    print(f"Đã xuất {len(saved)} biểu đồ đối chứng ({args.dpi} DPI) tại: {args.out_dir}")
    for p in saved:
        print(f"  - {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
