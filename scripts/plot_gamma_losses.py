"""Biểu đồ 9: so sánh các đại lượng tối ưu hóa PPO giữa γ=0.9 và γ=0.99 (Màn 1-1, 0–2M bước).

    python scripts/plot_gamma_losses.py

Bổ sung cho Biểu đồ 7 (scripts/plot_gamma_compare.py, cùng phong cách). Xuất 09_gamma_losses.png (300 DPI)
và in ra bảng trung bình theo cửa sổ 0.5M bước (số liệu thô, chưa làm trơn) dùng cho loss_summary.md.
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#257de0", "#f47230"]
STYLES = ["-", "--"]
INK, INK2, GRID = "#222222", "#666666", "#e6e6e6"
PANELS = [
    ("value_loss", "Value loss (thang log)", True),
    ("policy_loss", "Policy loss (surrogate)", False),
    ("approx_kl", "KL xấp xỉ giữa hai lần cập nhật", False),
    ("clipfrac", "Tỉ lệ mẫu bị cắt (clipfrac)", False),
]


def read(path, max_steps):
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if int(r["global_step"]) <= max_steps * 1.01]


def smooth(y, w):
    if w <= 1 or len(y) < w:
        return y
    pad = np.concatenate([np.full(w - 1, y[0]), y])
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs=2, type=Path, default=[Path("runs/1-1/run1"), Path("runs/1-1/gamma099")])
    p.add_argument("--labels", nargs=2, default=["γ = 0.9", "γ = 0.99"])
    p.add_argument("--max-steps", type=int, default=2_000_000)
    p.add_argument("--smooth", type=int, default=15)
    p.add_argument("--window", type=int, default=500_000)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--out", type=Path, default=Path("results/thi_nghiem_gamma"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    data = []
    for run in a.runs:
        rows = read(run / "progress.csv", a.max_steps)
        data.append({"steps": np.array([int(r["global_step"]) for r in rows], dtype=float),
                     **{k: np.array([float(r[k]) for r in rows]) for k, _, _ in PANELS}})

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), constrained_layout=True)
    for ax, (key, title, logy) in zip(axes, PANELS):
        for i, (d, lab) in enumerate(zip(data, a.labels)):
            ax.plot(d["steps"] / 1e6, smooth(d[key], a.smooth), color=COLORS[i], ls=STYLES[i], lw=2, label=lab)
        if logy:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("Bước tác tử (triệu)")
        ax.set_xlim(0, a.max_steps / 1e6)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="best")
    fig.suptitle("Biểu đồ 9. Các đại lượng tối ưu hóa PPO theo γ — Màn 1-1, 0–2M bước "
                 "(TB trượt 15 lần cập nhật; so value loss giữa hai γ chỉ mang tính tham khảo, xem loss_summary.md)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    png = a.out / "09_gamma_losses.png"
    fig.savefig(png, dpi=a.dpi)

    # Bảng trung bình theo cửa sổ
    edges = list(range(0, a.max_steps + 1, a.window))
    lines = ["| Cửa sổ (bước) | Đại lượng | " + " | ".join(a.labels) + " | Tỉ số (0.99 / 0.9) |",
             "|---|---|" + "---|" * len(a.labels) + "---|"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        for key, _, _ in PANELS:
            vals = []
            for d in data:
                m = (d["steps"] > lo) & (d["steps"] <= hi)
                vals.append(float(np.mean(d[key][m])) if m.any() else float("nan"))
            ratio = vals[1] / vals[0] if vals[0] not in (0.0,) else float("nan")
            fmt = "{:.4g}"
            lines.append(f"| {lo / 1e6:.1f}–{hi / 1e6:.1f}M | {key} | "
                         + " | ".join(fmt.format(v) for v in vals) + f" | {ratio:.2f} |")
    table = "\n".join(lines)
    print(table)
    print(f"Đã lưu {png}")


if __name__ == "__main__":
    main()
