"""Biểu đồ 7: so sánh γ=0.9 và γ=0.99 trên Màn 1-1 (cùng cấu hình, cùng lịch LR, đoạn 0–2M bước).

    python scripts/plot_gamma_compare.py
    python scripts/plot_gamma_compare.py --runs runs/1-1/run1 runs/1-1/gamma099 --labels "γ = 0.9" "γ = 0.99" \
        --max-steps 2000000 --out results/thi_nghiem_gamma

Xuất 07_gamma_compare.png (300 DPI) và gamma_compare_summary.txt (bảng số liệu dùng cho báo cáo).
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#257de0", "#f47230"]  # bảng màu phân loại: slot 1 (xanh), slot 2 (cam)
STYLES = ["-", "--"]  # mã hóa phụ, không phân biệt chỉ bằng màu
INK, INK2, GRID = "#222222", "#666666", "#e6e6e6"
PANELS = [
    ("x_pos", "x_pos cuối lượt (TB 100 lượt)", None),
    ("flag_rate", "Tỉ lệ chạm cờ khi train (100 lượt)", 0.8),
    ("entropy", "Entropy chính sách", None),
]


def read(path, max_steps):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if int(r["global_step"]) <= max_steps * 1.01]
    return rows


def smooth(y, w):
    if w <= 1 or len(y) < w:
        return y
    k = np.ones(w) / w
    pad = np.concatenate([np.full(w - 1, y[0]), y])
    return np.convolve(pad, k, mode="valid")


def first_reach(steps, y, th):
    idx = np.flatnonzero(y >= th)
    return int(steps[idx[0]]) if len(idx) else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs=2, type=Path, default=[Path("runs/1-1/run1"), Path("runs/1-1/gamma099")])
    p.add_argument("--labels", nargs=2, default=["γ = 0.9", "γ = 0.99"])
    p.add_argument("--max-steps", type=int, default=2_000_000)
    p.add_argument("--smooth", type=int, default=15)
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--out", type=Path, default=Path("results/thi_nghiem_gamma"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    data = []
    for run in a.runs:
        prog = read(run / "progress.csv", a.max_steps)
        ev = read(run / "evals.csv", a.max_steps)
        data.append({
            "steps": np.array([int(r["global_step"]) for r in prog], dtype=float),
            **{k: np.array([float(r[k]) for r in prog]) for k, _, _ in PANELS},
            "lr": np.array([float(r["lr"]) for r in prog]),
            "ev_steps": [int(r["global_step"]) for r in ev],
            "ev_flag": [float(r["flag_rate"]) for r in ev],
        })

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    for ax, (key, title, th) in zip(axes, PANELS):
        for i, (d, lab) in enumerate(zip(data, a.labels)):
            y = smooth(d[key], a.smooth)
            ax.plot(d["steps"] / 1e6, y, color=COLORS[i], ls=STYLES[i], lw=2, label=lab)
        if th is not None:
            ax.axhline(th, color=INK2, lw=1, ls=":")
            ax.text(0.02, th + 0.02, f"ngưỡng {th}", color=INK2, fontsize=8, transform=ax.get_yaxis_transform())
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("Bước tác tử (triệu)")
        ax.set_xlim(0, a.max_steps / 1e6)
        ax.grid(True, color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle("Biểu đồ 7. Ảnh hưởng của hệ số chiết khấu γ — Màn 1-1, cùng cấu hình và lịch LR (đường TB trượt 15 lần cập nhật)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    png = a.out / "07_gamma_compare.png"
    fig.savefig(png, dpi=a.dpi)

    lines = [f"SO SÁNH γ — Màn 1-1, đoạn 0–{a.max_steps:,} bước (số liệu thô, chưa làm trơn)", ""]
    marks = [250_000, 500_000, 750_000, 1_000_000, 1_500_000, a.max_steps]
    head = f"{'bước':>10} | " + " | ".join(f"{lab:^28}" for lab in a.labels)
    lines += [head, f"{'':>10} | " + " | ".join(f"{'x_pos':>8} {'flag':>5} {'entropy':>8}  " for _ in a.labels)]
    for m in marks:
        cells = []
        for d in data:
            j = int(np.argmin(np.abs(d["steps"] - m)))
            cells.append(f"{d['x_pos'][j]:8.1f} {d['flag_rate'][j]:5.2f} {d['entropy'][j]:8.3f}  ")
        lines.append(f"{m:>10,} | " + " | ".join(cells))
    lines.append("")
    for d, lab in zip(data, a.labels):
        reach = {th: first_reach(d["steps"], d["flag_rate"], th) for th in (0.5, 0.8, 0.9)}
        lines.append(f"{lab}: lần đầu flag_rate khi train >= 0.5 / 0.8 / 0.9 tại bước "
                     + " / ".join(f"{v:,}" if v else "chưa đạt" for v in reach.values()))
        lines.append(f"{lab}: đánh giá định kỳ (5 lượt) " + ", ".join(
            f"{s:,}: {f:.1f}" for s, f in zip(d["ev_steps"], d["ev_flag"])))
    n = min(len(data[0]["lr"]), len(data[1]["lr"]))  # so trên các bước chung
    same_lr = np.array_equal(data[0]["steps"][:n], data[1]["steps"][:n]) and np.allclose(
        data[0]["lr"][:n], data[1]["lr"][:n])
    lines.append(f"Lịch LR hai run trùng nhau trên đoạn so sánh: {'có' if same_lr else 'KHÔNG'}")
    txt = a.out / "gamma_compare_summary.txt"
    txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Đã lưu {png} và {txt}")


if __name__ == "__main__":
    main()
