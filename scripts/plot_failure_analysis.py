"""Biểu đồ 8: tác tử thường chết ở đâu (Màn 1-1 và 1-2).

    python scripts/plot_failure_analysis.py

Cột trái: vị trí x cuối lượt của các lần đánh giá định kỳ khi huấn luyện (evals.csv, 5 lượt/checkpoint) cùng
x_pos trung bình khi train (progress.csv) -> cho thấy các "bức tường" tác tử bị kẹt lúc đầu.
Cột phải: phân bố x cuối của các lượt THẤT BẠI trong đợt đánh giá 100 lượt (scripts/failure_analysis.py).
Xuất results/phan_tich_that_bai/08_failure_analysis.png (300 DPI) và in bảng cụm vị trí thất bại.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#222222", "#666666", "#e6e6e6"
FLAG_X = 3161
LEVELS = [("1-1", Path("runs/1-1/run1")), ("1-2", Path("runs/1-2/transfer"))]


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def smooth(y, w):
    if w <= 1 or len(y) < w:
        return y
    pad = np.concatenate([np.full(w - 1, y[0]), y])
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def clusters(xs, gap=60):
    """Gom các vị trí x gần nhau (cách nhau <= gap) thành cụm: [(min, max, số lượt)]."""
    xs = sorted(xs)
    out = []
    for x in xs:
        if out and x - out[-1][1] <= gap:
            out[-1] = (out[-1][0], x, out[-1][2] + 1)
        else:
            out.append((x, x, 1))
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # khi bị pipe trên Windows, cp1252 không in được tiếng Việt
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, default=Path("results/phan_tich_that_bai"))
    p.add_argument("--dpi", type=int, default=300)
    a = p.parse_args()

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK})
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.15, 1]})
    for row, (level, run) in enumerate(LEVELS):
        # --- cột trái: tiến trình huấn luyện
        ax = axes[row, 0]
        prog = read_csv(run / "progress.csv")
        st = np.array([int(r["global_step"]) for r in prog]) / 1e6
        xm = smooth(np.array([float(r["x_pos"]) for r in prog]), 15)
        ax.plot(st, xm, color=INK2, lw=1.5, label="x_pos TB khi train (100 lượt, TB trượt 15)")
        ev = read_csv(run / "evals.csv")
        rng = np.random.default_rng(0)
        for r in ev:
            s = int(r["global_step"]) / 1e6
            for x in (int(v) for v in r["x_pos"].split()):
                ok = x >= FLAG_X
                ax.scatter(s + rng.uniform(-0.06, 0.06), x, s=26, zorder=3,
                           color=BLUE if ok else ORANGE, marker="o" if ok else "X",
                           edgecolor="white", linewidth=0.6)
        ax.scatter([], [], s=26, color=BLUE, marker="o", label="lượt đánh giá chạm cờ")
        ax.scatter([], [], s=26, color=ORANGE, marker="X", label="lượt đánh giá thất bại")
        ax.axhline(FLAG_X, color=INK2, lw=1, ls=":")
        ax.set_ylim(0, 3450)
        ax.set_xlim(0, st.max() * 1.03)
        ax.set_ylabel("x cuối lượt")
        ax.set_title(f"Màn {level} — x cuối lượt trong quá trình huấn luyện (đánh giá 5 lượt/0,5M bước)",
                     fontsize=10, loc="left")
        if row == 1:
            ax.set_xlabel("Bước tác tử (triệu)")
        ax.legend(frameon=False, loc="lower right", fontsize=8)

        # --- cột phải: thất bại trong đánh giá 100 lượt
        ax = axes[row, 1]
        res = json.loads((a.dir / f"eval100-{level}.json").read_text(encoding="utf-8"))
        fails = [d for d in res["details"] if not d["flag_get"]]
        n_fail = len(fails)
        bins = np.arange(0, FLAG_X + 100, 50)
        died = [d["x_pos"] for d in fails if d["cause"] == "died"]
        stuck = [d["x_pos"] for d in fails if d["cause"] in ("time_up", "timeout")]
        ax.hist([died, stuck], bins=bins, stacked=True, color=[ORANGE, BLUE],
                edgecolor="white", linewidth=0.8,
                label=[f"chết ({len(died)})", f"hết giờ / hết 3000 bước — bị kẹt ({len(stuck)})"])
        ax.axvline(FLAG_X, color=INK2, lw=1, ls=":")
        ax.text(FLAG_X - 20, 0.97, "cột cờ", transform=ax.get_xaxis_transform(), ha="right", va="top",
                color=INK2, fontsize=8)
        ax.set_xlim(0, 3300)
        top = max([np.histogram(died + stuck, bins=bins)[0].max(), 1])
        ax.set_ylim(0, top + 1.5)
        ax.yaxis.get_major_locator().set_params(integer=True)
        ax.set_ylabel("Số lượt thất bại")
        ax.set_title(f"Màn {level} — vị trí thất bại, 100 lượt seed {res['seed']}: "
                     f"flag_rate {res['flag_rate']:.2f} ({n_fail} thất bại)", fontsize=10, loc="left")
        if row == 1:
            ax.set_xlabel("x cuối lượt (cùng thang với trục tung bên trái)")
        if n_fail:
            ax.legend(frameon=False, loc="upper left", fontsize=8)
        print(f"Màn {level}: flag_rate {res['flag_rate']:.2f}, {n_fail} thất bại, nguyên nhân {res['causes']}")
        for lo, hi, n in clusters([d["x_pos"] for d in fails]):
            print(f"   cụm x {lo}–{hi}: {n} lượt")
    fig.suptitle("Biểu đồ 8. Tác tử thường thất bại ở đâu — trái: các điểm kẹt khi huấn luyện; "
                 "phải: thất bại của mô hình cuối trong 100 lượt đánh giá",
                 fontsize=10, color=INK, x=0.01, ha="left")
    for ax in axes.flat:
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    png = a.dir / "08_failure_analysis.png"
    fig.savefig(png, dpi=a.dpi)
    print(f"Đã lưu {png}")


if __name__ == "__main__":
    main()
