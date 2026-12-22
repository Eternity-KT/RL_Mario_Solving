"""Vẽ lại ba biểu đồ đơn giản cho slide (nhãn tiếng Việt, không chú giải thừa).

Chạy từ gốc kho:  python docs/bao-cao/slide-beamer/ve-hinh.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "hinh"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#555555",
    "axes.labelcolor": "#333333",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
})

XANH, CAM, TIM, DO, LA = "#2b4fb3", "#e07b00", "#7d3c98", "#c0392b", "#1e8449"
phay = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def doc(run):
    df = pd.read_csv(ROOT / "runs" / run / "progress.csv")
    df["trieu"] = df["global_step"] / 1e6
    df["co"] = df["flag_rate"].rolling(15, min_periods=1).mean() * 100
    df["ent"] = df["entropy"].rolling(15, min_periods=1).mean()
    return df


# 1) Tỉ lệ chạm cờ khi tập: 1-1, 1-2, 4-4
fig, ax = plt.subplots(figsize=(4.6, 2.25))
for run, ten, mau, (tx, ty) in [
    ("1-1/run1", "1-1", XANH, (0.22, 55)),
    ("1-2/transfer", "1-2", CAM, (1.25, 55)),
    ("4-4/v3_guide_from_1_1", "4-4", TIM, (2.62, 55)),
]:
    df = doc(run)
    ax.plot(df["trieu"], df["co"], color=mau, lw=1.6)
    ax.text(tx, ty, ten, color=mau, fontsize=10, fontweight="bold")
ax.axhline(80, color=DO, ls="--", lw=1)
ax.text(5.0, 77, "ngưỡng qua màn (80%)", color=DO, ha="right", va="top", fontsize=7.5)
ax.set_xlim(0, 5.05)
ax.set_ylim(-3, 103)
ax.set_xlabel("Số bước đã tập (triệu)")
ax.set_ylabel("Chạm cờ (%)")
ax.xaxis.set_major_formatter(phay)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "hoc-ba-man.png", dpi=300)
plt.close(fig)

# 2) Thí nghiệm gamma trên 1-1, đoạn 0-2 triệu bước
a = doc("1-1/run1")
a = a[a["global_step"] <= 2_010_000]
b = doc("1-1/gamma099")
fig, (t, p) = plt.subplots(1, 2, figsize=(4.6, 1.85))
for df, ten, mau, ls in [(a, "γ = 0,9", XANH, "-"), (b, "γ = 0,99", CAM, "--")]:
    t.plot(df["trieu"], df["co"], color=mau, ls=ls, lw=1.5, label=ten)
    p.plot(df["trieu"], df["ent"], color=mau, ls=ls, lw=1.5)
t.axhline(80, color=DO, ls=":", lw=0.9)
t.set_title("Chạm cờ (%)", fontsize=8.5)
p.set_title("Độ ngẫu nhiên khi chọn nút", fontsize=8.5)
t.legend(frameon=False, loc="lower right", fontsize=7.5)
for ax in (t, p):
    ax.set_xlim(0, 2)
    ax.set_xlabel("Số bước (triệu)")
    ax.xaxis.set_major_formatter(phay)
p.yaxis.set_major_formatter(phay)
fig.tight_layout(pad=0.3, w_pad=1.2)
fig.savefig(OUT / "gamma.png", dpi=300)
plt.close(fig)
# 3) So sánh thuật toán trên 4-4: tỉ lệ qua màn khi đánh giá định kỳ (10 ván mỗi mốc, chơi từ đầu màn)
# PPO + dẫn đường đọc từ evals.csv. Go-Explore và RND chưa có log trong kho: giá trị đọc lại từ
# results/so_sanh_4_4/compare_4_4_3way.png (các điểm đều là bội của 0,1); thay bằng evals.csv khi có.
moc = [0.25 * k for k in range(1, 25)]
go_explore = [0, 0, 0, 0, 0, 0, 0, 30, 70, 80, 90, 80, 90, 80, 80, 100, 100, 80, 100, 100, 100, 100, 90, 90]
rnd = [0] * 24
ev = pd.read_csv(ROOT / "runs/4-4/v3_guide_from_1_1/evals.csv")
fig, ax = plt.subplots(figsize=(4.6, 2.25))
ax.axhline(80, color=DO, ls="--", lw=1)
ax.plot(moc, rnd, color=CAM, lw=1.6, marker="^", ms=4, clip_on=False)
ax.plot(moc, go_explore, color=LA, lw=1.6, marker="o", ms=4)
ax.plot(ev["global_step"] / 1e6, ev["flag_rate"] * 100, color=XANH, lw=1.6, marker="s", ms=4)
ax.text(1.95, 55, "Go-Explore", color=LA, fontsize=9, fontweight="bold", ha="right")
ax.text(3.27, 40, "PPO + dẫn đường", color=XANH, fontsize=9, fontweight="bold")
ax.text(3.27, 7, "PPO + RND:\n0% suốt 20,4 triệu bước", color=CAM, fontsize=7.5, fontweight="bold")
ax.text(0.05, 83, "ngưỡng qua màn (80%)", color=DO, va="bottom", fontsize=7.5)
ax.set_xlim(0, 6.1)
ax.set_ylim(-3, 105)
ax.set_xlabel("Số bước đã tập (triệu)")
ax.set_ylabel("Qua màn 4-4 (%)")
ax.xaxis.set_major_formatter(phay)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "so-sanh-4-4.png", dpi=300)
plt.close(fig)
print("xong:", sorted(x.name for x in OUT.iterdir()))
