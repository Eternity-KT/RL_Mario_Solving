"""Sinh bảng "Thiết lập huấn luyện" (Mục 6.2 của đề) từ config.yaml + progress.csv của các lần chạy nộp.

    python scripts/setup_table.py                       # mặc định: 3 run của nhóm
    python scripts/setup_table.py --out results/bao_cao_so_lieu/thiet_lap_huan_luyen.md

Ghi chú về thời gian: progress.csv không có cột thời điểm. Cột `sps` do train.py ghi là tốc độ
TRUNG BÌNH TÍCH LŨY kể từ lúc bắt đầu vòng lặp: sps = (bước - bước_đầu) / (thời_gian_đã_trôi).
Vì vậy thời gian đã trôi tại mỗi dòng = (bước - bước_đầu) / sps, và dòng cuối cho thời gian chạy
ước tính của cả lần chạy (sai số do làm tròn sps tới 0,1). Tốc độ tức thời giữa hai lần cập nhật
được suy ra từ hiệu hai giá trị thời gian liên tiếp.
"""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# Thông tin không có trong log, nhóm ghi tay (nguồn: máy trạm cá nhân, nhật ký Kaggle).
RUNS = [
    {"name": "1-1 / run1 (nộp)", "dir": "runs/1-1/run1",
     "hardware": "Laptop Windows 11 (i7-13650HX 14c/20t, RAM 23,8 GB, RTX 4060 8 GB); 16 môi trường, torch_threads=2"},
    {"name": "1-2 / transfer (nộp, màn thưởng)", "dir": "runs/1-2/transfer",
     "hardware": "Kaggle: 4 vCPU + GPU T4; 8 môi trường, torch_threads=4"},
    {"name": "1-1 / gamma099 (thí nghiệm γ)", "dir": "runs/1-1/gamma099",
     "hardware": "Kaggle: 4 vCPU + GPU T4; 16 môi trường, torch_threads=4"},
    {"name": "5-1 / transfer (màn ngoài danh sách, điểm thưởng)", "dir": "runs/5-1/transfer",
     "hardware": "Kaggle: 4 vCPU; 8 môi trường, torch_threads=4"},
    {"name": "4-4 / v3_guide (màn lâu đài mê cung ngoài danh sách, điểm thưởng)", "dir": "runs/4-4/v3_guide_from_1_1",
     "hardware": "Laptop Windows 11 (i7-13650HX 14c/20t, RAM 23,8 GB, RTX 4060 8 GB); 16 môi trường, torch_threads=2"},
]

# (khóa hiển thị, đường dẫn trong config)
PARAMS = [
    ("level", "level"), ("seed", "seed"), ("init_from", "init_from"),
    ("algo.total_steps (cấu hình)", "algo.total_steps"),
    ("algo.num_envs", "algo.num_envs"), ("algo.num_steps", "algo.num_steps"),
    ("algo.num_minibatches", "algo.num_minibatches"), ("algo.update_epochs", "algo.update_epochs"),
    ("algo.lr", "algo.lr"), ("algo.anneal_lr", "algo.anneal_lr"), ("algo.adam_eps", "algo.adam_eps"),
    ("algo.gamma", "algo.gamma"), ("algo.gae_lambda", "algo.gae_lambda"),
    ("algo.clip_coef", "algo.clip_coef"), ("algo.clip_vloss", "algo.clip_vloss"),
    ("algo.norm_adv", "algo.norm_adv"), ("algo.ent_coef", "algo.ent_coef"),
    ("algo.vf_coef", "algo.vf_coef"), ("algo.max_grad_norm", "algo.max_grad_norm"),
    ("algo.target_kl", "algo.target_kl"),
    ("env.actions", "env.actions"), ("env.frame_skip", "env.frame_skip"),
    ("env.frame_stack", "env.frame_stack"), ("env.size", "env.size"),
    ("env.weights", "env.weights"), ("env.noop_max", "env.noop_max"),
    ("env.max_no_progress_steps", "env.max_no_progress_steps"),
    ("env.maze_loop_penalty", "env.maze_loop_penalty"),
    ("env.maze_guide_bonus", "env.maze_guide_bonus"),
    ("env.normalize_reward", "env.normalize_reward"),
    ("torch_threads", "torch_threads"), ("checkpoint_every", "checkpoint_every"),
    ("eval_episodes", "eval_episodes"), ("device", "device"),
]


def get(cfg: dict, path: str):
    cur = cfg
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def fmt(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return str(v).lower()
    if isinstance(v, list):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, int) and v >= 100000:
        return f"{v:,}".replace(",", ".")
    return str(v)


def hms(sec: float) -> str:
    h, rem = divmod(int(round(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}g {m:02d}p {s:02d}s"


def timing(progress: Path) -> dict:
    rows = list(csv.DictReader(progress.open(encoding="utf-8")))
    steps = [int(float(r["global_step"])) for r in rows]
    sps = [float(r["sps"]) for r in rows]
    elapsed = [s / v for s, v in zip(steps, sps)]  # bước_đầu = 0 (không resume)
    # phát hiện resume: thời gian tích lũy phải tăng đơn điệu
    resumed = any(b < a - 60 for a, b in zip(elapsed, elapsed[1:]))
    inst = [(s2 - s1) / (e2 - e1) for s1, s2, e1, e2 in zip(steps, steps[1:], elapsed, elapsed[1:]) if e2 > e1]
    return {"updates": len(rows), "steps": steps[-1], "sps_final": sps[-1],
            "sps_median_inst": statistics.median(inst) if inst else float("nan"),
            "sps_mean_logged": statistics.mean(sps), "sps_median_logged": statistics.median(sps),
            "wall": elapsed[-1], "resumed": resumed,
            "flag_final": float(rows[-1]["flag_rate"]), "x_final": float(rows[-1]["x_pos"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/bao_cao_so_lieu/thiet_lap_huan_luyen.md")
    args = ap.parse_args()

    cfgs, tims = [], []
    for r in RUNS:
        d = ROOT / r["dir"]
        cfgs.append(yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")))
        tims.append(timing(d / "progress.csv"))

    L = ["# Thiết lập huấn luyện (Mục 6.2)", "",
         "Sinh tự động bởi `scripts/setup_table.py` từ `config.yaml` và `progress.csv` của từng lần chạy.", ""]

    # --- bảng tổng quan ---
    L += ["## Tổng quan theo lần chạy", "",
          "| Lần chạy | Màn | Khởi tạo | Phần cứng | Số bước thực chạy | Số lần cập nhật | SPS trung bình cả lần chạy | SPS tức thời (trung vị) | Thời gian chạy (ước tính) |",
          "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r, c, t in zip(RUNS, cfgs, tims):
        init = f"init_from `{c['init_from']}`" if c.get("init_from") else "từ đầu (ngẫu nhiên)"
        steps = f"{t['steps']:,}".replace(",", ".")
        tot = get(c, "algo.total_steps")
        if tot and t["steps"] < tot:
            steps += f" (dừng sớm, cấu hình {tot:,})".replace(",", ".")
        L.append(f"| {r['name']} | {c['level']} | {init} | {r['hardware']} | {steps} | {t['updates']} | "
                 f"{t['sps_final']:.1f} | {t['sps_median_inst']:.1f} | ~{hms(t['wall'])} ({t['wall'] / 3600:.2f} giờ) |")
    L += ["",
          "- **SPS trung bình cả lần chạy** = giá trị `sps` ở dòng cuối của `progress.csv`; train.py ghi `sps` là tốc độ "
          "trung bình tích lũy kể từ đầu vòng lặp nên dòng cuối chính là tổng số bước / tổng thời gian.",
          "- **Thời gian chạy là ƯỚC TÍNH**: `progress.csv` không có cột thời điểm, nên thời gian = số bước / `sps` dòng cuối "
          "(đã gồm thời gian đánh giá định kỳ và lưu checkpoint trong vòng lặp; không gồm thời gian khởi tạo môi trường, "
          "cài đặt thư viện trên Colab/Kaggle).",
          "- **SPS tức thời (trung vị)**: suy từ hiệu thời gian tích lũy giữa hai dòng liên tiếp.",
          "- Kiểm tra resume: " + "; ".join(f"{r['dir']}: {'CÓ dấu hiệu resume' if t['resumed'] else 'không resume'}"
                                            for r, t in zip(RUNS, tims)) + ".",
          "- Lưu ý: `diagnostics_report.txt` tính thời gian theo trung bình các giá trị `sps` đã ghi "
          "(" + ", ".join(f"{t['sps_mean_logged']:.1f}" for t in tims) + "), là trung bình của các trung bình tích lũy "
          "nên lệch so với con số ở bảng trên; dùng con số ở bảng này cho báo cáo.",
          ""]

    # --- bảng siêu tham số so sánh ---
    L += ["## Cấu hình cuối cùng (so sánh theo cột)", "",
          "Dòng **in đậm** là tham số khác nhau giữa các lần chạy.", "",
          "| Tham số | " + " | ".join(r["name"] for r in RUNS) + " |",
          "|---|" + "---|" * len(RUNS)]
    for label, path in PARAMS:
        vals = [fmt(get(c, path)) for c in cfgs]
        if len(set(vals)) > 1:
            L.append(f"| **{label}** | " + " | ".join(f"**{v}**" for v in vals) + " |")
        else:
            L.append(f"| {label} | " + " | ".join(vals) + " |")
    bs = [get(c, "algo.num_envs") * get(c, "algo.num_steps") for c in cfgs]
    mb = [b // get(c, "algo.num_minibatches") for b, c in zip(bs, cfgs)]
    L.append("| batch = num_envs × num_steps (suy ra) | " + " | ".join(
        (f"**{b:,}**" if len(set(bs)) > 1 else f"{b:,}").replace(",", ".") for b in bs) + " |")
    L.append("| minibatch (suy ra) | " + " | ".join(
        (f"**{m:,}**" if len(set(mb)) > 1 else f"{m:,}").replace(",", ".") for m in mb) + " |")
    L += ["",
          "- `env.weights` = trọng số [tiến x, thời gian, chết/cờ, xu, điểm] của phần thưởng định hình (xem `mario_ppo/env.py`).",
          "- `run_dir` khác nhau (Kaggle ghi `/kaggle/working/...`) nên không đưa vào bảng.",
          "- Run gamma099 giữ `total_steps = 5.000.000` để lịch giảm LR trùng với run1, nhưng dừng ở ~2M bước.",
          "- Run 4-4 (`v3_guide_from_1_1`) cấu hình `total_steps = 8.000.000`, dừng sớm tại 4.132.864 bước sau khi hai mốc đánh giá định kỳ liên tiếp (3,75M và 4,00M) đạt 10/10 (`flag_rate = 1,00`); checkpoint nộp là bước 4.001.792 (`flag_rate = 0,95` trên seed 2026).",
          ""]

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"Đã ghi {out.relative_to(ROOT)}")
    for r, t in zip(RUNS, tims):
        print(f"  {r['dir']}: {t['steps']} bước, SPS {t['sps_final']:.1f}, ~{hms(t['wall'])}")


if __name__ == "__main__":
    main()
