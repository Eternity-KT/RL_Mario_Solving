"""Phân tích thất bại: chạy lại giao thức đánh giá của mario_ppo.evaluate (cùng NOOP, cùng seed, cùng cách
lấy mẫu hành động) nhưng ghi thêm, cho từng lượt, nguyên nhân kết thúc và vị trí cuối.

    python scripts/failure_analysis.py --ckpt runs/1-1/run1/checkpoints/step_005001216.pt --level 1-1 \
        --episodes 100 --seed 7 --out results/phan_tich_that_bai/eval100-1-1.json

Nguyên nhân kết thúc (cột "cause"):
  flag     - chạm cờ (info["flag_get"])
  died     - môi trường kết thúc lượt mà không chạm cờ (môi trường gốc dừng ngay khi Mario bắt đầu chết)
             hoặc đồng hồ trò chơi về 0 (khi đó ghi "time_up")
  timeout  - hết --max-steps bước tác tử mà lượt chưa kết thúc (thường là bị kẹt trước chướng ngại vật)
Không sửa mario_ppo; chỉ import. Tệp JSON giữ mọi trường của evaluate.py và thêm "details".
Với các lượt thất bại, lưu khung hình RGB gốc ~0.5 giây trước khi kết thúc vào --frames-dir (nếu có).
"""
import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch

from mario_ppo.env import make_env
from mario_ppo.evaluate import NOOP, load_model


def run(model, level, env_cfg, episodes, seed, max_steps, max_noop=30, frames_dir=None, back=8):
    # Giống hệt mario_ppo.evaluate.run_episodes để kết quả trùng với script chấm điểm.
    rng = np.random.default_rng(seed)
    noops = [int(n) for n in rng.integers(0, max_noop + 1, size=episodes)]
    env = make_env(level, **dict(env_cfg, eval_mode=True, record_frames=False))
    model.eval()
    torch.manual_seed(seed)
    raw = env.unwrapped
    details = []
    try:
        for i, n in enumerate(noops):
            obs, info = env.reset(seed=seed + i)
            done, steps, term = False, 0, False
            screens = deque(maxlen=back + 1)
            for _ in range(n):
                obs, _, term, trunc, info = env.step(NOOP)
                if term or trunc:
                    done = True
                    break
            while not done and steps < max_steps:
                action, _, _ = model.act(torch.as_tensor(np.asarray(obs)[None]))
                obs, _, term, trunc, info = env.step(int(action))
                done, steps = term or trunc, steps + 1
                if frames_dir is not None:
                    screens.append(np.array(raw.screen, copy=True))
            flag = bool(info.get("flag_get", False))
            if flag:
                cause = "flag"
            elif not done:
                cause = "timeout"
            elif int(info.get("time", 1)) <= 0:
                cause = "time_up"
            else:
                cause = "died"
            d = {"episode": i, "x_pos": int(info.get("x_pos", 0)), "y_pos": int(info.get("y_pos", -1)),
                 "flag_get": flag, "steps": steps, "cause": cause, "game_time": int(info.get("time", -1)),
                 "status": str(info.get("status", ""))}
            details.append(d)
            if frames_dir is not None and not flag and screens:
                import imageio.v3 as iio
                frames_dir.mkdir(parents=True, exist_ok=True)
                iio.imwrite(frames_dir / f"{level}_ep{i:03d}_x{d['x_pos']}.png", screens[0])
            print(f"[{level}] lượt {i:3d}: {cause:8s} x={d['x_pos']:5d} y={d['y_pos']:4d} bước={steps}", flush=True)
    finally:
        env.close()
    return details, noops


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # khi bị pipe trên Windows, cp1252 không in được tiếng Việt
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--level", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames-dir", type=Path, default=None, help="lưu khung hình trước khi thất bại")
    a = p.parse_args()
    model, ck = load_model(a.ckpt)
    details, noops = run(model, a.level, ck["config"]["env"], a.episodes, a.seed, a.max_steps,
                         frames_dir=a.frames_dir)
    xs = [d["x_pos"] for d in details]
    flag_rate = float(np.mean([d["flag_get"] for d in details]))
    res = {"level": a.level, "checkpoint": str(a.ckpt), "global_step": int(ck.get("global_step", 0)),
           "seed": a.seed, "episodes": a.episodes, "flag_rate": flag_rate, "x_pos": xs,
           "steps": [d["steps"] for d in details], "noop_steps": noops, "mean_x_pos": float(np.mean(xs)),
           "threshold": a.threshold, "solved": flag_rate >= a.threshold,
           "causes": {c: sum(d["cause"] == c for d in details) for c in ("flag", "died", "time_up", "timeout")},
           "details": details}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{a.level}: flag_rate {flag_rate:.2f}, nguyên nhân {res['causes']} -> {a.out}")


if __name__ == "__main__":
    main()
