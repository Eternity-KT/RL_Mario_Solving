# Kiểm tra tái lập trên một bản clone sạch

Mục đích: giả lập "máy khác" — chỉ dùng những gì đã commit, chạy đúng lệnh đánh giá của đề (Mục 4) trên hai checkpoint nộp.

- Ngày chạy: 2026-11-30, Windows 11, CPU (torch 2.15.0+cpu, không GPU), Python 3.11.9 từ `.venv` của repo.
- Commit được clone: `1b2e82e` (HEAD của `main`).

## Các bước

```bash
git clone d:/RL_Mario_Solving "$TEMP/mario_repro_clone_330"
cd "$TEMP/mario_repro_clone_330"
export PYTHONPATH="$PWD" PYTHONIOENCODING=utf-8
PY=d:/RL_Mario_Solving/.venv/Scripts/python.exe

$PY -c "import mario_ppo; print(mario_ppo.__file__)"
# -> C:\Users\ADMIN\AppData\Local\Temp\mario_repro_clone_330\mario_ppo\__init__.py  (dùng mã của bản clone, không phải repo gốc)

$PY -m mario_ppo.evaluate --ckpt runs/1-1/run1/checkpoints/step_005001216.pt     --level 1-1 --episodes 20 --seed 2026 --out k11.json
$PY -m mario_ppo.evaluate --ckpt runs/1-2/transfer/checkpoints/step_004001792.pt --level 1-2 --episodes 20 --seed 2026 --out k12.json
```

Checkpoint có trong bản clone (tức là đã commit, không chỉ nằm ở máy cá nhân), MD5 trùng với bản trong repo:

| Checkpoint | Kích thước | MD5 |
|---|---:|---|
| `runs/1-1/run1/checkpoints/step_005001216.pt` | 20.274.610 B | `a6b43cef5e206f2c0b87ec64bc7c7da3` |
| `runs/1-2/transfer/checkpoints/step_004001792.pt` | 20.275.149 B | `25946a4157d6a4108f3cc3a2bd0a0a55` |

## Kết quả

| Màn | Checkpoint | flag_rate (clone sạch) | x_pos TB | Thời gian | flag_rate đã nộp (`results/`) | Khớp? |
|---|---|---:|---:|---:|---:|---|
| 1-1 | step_005001216 | **1,00** (20/20) | 3161 | 144 s | 0,95 (`ket-qua-1-1.json`); 1,00 (`ket-qua-1-1-recheck.json`) | khớp hoàn toàn với bản *recheck*; lệch 1 lượt so với bản gốc |
| 1-2 | step_004001792 | **0,95** (19/20) | 3130,45 | 131 s | 0,95 (`ket-qua-1-2.json`) | khớp hoàn toàn (cùng x_pos và số bước từng lượt) |

Cả hai đều vượt ngưỡng 0,8 của đề.

## Nhận xét về độ lệch ở 1-1

- Số NOOP đầu lượt (`noop_steps`) giống hệt nhau, vì sinh từ seed 2026 bằng NumPy.
- Kết quả 1-1 trên clone trùng **từng lượt** (x_pos và số bước) với `ket-qua-1-1-recheck.json` đã commit, nhưng khác
  `ket-qua-1-1.json` (bản gốc ngày 25/11): ở bản gốc lượt cuối dừng tại x = 1816. Số bước từng lượt đã khác ngay từ lượt đầu (277 so với 278).
- Lý do khả dĩ: `evaluate.py` lấy mẫu hành động ngẫu nhiên với **một** `torch.manual_seed(seed)` cho cả 20 lượt. Chỉ cần sai khác số thực rất nhỏ
  (thư viện torch/BLAS, số luồng CPU, CPU so với GPU) làm một lần lấy mẫu đổi hành động là mọi lượt sau sẽ khác. Vì vậy kết quả tái lập chính xác
  trên cùng môi trường phần mềm, nhưng giữa các máy có thể lệch ±1 lượt.
- Đề xuất cho báo cáo: ghi flag_rate 1-1 là **0,95–1,00** tùy máy (bản nộp chính thức 0,95, chạy lại trên clone sạch 1,00); 1-2 ổn định 0,95.

Bản clone tạm đã được xóa sau khi kiểm tra.
