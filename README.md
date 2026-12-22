# Dạy Super Mario Bros vượt màn bằng PPO

Dự án học thuật triển khai Actor–Critic, Generalized Advantage Estimation (GAE) và Proximal Policy Optimization (PPO) bằng PyTorch. Tác tử học từ khung hình Mario đã tiền xử lý. [Đề bài](de-bai.md) mô tả mục tiêu, giao thức đánh giá và nội dung nộp.

```text
Mario → wrappers → ảnh xám xếp chồng → Actor–Critic → hành động
Dữ liệu rollout → GAE → cập nhật PPO → CSV và checkpoint
Checkpoint → đánh giá → kết quả JSON và video tùy chọn
```

| Đường dẫn | Vai trò |
| --- | --- |
| [env.py](mario_ppo/env.py), [wrappers.py](mario_ppo/wrappers.py) | Tạo môi trường, ánh xạ nút, xử lý ảnh và phần thưởng. |
| [model.py](mario_ppo/model.py), [ppo.py](mario_ppo/ppo.py) | CNN Actor–Critic, ước lượng lợi thế và cập nhật PPO. |
| [train.py](mario_ppo/train.py), [evaluate.py](mario_ppo/evaluate.py) | Huấn luyện, lưu tiến trình và đánh giá theo đề. |
| [configs/default.yaml](configs/default.yaml), [tests/](tests/) | Cấu hình mặc định và bộ kiểm thử. |
| [scripts/](scripts/), [notebooks/](notebooks/) | Vận hành, phân tích, đóng gói và huấn luyện trên cloud. |
| [runs/](runs/), [results/](results/), [docs/](docs/) | Cấu hình đã dùng, checkpoint, số liệu, báo cáo và bàn giao. |

## Cài đặt

Dùng **Python 3.11** như CI. Bộ thư viện Mario dùng NumPy 1.x và hỗ trợ Python 3.10–3.12. Khi pip phải build `nes-py` từ nguồn, Windows cần MSVC Build Tools cùng Windows SDK, còn Ubuntu cần `build-essential`. Xem các thư viện hệ thống trong [workflow CI](.github/workflows/tests.yml).

Từ thư mục gốc, ví dụ với Conda:

```powershell
conda create -n mario-ppo python=3.11 pip
conda activate mario-ppo
python -c "import sys; print(sys.executable)"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
python -m pip check
```

Trên Linux/macOS/WSL có thể dùng `python3.11 -m venv .venv` rồi `source .venv/bin/activate` trước khi chạy các lệnh pip. Lệnh cài Torch minh họa dùng bản CPU. Repo cũng có [script cài đặt](docs/HUONG_DAN_NHOM.md#1-cài-môi-trường). Khi dùng công cụ vẽ biểu đồ và xuất báo cáo Markdown, cài thêm `matplotlib`, `markdown`, `pypdf`. Script xuất PDF cần Edge hoặc Chrome.

## Kiểm thử và chạy nhanh

```powershell
python -m pytest -q
python -m pytest -q tests/test_gae.py tests/test_ppo.py tests/test_nhom_ppo.py
python -m mario_ppo.train algo.num_envs=1 algo.num_steps=32 algo.num_minibatches=2 algo.update_epochs=1 algo.total_steps=64 checkpoint_every=32 eval_episodes=1 eval_max_steps=20 video=false run_dir=runs/quick-start
```

Lệnh cuối thử hai lần cập nhật PPO và ghi CSV/checkpoint. Chọn `run_dir` mới cho lần thử khác. Test tích hợp cần trình giả lập. Các test GAE/PPO dùng tensor và mạng nhỏ để kiểm tra riêng thuật toán.

## Huấn luyện và checkpoint

```powershell
python -m mario_ppo.train
python -m mario_ppo.train --config configs/default.yaml level=1-4 algo.total_steps=8000000 seed=2
python -m mario_ppo.train algo.num_envs=8 run_dir=runs/1-1/thu-nghiem
```

`--config` chọn tệp YAML. Đối số `khóa=giá_trị` ghi đè cấu hình theo tên khóa lồng nhau. Khóa không có trong `configs/default.yaml` bị từ chối (trừ mục `model`), nên khi thêm mẹo mới hãy khai báo khóa ở đó. Theo mặc định, mỗi lần cập nhật thu 256 bước trên 16 môi trường, thành 4096 mẫu.

| Đầu ra trong `run_dir` | Nội dung |
| --- | --- |
| `config.yaml` | Cấu hình đã dùng. |
| `progress.csv` | Mỗi cập nhật một dòng, gồm SPS, LR, loss, entropy, KL, clip fraction và thống kê lượt chơi. |
| `evals.csv` | Đánh giá định kỳ khi lưu checkpoint và bật `eval_episodes`. |
| `checkpoints/step_*.pt` | Model, optimizer, số bước và cấu hình. |
| `videos/step_*.mp4` | Video khi bật đánh giá định kỳ và `video`. |

- **Tiếp tục cùng run bằng `resume=<checkpoint.pt>`.** Chương trình khôi phục model, optimizer và số bước. Dùng lại cấu hình huấn luyện để giữ lịch LR. Đặt `run_dir` cũ nếu muốn ghi nối: `config.yaml` gốc được giữ nguyên, cấu hình phiên mới nằm ở `config_resume_*.yaml`, và các dòng CSV ghi sau checkpoint được chuyển sang `*_truoc_resume_*.csv`.
- **Chuyển màn bằng `init_from=<checkpoint.pt>`.** Chương trình lấy trọng số, tạo optimizer mới và đếm bước từ 0.

```powershell
python -m mario_ppo.train level=1-2 init_from=runs/1-1/run1/checkpoints/step_005001216.pt run_dir=runs/1-2/transfer-moi
```

Các mẹo huấn luyện được bật trong khối `if not eval_mode:` của [make_env](mario_ppo/env.py). Giữ nguyên script đánh giá và nhánh môi trường đánh giá theo đề.

## Đánh giá và tái lập

```powershell
python -m mario_ppo.evaluate --ckpt runs/1-1/run1/checkpoints/step_005001216.pt --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1-moi.json --video 1-1-moi.mp4
```

Giao thức chấm dùng 20 lượt, seed 2026 và ngưỡng `flag_rate >= 0.8`. Mỗi lượt có số NOOP đầu lượt được sinh từ seed. Dùng checkpoint cùng cấu hình đã lưu để đối chiếu. Lần đánh giá định kỳ trong lúc train có seed và số lượt riêng.

Huấn luyện lại một run đã nộp từ đúng cấu hình của nó (chọn `run_dir` mới để không ghi vào run cũ):

```powershell
python -m mario_ppo.train --config runs/4-4/v3_guide_from_1_1/config.yaml run_dir=runs/4-4/chay-lai
```

Hai lần huấn luyện cùng cấu hình và cùng seed trên một máy CPU cho kết quả trùng nhau. Các run đã nộp được huấn luyện trước khi sửa lỗi seed của NOOP và trên phần cứng khác, nên chạy lại chỉ cho kết quả tương đương, không trùng từng bit. Đánh giá các checkpoint đã nộp không bị ảnh hưởng.

| Màn | Tỉ lệ chạm cờ trong JSON gốc |
| --- | ---: |
| [1-1](results/man_1_1/ket-qua-1-1.json) | 0.95 |
| [1-2](results/man_1_2/ket-qua-1-2.json) | 0.95 |
| [4-4](results/man_4_4/ket-qua-4-4.json) | 0.95 |
| [5-1](results/man_5_1/ket-qua-5-1.json) | 0.90 |
| [8-1](results/man_8_1/ket-qua-8-1.json) | 0.75 |

Xem thêm [kiểm tra tái lập](results/bao_cao_so_lieu/kiem_tra_tai_lap.md), [kết quả kiểm thử đã lưu](results/bao_cao_so_lieu/pytest.md), [thí nghiệm gamma](results/thi_nghiem_gamma/gamma_compare_summary.txt) và [báo cáo](docs/bao-cao/acl/bao-cao.pdf).
