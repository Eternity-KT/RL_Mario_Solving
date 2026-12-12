# Thiết lập huấn luyện (Mục 6.2)

Sinh tự động bởi `scripts/setup_table.py` từ `config.yaml` và `progress.csv` của từng lần chạy.

## Tổng quan theo lần chạy

| Lần chạy | Màn | Khởi tạo | Phần cứng | Số bước thực chạy | Số lần cập nhật | SPS trung bình cả lần chạy | SPS tức thời (trung vị) | Thời gian chạy (ước tính) |
|---|---|---|---|---:|---:|---:|---:|---:|
| 1-1 / run1 (nộp) | 1-1 | từ đầu (ngẫu nhiên) | Laptop Windows 11 (i7-13650HX 14c/20t, RAM 23,8 GB, RTX 4060 8 GB); 16 môi trường, torch_threads=2 | 5.001.216 | 1221 | 773.5 | 875.9 | ~1g 47p 46s (1.80 giờ) |
| 1-2 / transfer (nộp, màn thưởng) | 1-2 | init_from `runs/1-1/run1/checkpoints/step_005001216.pt` | Kaggle: 4 vCPU + GPU T4; 8 môi trường, torch_threads=4 | 4.001.792 | 1954 | 120.4 | 125.6 | ~9g 13p 57s (9.23 giờ) |
| 1-1 / gamma099 (thí nghiệm γ) | 1-1 | từ đầu (ngẫu nhiên) | Kaggle: 4 vCPU + GPU T4; 16 môi trường, torch_threads=4 | 2.002.944 (dừng sớm. cấu hình 5.000.000) | 489 | 125.1 | 123.3 | ~4g 26p 51s (4.45 giờ) |
| 5-1 / transfer (màn ngoài danh sách, điểm thưởng) | 5-1 | init_from `runs/1-1/run1/checkpoints/step_005001216.pt` | Kaggle: 4 vCPU; 8 môi trường, torch_threads=4 | 4.001.792 | 1954 | 112.5 | 110.9 | ~9g 52p 51s (9.88 giờ) |
| 4-4 / v3_guide (màn lâu đài mê cung ngoài danh sách, điểm thưởng) | 4-4 | init_from `runs/1-1/run1/checkpoints/step_005001216.pt` | Laptop Windows 11 (i7-13650HX 14c/20t, RAM 23,8 GB, RTX 4060 8 GB); 16 môi trường, torch_threads=2 | 4.132.864 (dừng sớm. cấu hình 8.000.000) | 1009 | 309.9 | 409.1 | ~3g 42p 16s (3.70 giờ) |

- **SPS trung bình cả lần chạy** = giá trị `sps` ở dòng cuối của `progress.csv`; train.py ghi `sps` là tốc độ trung bình tích lũy kể từ đầu vòng lặp nên dòng cuối chính là tổng số bước / tổng thời gian.
- **Thời gian chạy là ƯỚC TÍNH**: `progress.csv` không có cột thời điểm, nên thời gian = số bước / `sps` dòng cuối (đã gồm thời gian đánh giá định kỳ và lưu checkpoint trong vòng lặp; không gồm thời gian khởi tạo môi trường, cài đặt thư viện trên Colab/Kaggle).
- **SPS tức thời (trung vị)**: suy từ hiệu thời gian tích lũy giữa hai dòng liên tiếp.
- Kiểm tra resume: runs/1-1/run1: không resume; runs/1-2/transfer: không resume; runs/1-1/gamma099: không resume; runs/5-1/transfer: không resume; runs/4-4/v3_guide_from_1_1: không resume.
- Lưu ý: `diagnostics_report.txt` tính thời gian theo trung bình các giá trị `sps` đã ghi (666.2, 125.0, 121.4, 110.5, 347.6), là trung bình của các trung bình tích lũy nên lệch so với con số ở bảng trên; dùng con số ở bảng này cho báo cáo.

## Cấu hình cuối cùng (so sánh theo cột)

Dòng **in đậm** là tham số khác nhau giữa các lần chạy.

| Tham số | 1-1 / run1 (nộp) | 1-2 / transfer (nộp, màn thưởng) | 1-1 / gamma099 (thí nghiệm γ) | 5-1 / transfer (màn ngoài danh sách, điểm thưởng) | 4-4 / v3_guide (màn lâu đài mê cung ngoài danh sách, điểm thưởng) |
|---|---|---|---|---|---|
| **level** | **1-1** | **1-2** | **1-1** | **5-1** | **4-4** |
| seed | 1 | 1 | 1 | 1 | 1 |
| **init_from** | **—** | **runs/1-1/run1/checkpoints/step_005001216.pt** | **—** | **runs/1-1/run1/checkpoints/step_005001216.pt** | **runs/1-1/run1/checkpoints/step_005001216.pt** |
| **algo.total_steps (cấu hình)** | **5.000.000** | **4.000.000** | **5.000.000** | **4.000.000** | **8.000.000** |
| **algo.num_envs** | **16** | **8** | **16** | **8** | **16** |
| algo.num_steps | 256 | 256 | 256 | 256 | 256 |
| algo.num_minibatches | 8 | 8 | 8 | 8 | 8 |
| algo.update_epochs | 4 | 4 | 4 | 4 | 4 |
| **algo.lr** | **0.00025** | **0.00025** | **0.00025** | **0.00025** | **0.00015** |
| algo.anneal_lr | true | true | true | true | true |
| algo.adam_eps | 1e-05 | 1e-05 | 1e-05 | 1e-05 | 1e-05 |
| **algo.gamma** | **0.9** | **0.9** | **0.99** | **0.9** | **0.97** |
| algo.gae_lambda | 0.95 | 0.95 | 0.95 | 0.95 | 0.95 |
| algo.clip_coef | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| algo.clip_vloss | false | false | false | false | false |
| algo.norm_adv | true | true | true | true | true |
| **algo.ent_coef** | **0.01** | **0.01** | **0.01** | **0.01** | **0.005** |
| algo.vf_coef | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
| algo.max_grad_norm | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| **algo.target_kl** | **—** | **—** | **—** | **—** | **0.02** |
| env.actions | simple | simple | simple | simple | simple |
| env.frame_skip | 4 | 4 | 4 | 4 | 4 |
| env.frame_stack | 4 | 4 | 4 | 4 | 4 |
| env.size | 84 | 84 | 84 | 84 | 84 |
| env.weights | [1, 1, 2, 0.05, 0.05] | [1, 1, 2, 0.05, 0.05] | [1, 1, 2, 0.05, 0.05] | [1, 1, 2, 0.05, 0.05] | [1, 1, 2, 0.05, 0.05] |
| env.noop_max | 30 | 30 | 30 | 30 | 30 |
| **env.max_no_progress_steps** | **0** | **0** | **0** | **200** | **250** |
| **env.maze_loop_penalty** | **—** | **—** | **—** | **—** | **15** |
| **env.maze_guide_bonus** | **—** | **—** | **—** | **—** | **25** |
| env.normalize_reward | true | true | true | true | true |
| **torch_threads** | **2** | **4** | **4** | **4** | **2** |
| **checkpoint_every** | **500.000** | **500.000** | **500.000** | **500.000** | **250.000** |
| **eval_episodes** | **5** | **5** | **5** | **5** | **10** |
| device | auto | auto | auto | auto | auto |
| batch = num_envs × num_steps (suy ra) | **4.096** | **2.048** | **4.096** | **2.048** | **4.096** |
| minibatch (suy ra) | **512** | **256** | **512** | **256** | **512** |

- `env.weights` = trọng số [tiến x, thời gian, chết/cờ, xu, điểm] của phần thưởng định hình (xem `mario_ppo/env.py`).
- `run_dir` khác nhau (Kaggle ghi `/kaggle/working/...`) nên không đưa vào bảng.
- Run gamma099 giữ `total_steps = 5.000.000` để lịch giảm LR trùng với run1, nhưng dừng ở ~2M bước.
- Run 4-4 (`v3_guide_from_1_1`) cấu hình `total_steps = 8.000.000`, dừng sớm tại 4.132.864 bước sau khi hai mốc đánh giá định kỳ liên tiếp (3,75M và 4,00M) đạt 10/10 (`flag_rate = 1,00`); checkpoint nộp là bước 4.001.792 (`flag_rate = 0,95` trên seed 2026).
