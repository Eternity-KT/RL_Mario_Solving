# Dạy Mario vượt màn bằng PPO

**Đồ án cuối kỳ — Học phần Học tăng cường, học kỳ 1 năm học 2026–2027**

- Nhóm số: `> [CHÈN: số nhóm, nguồn: danh sách lớp]`
- Thành viên: `> [CHÈN: họ tên + MSSV của 4 thành viên (Người 1–4), nguồn: nhóm xác nhận]`
- Màn thưởng đã chọn: **1-2**, khởi tạo từ checkpoint 1-1 của nhóm (học chuyển giao).

> **Bản nháp.** Mọi chỗ `> [CHÈN: ...]` cần nhóm điền trước khi xuất PDF. Danh sách đầy đủ ở mục "Ghi chú cho nhóm" cuối tệp.

## Tóm tắt

Nhóm tự cài đặt các thành phần cốt lõi của PPO kiểu actor–critic (wrapper tiền xử lý, mạng CNN hai đầu, GAE, mục tiêu cắt, vòng cập nhật nhiều epoch) và huấn luyện tác tử chơi Super Mario Bros từ điểm ảnh trên môi trường `mo-supermario-v0`. Với cùng một cấu hình (γ = 0,9, λ = 0,95, ε = 0,2, 7 hành động `simple`, trọng số phần thưởng `[1; 1; 2; 0,05; 0,05]`), tác tử vượt màn 1-1 sau 5 triệu bước với `flag_rate` = 0,95 theo giao thức chấm (seed 2026, 20 lượt), và vượt màn thưởng 1-2 sau 4 triệu bước học chuyển giao từ checkpoint 1-1, cũng với `flag_rate` = 0,95. Để lấy điểm thưởng ngoài danh sách, nhóm vượt thành công thêm hai màn: **5-1** (`flag_rate` = 0,90 sau 4 triệu bước, học chuyển giao từ 1-1 và bật cắt lượt khi kẹt) và **4-4 — lâu đài mê cung Bowser** (`flag_rate` = 0,95 — 19/20 lượt chạm rìu sau 4 triệu bước, học chuyển giao từ 1-1 kết hợp wrapper định hình mê cung chỉ bật lúc huấn luyện `MazeLoopPenalty` + `MazeCorridorGuide`, γ = 0,97, `target_kl` = 0,02). Thí nghiệm so sánh γ = 0,99 với γ = 0,9 trên 1-1 cho thấy γ lớn hơn làm tác tử đạt các ngưỡng tỉ lệ chạm cờ chậm hơn khoảng 130–260 nghìn bước và giữ entropy cao hơn, nhưng đến 1,5–2 triệu bước thì hai cấu hình gần như ngang nhau. Trong quá trình tích hợp, nhóm phát hiện và sửa một lỗi khi học chuyển giao bằng `resume=` (lịch tốc độ học bị kế thừa từ màn nguồn) bằng tùy chọn mới `init_from=`.

---

## 1. Cài đặt

Mã nguồn nằm trong `mario_ppo/`. Chuỗi wrapper (từ trong ra ngoài, theo `env.py`):

> môi trường gốc → `DeathPenaltyFix` → `XPosWrapFix` → `ButtonActions` → **`FrameSkip`** → [mẹo huấn luyện] → [`RandomNoopStart`] → **`ScalarizeReward`** → **`GrayResize`** → `FrameStackObservation(4)` → `RecordEpisodeStatistics` → [`NormalizeReward`]

Các khối in đậm là phần nhóm tự viết; các khối trong ngoặc vuông chỉ bật khi huấn luyện (`eval_mode=False`).

### 1.1. Môi trường và tiền xử lý (`wrappers.py`)

<!-- Người 1 rà soát -->

- **`FrameSkip(skip=4)`.** Một quyết định của tác tử được lặp tối đa 4 khung NES; phần thưởng véc-tơ được cộng dồn dạng `float32`, và vòng lặp dừng ngay khi `terminated` hoặc `truncated` bật để không bước tiếp vào lượt đã kết thúc. Quan sát trả về là max theo từng pixel của hai khung cuối, vì NES làm nhấp nháy sprite xen kẽ giữa các khung; nếu lượt kết thúc ngay ở khung đầu thì dùng ảnh của khung đó. Nhóm phải sao chép ảnh trước lần `step` kế tiếp vì trình giả lập có thể ghi đè bộ đệm ảnh.
- **`GrayResize(size=84)`.** Đổi ảnh RGB 240×256 thành ảnh xám bằng `cv2.COLOR_RGB2GRAY` (độ sáng có trọng số, giữ tương phản giữa Mario và nền trời tốt hơn trung bình ba kênh), rồi thu nhỏ về 84×84 bằng `INTER_AREA`. `observation_space` được khai báo lại là `Box(0, 255, (84, 84), uint8)`. Sau đó `FrameStackObservation` ghép 4 ảnh liên tiếp thành quan sát `(4, 84, 84)` để mạng suy ra được vận tốc và hướng nhảy.
- **`ScalarizeReward(weights)`.** Lấy tích vô hướng giữa trọng số và véc-tơ phần thưởng `[x_pos, time, death, coin, enemy]`, giữ bản sao véc-tơ trong `info["vector_reward"]` để chẩn đoán. Nhóm dùng trọng số `[1,0; 1,0; 2,0; 0,05; 0,05]`: tiến sang phải và sống sót là chính, phạt chết gấp đôi, còn xu và hạ địch chỉ có trọng số nhỏ để tác tử không bị phân tâm.
- **Lựa chọn khác.** Tập hành động `simple` (7 tổ hợp nút); 0–30 bước NOOP ngẫu nhiên đầu mỗi lượt khi huấn luyện (`noop_max: 30`), cùng ý tưởng với giao thức chấm; `NormalizeReward` chỉ dùng khi huấn luyện, nên lợi tức trong nhật ký và khi đánh giá là lợi tức thô. Nhóm viết thêm wrapper `NoProgressTruncation` (cắt lượt bằng `truncated=True` khi Mario không tiến quá 2 pixel trong N bước tác tử), nhưng **để tắt** (`max_no_progress_steps: 0`) ở cả ba lần chạy được báo cáo vì 1-1 và 1-2 đã vượt mà không cần.

### 1.2. Mạng actor–critic (`model.py`)

Mạng dùng thân CNN chung kiểu "Nature CNN": `Conv(4→32, 8×8, bước 4)` → `Conv(32→64, 4×4, bước 2)` → `Conv(64→64, 3×3, bước 1)` → `Linear(3136→512)`, tất cả có ReLU; sau đó là hai đầu tuyến tính: đầu chính sách 512→7 logits và đầu giá trị 512→1. Tổng cộng 1.688.232 tham số (6,44 MiB ở FP32), 99,76% nằm ở thân chung. `forward` nhận ảnh `uint8` và chỉ chia cho 255 bên trong mạng, nên bộ đệm đoạn thu `(4096, 4, 84, 84)` được giữ ở dạng `uint8` (110,25 MiB thay vì 441,00 MiB nếu là `float32`).

Mọi lớp được khởi tạo trực giao, bias bằng 0. Thân dùng gain √2 để bù phần phương sai bị ReLU cắt mất. Đầu chính sách dùng gain 0,01 nên logits ban đầu gần bằng 0 và chính sách gần đều: entropy ban đầu đo được là 1,939, sát giá trị cực đại ln 7 ≈ 1,946 (dòng đầu của `progress.csv`). Đầu giá trị dùng gain 1,0 vì là đầu hồi quy tuyến tính. Đầu ra `value` được `squeeze(-1)` thành shape `(B,)`, đúng với giao diện mà `ppo.py` và `train.py` cần; `act(obs)` bọc `@torch.no_grad()` và trả về các tensor trên CPU.

### 1.3. GAE và PPO (`ppo.py`)

<!-- Người 3 rà soát -->

- **`compute_gae`.** Duyệt lùi trên đoạn thu `(T, N)`. Sai số TD là δ_t = r_t + γ(1 − term_t)·V_next − V(s_t), trong đó V_next là `final_values[t]` nếu lượt **bị cắt** sau bước t, là `last_value` ở bước cuối của đoạn, và là V(s_{t+1}) trong các trường hợp còn lại. Truy hồi là A_t = δ_t + γλ(1 − term_t)(1 − trunc_t)·A_{t+1}. Như vậy, lượt **kết thúc thật** (chết, chạm cờ) không cộng giá trị tương lai; lượt **bị cắt** vẫn bootstrap từ giá trị của quan sát cuối của chính nó; và trong cả hai trường hợp, chuỗi lợi thế bị ngắt vì bước kế tiếp trong bộ đệm đã thuộc lượt mới. Mục tiêu của critic là returns = A + V.
- **Mục tiêu cắt.** `clipped_policy_loss` = −mean(min(r·A, clip(r, 1−ε, 1+ε)·A)) với ε = 0,2. Lợi thế được chuẩn hóa trên từng mini-batch, (A − mean)/(std + 1e-8), với `std` tổng thể (`unbiased=False`).
- **Mất mát critic.** `value_loss` = mean((V − R)²), không có hệ số 1/2; biến thể cắt giá trị có cài nhưng không bật (`clip_vloss: false`).
- **Mất mát tổng** = L_policy + 0,25·L_value − 0,01·H. Hai đại lượng chẩn đoán: `approx_kl` = mean((r − 1) − log r) (ước lượng k3, luôn không âm) và `clipfrac` = tỉ lệ mẫu có |r − 1| > ε.
- **`ppo_update`.** 4 epoch; mỗi epoch xáo ngẫu nhiên 4096 mẫu (16 môi trường × 256 bước) rồi chia thành 8 mini-batch 512 mẫu, tức 32 bước gradient mỗi lần cập nhật. Chuẩn gradient bị cắt ở 0,5; Adam với eps = 1e-5. Tốc độ học giảm tuyến tính từ 2,5·10⁻⁴ về 0 theo số bước tác tử (`anneal_lr`). Có hỗ trợ dừng sớm theo `target_kl` nhưng không bật.

### 1.4. Tích hợp và lỗi đã gặp (`train.py`)

Môi trường vector dùng `AutoresetMode.SAME_STEP`: khi một lượt kết thúc, `next_obs` đã là quan sát đầu lượt mới, nên với các lượt **bị cắt** vòng thu lấy `info["final_obs"]`, tính V(final_obs) và ghi vào `final_values` để GAE bootstrap đúng chỗ. Cờ `truncated` được ghi là `trunc ∧ ¬term` để một bước không bao giờ được tính là vừa kết thúc vừa bị cắt.

Hai lỗi thực tế nhóm đã sửa:

1. **Học chuyển giao với `resume=`.** Khi chuyển sang 1-2 bằng `resume=<checkpoint 1-1>`, `train.py` khôi phục cả `global_step` của màn nguồn (≈5 triệu bước). Vì vòng lặp chạy `while global_step < total_steps` và tốc độ học được tính theo `linear_schedule(lr, global_step, total_steps)`, lần chạy 1-2 hoặc **dừng ngay**, hoặc chạy với tốc độ học gần 0. Nhóm thêm tùy chọn `init_from=` (chỉ nạp trọng số mạng, tạo optimizer mới, đếm bước từ 0) và bài kiểm tra `test_init_from_transfers_weights_and_restarts_step_count` trong `tests/test_nhom_pipeline.py`. Bài kiểm tra xác nhận ba điều: lần chạy đủ số bước, tốc độ học bắt đầu lại từ 2,5·10⁻⁴, và checkpoint ở bước 0 giữ nguyên trọng số nguồn.
2. **Đa tiến trình trên Windows.** `AsyncVectorEnv(context="forkserver")` không có trên Windows; nhóm bổ sung phương án dự phòng `"spawn"` để chạy được bài kiểm tra pipeline trên máy cá nhân.

**Bảng 1. Kết quả `pytest`.**

| Tệp | Nội dung | Nguồn | Đạt / tổng |
|---|---|---|---:|
| `test_wrappers.py` | `FrameSkip`, `GrayResize`, `ScalarizeReward`, cắt lượt khi kẹt | đề (7) + nhóm (4) | 11 / 11 |
| `test_model.py` | `ActorCritic.forward` / `act` | đề | 5 / 5 |
| `test_gae.py` | `compute_gae` | đề | 8 / 8 |
| `test_ppo.py` | mất mát cắt, value loss, approxKL/clipfrac, `ppo_update` | đề | 10 / 10 |
| `test_pipeline.py` | `make_env`, huấn luyện tí hon, `evaluate` | đề | 5 / 5 |
| `test_nhom_wrappers.py` | kiểm thử bổ sung wrappers | nhóm | 8 / 8 |
| `test_nhom_ppo.py` | kiểm thử bổ sung PPO/GAE | nhóm | 11 / 11 |
| `test_nhom_pipeline.py` | resume, `init_from`, evaluate tái lập | nhóm | 10 / 10 |
| `test_nhom_maze.py` | `MazeLoopPenalty`, `MazeCorridorGuide` (mê cung 4-4) | nhóm | 22 / 22 |
| **Tổng** | | | **90 / 90** |

Chạy `pytest -v` trên Windows 11, Python 3.11.18, PyTorch 2.6.0+cu124, khoảng 38,4 giây (chi tiết: `results/bao_cao_so_lieu/pytest.md`). Các tệp đi kèm khung dự án có 35 bài, đạt 35/35.

Bộ kiểm tra gồm các tệp công khai `test_wrappers.py`, `test_model.py`, `test_gae.py`, `test_ppo.py`, `test_pipeline.py` và bốn tệp nhóm tự viết thêm: `test_nhom_wrappers.py`, `test_nhom_ppo.py`, `test_nhom_pipeline.py`, `test_nhom_maze.py`.

---

## 2. Thiết lập huấn luyện

Các lần chạy 1-1, 1-2, 5-1 và thí nghiệm γ dùng **chung một bộ siêu tham số thuật toán**, chỉ khác có kiểm soát ở màn, γ, số môi trường và cách khởi tạo; riêng màn lâu đài mê cung 4-4 điều chỉnh tầm nhìn γ = 0,97, `lr` = 1,5·10⁻⁴, `ent_coef` = 0,005, bật `target_kl` = 0,02 và định hình phần thưởng hành lang mê cung chỉ trong huấn luyện (Bảng 2). Cấu hình đầy đủ nằm trong `runs/<màn>/<run>/config.yaml`.

**Bảng 2. Cấu hình cuối cùng.**

| Tham số | 1-1 (`runs/1-1/run1`) | 1-2 (`runs/1-2/transfer`) | Thí nghiệm γ (`runs/1-1/gamma099`) | 5-1 (`runs/5-1/transfer`) | 4-4 (`runs/4-4/v3_guide_from_1_1`) |
|---|---|---|---|---|---|
| Khởi tạo | ngẫu nhiên | `init_from` = ckpt 1-1 (5M) | ngẫu nhiên | `init_from` = ckpt 1-1 (5M) | `init_from` = ckpt 1-1 (5M) |
| Seed huấn luyện | 1 | 1 | 1 | 1 | 1 |
| Số môi trường N × độ dài đoạn T | 16 × 256 = 4096 | **8** × 256 = 2048 | 16 × 256 = 4096 | **8** × 256 = 2048 | 16 × 256 = 4096 |
| Mini-batch × epoch | 8 × 4 (512 mẫu/MB) | 8 × 4 (256 mẫu/MB) | 8 × 4 | 8 × 4 (256 mẫu/MB) | 8 × 4 (512 mẫu/MB) |
| γ / λ | 0,9 / 0,95 | 0,9 / 0,95 | **0,99** / 0,95 | 0,9 / 0,95 | **0,97** / 0,95 |
| Tốc độ học (`anneal_lr`) | 2,5·10⁻⁴ → 0 | như 1-1 | như 1-1 (lịch 5M) | như 1-1 | **1,5·10⁻⁴** → 0 (lịch 8M) |
| ε / `vf_coef` / `ent_coef` / `target_kl` | 0,2 / 0,25 / 0,01 / tắt | như 1-1 | như 1-1 | như 1-1 | 0,2 / 0,25 / **0,005** / **0,02** |
| Cắt chuẩn gradient / chuẩn hóa lợi thế | 0,5 / có | như 1-1 | như 1-1 | như 1-1 | 0,5 / có |
| Môi trường (chỉ thêm khi train) | `simple` (7), skip 4, stack 4, 84×84, NOOP 0–30, norm reward | như 1-1 | như 1-1 | như 1-1, **cắt kẹt 200 bước** | như 1-1, **cắt kẹt 250 bước**, `maze_loop_penalty=15`, `maze_guide_bonus=25` |
| Tổng số bước thực chạy | 5.001.216 | 4.001.792 | 2.002.944 (dừng sớm) | 4.001.792 | 4.132.864 (dừng sớm; nộp mốc 4,00M) |

**Bảng 3. Phần cứng, thời gian và tốc độ.**

| Lần chạy | Nền tảng | Số môi trường | SPS trung bình | Thời gian |
|---|---|---|---|---|
| 1-1 run1 | Laptop Windows 11 (i7-13650HX 14c/20t, RAM 23,8 GB, RTX 4060 8 GB) | 16 | 773,5 | ≈ 1 giờ 48 phút cho 5 triệu bước |
| 1-2 transfer | Kaggle (4 vCPU + GPU T4) | 8 | 120,4 | ≈ 9 giờ 14 phút cho 4 triệu bước |
| γ = 0,99 | Kaggle (4 vCPU + GPU T4) | 16 | 125,1 | ≈ 4 giờ 27 phút cho 2 triệu bước |
| 5-1 transfer | Kaggle (4 vCPU) | 8 | 112,5 | ≈ 9 giờ 53 phút cho 4 triệu bước |
| 4-4 v3_guide | Laptop Windows 11 (i7-13650HX 14c/20t, RAM 23,8 GB, RTX 4060 8 GB) | 16 | 309,9\* | ≈ 3 giờ 42 phút cho 4,13 triệu bước |

SPS trung bình = tổng số bước / tổng thời gian vòng lặp (giá trị `sps` ở dòng cuối `progress.csv`, đã gồm thời gian đánh giá định kỳ và ghi video); thời gian là ước tính từ hai đại lượng này. *\*Run 4-4 có SPS tích lũy thấp hơn 1-1 trên cùng máy chủ yếu vì chạy đánh giá định kỳ gấp 4 lần tần suất (`eval_episodes=10` mỗi 250k bước thay vì `5` mỗi 500k bước) kèm quay video 16 lần; SPS tức thời trung vị đạt 409,1.* Chi tiết: `results/bao_cao_so_lieu/thiet_lap_huan_luyen.md`.

Trình giả lập NES chạy đơn luồng trên CPU nên tốc độ phụ thuộc chủ yếu vào số lõi CPU, không phụ thuộc GPU (suy luận 256 khung trên RTX 4060 chỉ mất ~1,33 ms). Đây là lý do Laptop 14 nhân (`773,5 SPS` trên 1-1) nhanh gấp ~6,2 lần lần chạy 1-2 và 5-1 trên Kaggle 4 vCPU (`112–125 SPS`), đồng thời trên Kaggle phải giảm xuống 8 môi trường để tránh tranh chấp CPU. Lưu ý: khi N = 8, mỗi lần cập nhật chỉ có 2048 mẫu, nên số lần cập nhật cho mỗi triệu bước tăng gấp đôi (1954 lần cập nhật cho 4 triệu bước so với 1221 lần cho 5 triệu bước ở 1-1).

---

## 3. Đường cong học

Mọi đại lượng lấy từ `progress.csv`: `ep_return`, `x_pos` và `flag_rate` là trung bình của 100 lượt huấn luyện gần nhất (có NOOP ngẫu nhiên và lấy mẫu từ chính sách); các điểm hình thoi là 5 lượt đánh giá ở mỗi checkpoint (`evals.csv`). Đường đậm là trung bình trượt 15 lần cập nhật.

### 3.1. Màn 1-1

![Hình 1. Đường cong học màn 1-1](../../results/man_1_1/learning_curves_6_panel.png)

*Hình 1. Đường cong học màn 1-1 (5 triệu bước, 16 môi trường).*

**Lợi tức, vị trí x, tỉ lệ chạm cờ (a–c).** Tác tử học rất nhanh trong 1 triệu bước đầu: `x_pos` tăng từ 509 lên 2848 và lợi tức từ 13 lên 92. Trong huấn luyện, `flag_rate` vượt 0,5 tại bước 0,72 triệu, vượt 0,8 tại 0,84 triệu và vượt 0,9 tại 1,08 triệu; lần đánh giá định kỳ đầu tiên đạt 5/5 là ở bước 1,5 triệu. Quanh mốc 3 triệu bước có một đợt suy giảm (`flag_rate` khi huấn luyện xuống 0,75, đánh giá định kỳ còn 2/5) rồi hồi phục; khi tốc độ học giảm dần về 0, chính sách ổn định ở mức 0,95 vào cuối lần chạy. Điều này cho thấy nên giữ checkpoint ở nhiều mốc, không chỉ mốc cuối.

**Entropy, approxKL, tỉ lệ cắt (d–f).** Entropy bắt đầu ở 1,939 ≈ ln 7, giảm nhanh về khoảng 0,6 sau 1 triệu bước và giữ quanh 0,56–0,67 đến cuối, tức chính sách vẫn còn ngẫu nhiên, không sụp về một hành động. `approx_kl` có trung bình 0,0062 và cực đại 0,040, chưa lần nào vượt ngưỡng cảnh báo 0,05; `clipfrac` đạt đỉnh khoảng 0,17 quanh bước 0,9 triệu, đúng giai đoạn chính sách thay đổi nhiều nhất. Từ bước 2 triệu, cả `approx_kl` và `clipfrac` giảm đều về 0, chủ yếu do tốc độ học giảm tuyến tính chứ không phải do chính sách đã hội tụ hoàn toàn.

### 3.2. Màn 1-2 (học chuyển giao từ 1-1)

![Hình 2. Đường cong học màn 1-2](../../results/man_1_2/learning_curves_6_panel.png)

*Hình 2. Đường cong học màn 1-2 (4 triệu bước, 8 môi trường, khởi tạo bằng `init_from` từ checkpoint 1-1).*

**Giai đoạn kẹt rồi bứt phá (a–c).** Trong khoảng 1,15 triệu bước đầu, tác tử chỉ đi được tới `x_pos` ≈ 860–980, lợi tức đứng ở khoảng 18–20 và `flag_rate` bằng 0; cả hai lần đánh giá định kỳ ở bước 0,5 triệu và 1 triệu đều dừng quanh x ≈ 958–978. Sau đó lợi tức nhảy vọt và `flag_rate` khi huấn luyện vượt 0,5 tại 1,81 triệu bước, vượt 0,8 tại 2,19 triệu và vượt 0,9 tại 2,65 triệu; đánh giá định kỳ đạt 5/5 từ bước 2,5 triệu.

**Entropy, approxKL, tỉ lệ cắt (d–f).** Mạng nhận từ 1-1 một chính sách gần tất định (entropy ban đầu 0,62). Trên màn mới, entropy **tăng trở lại** lên khoảng 1,5–1,7 trong 0,3 triệu bước đầu: các lợi thế âm làm giảm xác suất của những hành động quen ở 1-1, và tác tử khám phá lại. Entropy chỉ giảm xuống sau khi tác tử vượt được chỗ kẹt, và kết thúc ở 0,24, thấp hơn nhiều so với 1-1. `clipfrac` lúc đầu cao (khoảng 0,2–0,34) và `approx_kl` có một đỉnh nhọn 0,25 tại bước 0,81 triệu (chỉ 0,3% số lần cập nhật vượt 0,05). Đây là dấu hiệu các bước cập nhật lớn khi chính sách cũ không còn phù hợp; với mini-batch nhỏ hơn (256 mẫu) thì nhiễu cũng lớn hơn.

> [CHÈN (tùy chọn, nếu còn chỗ): một câu so sánh với huấn luyện 1-2 từ đầu, nguồn: chưa có lần chạy đối chứng]. Hiện nhóm **không có** lần chạy 1-2 từ đầu, nên báo cáo không khẳng định học chuyển giao giúp tiết kiệm bao nhiêu bước.

### 3.3. Màn 5-1, ngoài danh sách (học chuyển giao từ 1-1)

![Hình 2b. Đường cong học 5-1](../../results/man_5_1/learning_curves_6_panel.png)

*Hình 2b. Đường cong học trên 5-1 (4 triệu bước, khởi tạo từ checkpoint 1-1).*

Màn 5-1 là màn trên mặt đất có nền trời và chướng ngại giống 1-1, nên nhóm chọn nó cho phần điểm thưởng và khởi tạo từ checkpoint 1-1 bằng `init_from`. Khác với 1-2, lần chạy này bật mẹo **cắt lượt khi Mario không tiến sang phải trong 200 bước** (`NoProgressTruncation`, chỉ dùng khi huấn luyện, Mục 3.4 của đề) để không tốn thời gian mô phỏng cho các lượt bị kẹt. Tác tử tiến nhanh lúc đầu (x trung bình khoảng 2060 sau 0,5 triệu bước), rồi chững lại quanh x ≈ 2000 đến khoảng 1 triệu bước. Sau đó `flag_rate` khi huấn luyện lần đầu đạt 0,5 / 0,8 / 0,9 tại 1,31 / 1,92 / 2,36 triệu bước và kết thúc ở 0,96. Khác với 1-2, entropy chỉ tăng nhẹ (từ 0,78 lên tối đa khoảng 0,99) rồi giảm về khoảng 0,53: chính sách từ 1-1 phù hợp với 5-1 hơn nên không phải khám phá lại nhiều. Không có cảnh báo nào trong báo cáo chẩn đoán (`results/man_5_1/diagnostics_report.txt`).

### 3.4. Màn 4-4, lâu đài mê cung ngoài danh sách (học chuyển giao từ 1-1 + định hình mê cung)

![Hình 2c. Đường cong học 4-4](../../results/man_4_4/learning_curves_6_panel.png)

*Hình 2c. Đường cong học trên 4-4 (4,13 triệu bước, 16 môi trường, `init_from` từ checkpoint 1-1, γ = 0,97, `target_kl` = 0,02).*

Màn 4-4 là lâu đài mê cung hai cổng vòng lặp (cây rìu về đích ở x ≈ 2762–2780): nếu chọn sai tầng hành lang, game lùi tọa độ x về trước và lặp vô hạn; riêng Cổng 2 buộc Mario phải đi ngược sang trái ở tầng giữa để rơi qua hố xuống tầng đúng. Nhóm thiết kế hai wrapper chỉ bật lúc huấn luyện (`MazeLoopPenalty` phạt −15 khi bị vòng ngược và `MazeCorridorGuide` thưởng dựa trên hàm thế `bonus = 25` không thể "cày điểm", kiểm chứng 22/22 test trong `tests/test_nhom_maze.py`) và giữ hoàn toàn môi trường gốc khi đánh giá (`eval_mode=True`). Tác tử vượt Cổng 1 ngay ở 250 nghìn bước, sau đó dừng ở "bức tường" x ≈ 1556 trong đoạn 1,0–2,75 triệu bước để học động tác vòng sang trái tại Cổng 2, rồi bứt phá mạnh: `flag_rate` trong huấn luyện vượt 0,5 / 0,8 / 0,9 lần lượt tại 3,13 / 3,27 / 3,31 triệu bước và đạt 10/10 ở hai mốc đánh giá định kỳ liên tiếp (3,75 và 4,00 triệu bước). Nhờ `target_kl = 0,02` và `lr = 1,5·10⁻⁴`, `approx_kl` trung bình chỉ 0,0079 (cực đại 0,0382, 0% vượt 0,05) và không có cảnh báo đỏ nào (`results/man_4_4/diagnostics_report.txt`).

### 3.5. Kết quả theo giao thức chấm

**Bảng 4. Đánh giá theo Mục 4 của đề (20 lượt, seed 2026, `--max-steps` 3000).**

| Màn | Checkpoint | `flag_rate` | x trung bình | Lượt thất bại (x cuối) | Chạy lại trên máy khác |
|---|---|---|---|---|---|
| 1-1 | `runs/1-1/run1/.../step_005001216.pt` | **0,95** (19/20) | 3093,75 | lượt 20: x = 1816 | 1,00 (20/20) |
| 1-2 | `runs/1-2/transfer/.../step_004001792.pt` | **0,95** (19/20) | 3130,45 | lượt 3: x = 2550 | 0,95 (cùng lượt thất bại) |
| 5-1 (điểm thưởng) | `runs/5-1/transfer/.../step_004001792.pt` | **0,90** (18/20) | 3104,70 | lượt 5: x = 2914; lượt 20: x = 1994 | 0,90 (trùng từng lượt) |
| 4-4 (điểm thưởng, mê cung) | `runs/4-4/v3_guide_from_1_1/.../step_004001792.pt` | **0,95** (19/20) | 2769,35 | lượt 8: x = 2673 (sát Bowser) | — (mốc 3,75M cũng đạt 0,95) |

Nguồn: `results/man_1_1/ket-qua-1-1.json`, `ket-qua-1-1-recheck.json`, `results/man_1_2/ket-qua-1-2.json`, `ket-qua-1-2-recheck.json`, `results/man_5_1/ket-qua-5-1.json`, `ket-qua-5-1-recheck.json`, `results/man_4_4/ket-qua-4-4.json`. Cả bốn màn đều vượt xa ngưỡng 0,8 (màn 4-4 chạm rìu tại x ≈ 2762–2780). Kết quả 1-1 khác nhau giữa hai máy (0,95 trên Laptop Windows 11, Python 3.11.18, PyTorch 2.6.0+cu124 so với 1,00 trên máy recheck Windows 11, Python 3.11.9, PyTorch 2.15.0+cpu — xem `results/bao_cao_so_lieu/kiem_tra_tai_lap.md`) dù cùng seed: `evaluate.py` lấy mẫu hành động ngẫu nhiên từ chính sách, và sai khác số thực rất nhỏ giữa phần cứng hoặc thư viện có thể đổi một hành động được lấy mẫu, làm cả quỹ đạo phía sau tách ra. Số lượt chạm cờ vì thế có thể lệch ±1 lượt giữa các máy.

---

## 4. Thí nghiệm so sánh: γ = 0,9 so với γ = 0,99

<!-- Người 3 rà soát -->

**Giả thuyết.** γ quyết định tầm nhìn hiệu dụng của tác tử, khoảng 1/(1 − γ): 10 bước tác tử với γ = 0,9 so với 100 bước với γ = 0,99. Với γ lớn, mục tiêu của critic là tổng của nhiều phần thưởng tương lai hơn, nên phương sai của mục tiêu giá trị và của lợi thế lớn hơn, và critic cần lâu hơn để học. Ở Mario, phần thưởng dày (mỗi bước tiến sang phải đều được thưởng), nên tầm nhìn ngắn đã đủ để chọn hành động tốt. Nhóm dự đoán γ = 0,99 sẽ **hội tụ chậm hơn**, nhưng không tốt hơn rõ rệt trên 1-1.

**Thiết lập.** Hai lần chạy trên màn 1-1, cùng seed huấn luyện 1, cùng mọi siêu tham số và cùng lịch tốc độ học (cả hai đặt `total_steps` = 5 triệu, nên trên đoạn 0–2 triệu bước tốc độ học trùng nhau; điều này đã được kiểm tra trong `progress.csv`). Chỉ có `algo.gamma` khác nhau. Lần chạy γ = 0,9 là `runs/1-1/run1`; lần chạy γ = 0,99 (`runs/1-1/gamma099`) dừng ở 2 triệu bước do giới hạn thời gian. Lưu ý rằng trong `make_env`, γ cũng được truyền vào `NormalizeReward`, nên thang chuẩn hóa phần thưởng cũng đổi theo γ; đây là một phần của "lựa chọn γ" trong mã khởi đầu.

![Hình 3. So sánh γ](../../results/thi_nghiem_gamma/07_gamma_compare.png)

*Hình 3. γ = 0,9 (liền) so với γ = 0,99 (đứt) trên 1-1, đoạn 0–2 triệu bước: `x_pos`, `flag_rate` khi huấn luyện và entropy.*

**Bảng 5. Số bước đầu tiên đạt ngưỡng `flag_rate` (trung bình 100 lượt huấn luyện) và giá trị tại các mốc.**

| | γ = 0,9 | γ = 0,99 |
|---|---|---|
| `flag_rate` ≥ 0,5 / 0,8 / 0,9 | 0,72 tr / 0,84 tr / 1,08 tr | 0,85 tr / 1,06 tr / 1,34 tr |
| Tại 1 triệu bước: x / flag / entropy | 2848 / 0,77 / 0,63 | 2803 / 0,67 / 0,92 |
| Tại 2 triệu bước: x / flag / entropy | 3031 / 0,90 / 0,65 | 3002 / 0,89 / 0,83 |
| Đánh giá định kỳ 5 lượt (0,5 / 1 / 1,5 / 2 triệu) | 0,2 / 0,8 / 1,0 / 1,0 | 0,4 / 1,0 / 1,0 / 1,0 |
| Giao thức seed 2026, 20 lượt, checkpoint 2 triệu bước | **không có** (chỉ giữ checkpoint cuối) | 0,70 (x trung bình 2778,55) |

![Hình 4](../../results/thi_nghiem_gamma/09_gamma_losses.png)

*Hình 4. Động học tối ưu của hai giá trị γ trên đoạn 0–2 triệu bước: value loss, policy loss, approxKL và tỉ lệ cắt.*

Cả hai lần chạy đều tối ưu ổn định: approxKL luôn dưới khoảng 0,013 và tỉ lệ cắt nằm trong 0,05–0,13. Vì vậy khác biệt giữa hai giá trị γ nằm ở **tốc độ học**, không phải ở độ ổn định của PPO. Với γ = 0,99, approxKL thấp hơn trong đoạn 0,5–1,5 triệu bước (tỉ lệ 0,84–0,91 so với γ = 0,9): mỗi lần cập nhật làm chính sách thay đổi ít hơn, khớp với entropy cao hơn ở Hình 3. Value loss chỉ so sánh được một cách tương đối, vì `NormalizeReward` chuẩn hóa phần thưởng theo chính γ của lần chạy, nên thang đo của mục tiêu giá trị không giữ nguyên tỉ lệ 1/(1 − γ). Số liệu chi tiết: `results/thi_nghiem_gamma/loss_summary.md`.

**Kết quả.** Với γ = 0,99, tác tử đạt các ngưỡng 0,5, 0,8 và 0,9 chậm hơn lần lượt khoảng 130, 220 và 260 nghìn bước (chậm hơn khoảng 18–25%). Đường `x_pos` của γ = 0,99 cũng thấp hơn trong đoạn 0,3–0,9 triệu bước. Entropy giảm chậm hơn hẳn (0,92 so với 0,63 tại 1 triệu bước) và vẫn cao hơn tại 2 triệu bước. Điều này phù hợp với giả thuyết: lợi thế nhiễu hơn cho tín hiệu yếu hơn, nên chính sách ít bị đẩy về phía tất định. Tuy vậy, từ khoảng 1,5 triệu bước, hai đường gần như trùng nhau. Đánh giá định kỳ 5 lượt thậm chí nhỉnh hơn ở phía γ = 0,99, nhưng với 5 lượt thì một lượt đã tương đương 0,2, nên chênh lệch này nằm trong mức nhiễu. Checkpoint γ = 0,99 tại 2 triệu bước đạt 0,70 theo giao thức chấm, dưới ngưỡng 0,8; các lượt thất bại dừng ở x = 898 (hai lần), 1958, 2024, 2766 và 2773.

**Kết luận và giới hạn.** Trên 1-1, γ = 0,9 hội tụ nhanh hơn ở giai đoạn đầu và không thua kém ở 2 triệu bước, nên nhóm giữ γ = 0,9 cho cả hai màn. Kết luận này có ba giới hạn: (i) chỉ có **một seed** cho mỗi cấu hình, nên chênh lệch vài trăm nghìn bước có thể một phần do ngẫu nhiên; (ii) không có số liệu theo giao thức chấm của γ = 0,9 tại đúng 2 triệu bước để so với con số 0,70, vì lần chạy run1 chỉ giữ checkpoint cuối; (iii) hai lần chạy dùng phần cứng khác nhau (Laptop cá nhân Windows 11 và Kaggle Linux), nên không trùng nhau từng bit dù cùng seed. Nếu có thêm thời gian, nhóm sẽ chạy thêm seed 2 cho mỗi cấu hình và giữ checkpoint ở mọi mốc 0,5 triệu bước.

---

## 5. Phân tích thất bại

<!-- Người 1 rà soát -->

![Hình 5](../../results/phan_tich_that_bai/08_failure_analysis.png)

*Hình 5. Trái: vị trí x cuối lượt của các lượt đánh giá định kỳ (5 lượt mỗi 0,5 triệu bước) trong quá trình huấn luyện. Phải: vị trí thất bại của mô hình cuối trong 100 lượt đánh giá thêm (seed 7, cùng giao thức với `evaluate.py`).*

Để có đủ số lượt thất bại mà thống kê, nhóm chạy thêm 100 lượt cho mỗi màn bằng `scripts/failure_analysis.py`. Script này dùng lại môi trường và mô hình của `evaluate.py`, đồng thời ghi thêm nguyên nhân kết thúc của từng lượt. Kết quả: **1-1 đạt 0,97 (3 thất bại), 1-2 đạt 0,92 (8 thất bại)**, khoảng tin cậy 95% lần lượt khoảng ±0,03 và ±0,05.

- **1-1:** cả 3 lượt thua đều chết ở x ≈ 1790–1816 sau khoảng 160 bước. Đây cũng là chỗ các lượt đánh giá định kỳ thất bại ở mốc 3 và 4,5 triệu bước. Khung hình ngay trước khi thua cho thấy Goomba bên dưới dãy khối "?", nên **có thể** Mario va chạm với Goomba.
- **1-2:** 7 lượt chết, rải ở x ≈ 678, 1199, 1647, 1744, 2155 và 2674. Không lượt nào rơi xuống hố, vì tọa độ y lúc kết thúc vẫn ở mặt đất hoặc trên bậc thang. Khung hình gợi ý nguyên nhân **có thể** là Goomba và cây ăn thịt trong ống (quanh x ≈ 1647 và 1744). Lượt còn lại hết giờ: Mario kẹt cạnh một ống cao ở x ≈ 2674 khoảng 1.700 bước. Cùng vùng này (x ≈ 2470–2674) từng là "bức tường" thứ hai khi huấn luyện, và lượt thua duy nhất ở giao thức chấm (x = 2550) cũng nằm ở đây.

Môi trường không báo kẻ địch nào gây ra cái chết, nên các nguyên nhân trên được suy ra từ vị trí, số bước và một khung hình (lưu trong `results/phan_tich_that_bai/khung_hinh/`).

**Số liệu hiện có.** Từ các lần đánh giá định kỳ và đánh giá theo giao thức chấm, các lượt thất bại tập trung thành vài cụm vị trí lặp lại, chứ không rải đều trên màn:

| Nguồn | Vị trí x cuối của các lượt thất bại |
|---|---|
| 1-1, đánh giá định kỳ (`runs/1-1/run1/evals.csv`) | 1951, 1953, 1953, 2473 (0,5 tr); 1427 (1 tr); 2469, 1823, 1822 (3 tr); 1792 (4,5 tr) |
| 1-1, giao thức chấm | 1816 (1/20) |
| 1-2, đánh giá định kỳ (`runs/1-2/transfer/evals.csv`) | 958–978 (mọi lượt ở 0,5 tr và 1 tr); 2550, 2558, 2674 (1,5 tr); 944, 2470 (2 tr); 2674 (3,5 tr) |
| 1-2, giao thức chấm | 2550 (1/20; lượt này thất bại ở cả hai máy) |
| 1-1 γ = 0,99, 2 triệu bước, giao thức chấm | 898, 898, 1958, 2024, 2766, 2773 |

**Vì sao.** Ở 1-1, chính sách cuối hầu như chỉ còn thất bại ở vùng x ≈ 1790–1950, cùng một vùng đã gây khó từ giai đoạn đầu và quay lại trong đợt suy giảm quanh 3 triệu bước. Ở 1-2, vị trí x ≈ 960–980 là một "bức tường" thật sự: suốt hơn 1 triệu bước đầu, mọi lượt đánh giá đều dừng ở đó. Theo nhóm, nguyên nhân là chính sách chuyển giao từ 1-1 gần tất định và mang theo thói quen của màn trên mặt đất, trong khi đoạn này của 1-2 cần một chuỗi hành động khác, nên tác tử phải mất nhiều bước để entropy tăng lại và khám phá ra cách vượt (Mục 3.2). Ở cả hai màn, chính sách được đánh giá bằng **lấy mẫu ngẫu nhiên**, nên một lượt hiếm hoi chọn sai hành động ở đúng chỗ nguy hiểm vẫn đủ để thua. Đây là nguồn gốc của 1/20 lượt thất bại còn lại.

**Nhóm đã thử gì.** (i) NOOP ngẫu nhiên 0–30 bước khi huấn luyện để chính sách không học thuộc một nhịp thời gian; (ii) học chuyển giao cho 1-2 bằng `init_from` sau khi sửa lỗi `resume=`; (iii) chạy đủ lịch tốc độ học để chính sách ổn định lại sau đợt suy giảm ở 1-1; (iv) cắt lượt khi Mario không tiến trong 200 bước (`NoProgressTruncation`): không bật ở 1-1 và 1-2, bật ở 5-1 để giảm thời gian mô phỏng lãng phí cho các lượt bị kẹt. `> [CHÈN: nếu nhóm đã thử thêm cách khác (đổi trọng số, bật cắt lượt, ...) thì ghi ở đây, nguồn: nhóm xác nhận]`

---

## 6. Phân công

Nhóm chia việc theo bốn vai trò trong `Phan_Cong_Nhiem_Vu/`. Phần đóng góp thực tế và tỉ lệ phần trăm cần cả nhóm xác nhận.

| Thành viên | Vai trò | Phạm vi mã và kiểm thử | Báo cáo / trình bày | Đóng góp thực tế | Tỉ lệ |
|---|---|---|---|---|---|
| Người 1: `> [CHÈN: họ tên]` | Môi trường và tiền xử lý | `wrappers.py` (`FrameSkip`, `GrayResize`, `ScalarizeReward`, `NoProgressTruncation`), `test_wrappers.py`, `test_nhom_wrappers.py` | Mục 1.1, Mục 5; slide 1–3 | `> [CHÈN]` | `> [CHÈN]` |
| Người 2: `> [CHÈN: họ tên]` | Kiến trúc mạng actor–critic | `model.py`, `test_model.py`; đo tham số/RAM/tốc độ; huấn luyện & đánh giá 1-1, 4-4; script & biểu đồ 300 DPI (`plot_nguoi2_*.py`) | Mục 1.2, Mục 2, Mục 3.4; slide 4–5 | Cài hoàn chỉnh `ActorCritic` (5/5 test), huấn luyện vượt 1-1 (0,95) và 4-4 (0,95), xuất trọn bộ biểu đồ 300 DPI và soạn Mục 1.2, 2, Slide 4–5 | `> [CHÈN]` |
| Người 3: `> [CHÈN: họ tên]` | Thuật toán PPO/GAE và thí nghiệm so sánh | `ppo.py`, `test_gae.py`, `test_ppo.py`, `test_nhom_ppo.py`; thí nghiệm γ | Mục 1.3, Mục 4; slide 6–7 | `> [CHÈN]` | `> [CHÈN]` |
| Người 4: `> [CHÈN: họ tên]` (trưởng nhóm) | Tích hợp, huấn luyện, đánh giá | `train.py` (`init_from`, phương án `spawn`), `test_nhom_pipeline.py`; chạy 1-1, 1-2; đánh giá seed 2026; biểu đồ | Biên tập báo cáo, Mục 3; slide 8–12 | `> [CHÈN]` | `> [CHÈN]` |

---

## Ghi chú cho nhóm (xóa trước khi xuất PDF)

**Chỗ cần điền (`[CHÈN]`).**

1. Khối tiêu đề: số nhóm, họ tên và MSSV 4 thành viên.
2. Mục 3.2: câu so sánh với 1-2 huấn luyện từ đầu (chỉ thêm nếu có lần chạy; hiện chưa có, có thể xóa dòng này).
3. Mục 5: các cách khác nhóm đã thử (nếu có; đã bổ sung trường hợp mê cung 4-4 ở Mục 3.4).
4. Mục 6: họ tên, đóng góp thực tế của Người 1/3/4, tỉ lệ % cả 4 thành viên.
5. Xóa các dòng `<!-- Người X rà soát -->` còn lại (Người 2 đã rà soát xong Mục 1.2 & Mục 2; còn Người 1 và Người 3).

**Ước lượng độ dài.** Phần thân khoảng 3000 từ, 3 hình hiện có + 2 hình sẽ chèn, 6 bảng. Nếu vượt 8 trang, cắt theo thứ tự:

1. Rút Mục 1.4 còn một đoạn (giữ lỗi `init_from`, bỏ lỗi `spawn`).
2. Gộp Bảng 3 vào Bảng 2 (thêm 3 dòng: nền tảng, SPS, thời gian).
3. Bảng thất bại ở Mục 5: thay bằng Hình 5, chỉ giữ một câu tóm tắt các cụm x.
4. Mục 1.2: bỏ câu về bộ nhớ `uint8`/`float32`.
5. Hình 4 (losses γ): chỉ đưa vào nếu còn chỗ; nếu không, nêu một câu số liệu trong phần Kết quả của Mục 4.
6. Không thay hình 6 ô bằng 6 hình riêng lẻ `01_...06_*.png`; chỉ dùng hình riêng trên slide.
