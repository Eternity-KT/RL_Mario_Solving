# HỒ SƠ ĐÓNG GÓP BÁO CÁO, SLIDE 4–5 & PHẢN BIỆN VẤN ĐÁP — NGƯỜI 2
## Vai trò: Chuyên gia Kiến trúc Mạng Actor-Critic (`mario_ppo/model.py`)
### Đồ án cuối kỳ: Dạy Super Mario Bros vượt màn bằng PPO (Học kỳ 1, 2026–2027)

> **Mục đích tài liệu:** Cung cấp trọn bộ nội dung chuẩn học thuật phần của Người 2 (Mục 1.2, Mục 2, Slide 4–5 kèm kịch bản `02:30 – 05:00`, và sổ tay vấn đáp) để Người 4 (Tổng biên tập) tích hợp trực tiếp vào Báo cáo PDF $\le 8$ trang (`docs/bao-cao/bao-cao-nhap.md`) và Slide thuyết trình tổng mà không phát sinh xung đột tệp.
>
> **Cam kết trung thực số liệu:** 100% thông số bên dưới được trích xuất trực tiếp từ mã nguồn (`mario_ppo/model.py`, `configs/default.yaml`), nhật ký huấn luyện thật (`runs/*/config.yaml`, `runs/*/progress.csv`), kết quả đánh giá chuẩn (`results/man_*/ket-qua-*.json`) và kết quả kiểm thử thực tế (`pytest`). Các trường hành chính hoặc kiểm chứng chéo chưa có trong kho mã được đánh dấu rõ dạng `[CẦN ĐIỀN TỪ NGƯỜI 4 / NHÓM: ...]`.

---

## PHẦN 1. BẢN THẢO ĐÓNG GÓP CHO BÁO CÁO HỌC THUẬT (ĐỊNH MỨC $\le 8$ TRANG PDF)

### 1.1. Đóng góp cho Mục 1 – Cài đặt thuật toán: Kiến trúc mạng Actor-Critic (`mario_ppo/model.py`)
*(Định mức gợi ý: ~0,45 trang, ghép vừa khít vào tổng 1,5 trang Mục 1 của cả 4 thành viên.)*

Trong thuật toán PPO kiểu actor–critic, lớp `ActorCritic(nn.Module)` trong `mario_ppo/model.py` thực hiện đồng thời hai vai trò trên cùng một biểu diễn đặc trưng thị giác: **Actor** (`self.policy`) ước lượng phân phối hành động $\pi_\theta(a \mid s)$ và **Critic** (`self.value`) ước lượng hàm giá trị trạng thái $V_\theta(s)$ làm baseline cho GAE. Tuân thủ nghiêm ngặt Mục 3.5 đề bài, đầu vào của mạng chỉ gồm thuần khung hình xám xếp chồng `uint8` shape $(B, C, 84, 84)$ với $C = 4$ (tuyệt đối không dùng RAM, tọa độ `x_pos` hay `info`).

Mạng sử dụng thân tích chập dùng chung (**Shared Nature CNN Backbone**, Mnih et al., 2015) gồm 3 tầng tích chập không đệm (`padding=0`) nối tiếp một tầng kết nối đầy đủ 512 nơ-ron (toàn bộ dùng kích hoạt `ReLU`), sau đó rẽ sang hai đầu tuyến tính độc lập (Bảng 1.2). Với cấu hình mặc định `in_channels=4` và `n_actions=7` (tập hành động `simple`), tổng số tham số của mạng là **1.688.232 tham số** (~6,44 MiB ở FP32), trong đó **99,76%** (1.684.128 tham số) nằm ở thân chung, đầu Policy chiếm 3.591 tham số (0,21%) và đầu Value chiếm 513 tham số (0,03%).

**Bảng 1.2. Cấu trúc từng tầng và luồng biến đổi kích thước tensor trong `ActorCritic(n_actions=7, in_channels=4)`.**

| Tầng | Phép toán (`mario_ppo/model.py`) | Kích thước vào | Kích thước ra | Kernel / Stride | Kích hoạt | Khởi tạo (`gain`) | Số tham số |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| 0 | Chuẩn hóa `obs.float() / 255.0` | `(B, 4, 84, 84)` `uint8` | `(B, 4, 84, 84)` `fp32` | — | — | — | 0 |
| 1 | `trunk.0`: `Conv2d(4, 32)` | `(B, 4, 84, 84)` | `(B, 32, 20, 20)` | $8\times 8$, $s=4$ | `ReLU` | $\sqrt{2}$ | 8.224 |
| 2 | `trunk.2`: `Conv2d(32, 64)` | `(B, 32, 20, 20)` | `(B, 64, 9, 9)` | $4\times 4$, $s=2$ | `ReLU` | $\sqrt{2}$ | 32.832 |
| 3 | `trunk.4`: `Conv2d(64, 64)` | `(B, 64, 9, 9)` | `(B, 64, 7, 7)` | $3\times 3$, $s=1$ | `ReLU` | $\sqrt{2}$ | 36.928 |
| 4 | `trunk.6`: `Flatten()` | `(B, 64, 7, 7)` | `(B, 3136)` | — | — | — | 0 |
| 5 | `trunk.7`: `Linear(3136, 512)` | `(B, 3136)` | `(B, 512)` | — | `ReLU` | $\sqrt{2}$ | 1.606.144 |
| 6a | `policy`: `Linear(512, n_actions)` | `(B, 512)` | `(B, 7)` logits `fp32` | — | Không | **`0,01`** | 3.591 |
| 6b | `value`: `Linear(512, 1)` + `squeeze(-1)` | `(B, 512)` | `(B,)` scalar `fp32` | — | Không | **`1,0`** | 513 |
| **Tổng** | **`ActorCritic(7)`** | `(B, 4, 84, 84)` | `(B, 7)` & `(B,)` | — | — | `bias = 0` | **1.688.232** |

**Cơ sở toán học của khởi tạo trực giao (`_init`) và chuẩn hóa đầu vào:**
- Toàn bộ tầng `Conv2d` và `Linear` được khởi tạo bằng ma trận trọng số trực giao $W W^T = g^2 I$ (`nn.init.orthogonal_(weight, gain)`) và `bias = 0`.
- **Thân mạng (`gain = √2`):** phép chiếu qua `ReLU` loại bỏ nửa phân phối âm (làm giảm một nửa phương sai kích hoạt); chọn $g = \sqrt{2}$ bù đúng hệ số $2$, bảo toàn phương sai tín hiệu và ngăn gradient tiêu biến/bùng nổ qua các tầng sâu.
- **Đầu Critic (`gain = 1,0`):** đầu hồi quy tuyến tính không qua `ReLU`, giữ $g = 1,0$ để biên độ $V(s)$ thích nghi tự nhiên với quy mô lợi tức chiết khấu.
- **Đầu Actor (`gain = 0,01`):** ép trọng số đầu ra rất nhỏ ($\text{std} \approx 4{,}42 \times 10^{-4}$) và `bias = 0`, khiến các logits ban đầu gần sát $0$. Qua hàm Softmax, phân phối hành động khởi tạo gần như phân bố đều $P(a \mid s) \approx 1/7 \approx 0{,}1429$ (độ lệch cực đại kiểm chứng thực tế chỉ $0{,}00295 < 0{,}05$) với entropy ban đầu trên Màn 1-1 đạt **$\mathcal{H}_0 = 1{,}939$**, sát cực đại lý thuyết $\ln(7) \approx 1{,}946$. Điều này đảm bảo Mario khám phá đồng đều 7 tổ hợp phím thay vì sớm thiên vị một hành động cố định.
- Đầu ra `policy` giữ nguyên dạng **logits** (không áp dụng Softmax bên trong `forward`) để `Categorical(logits=logits)` tính `log_softmax` ổn định số học; đầu ra `value` áp dụng `.squeeze(-1)` (không gọi `.squeeze()` toàn phần) để giữ nguyên chiều batch ngay cả khi $B = 1$ (trong `evaluate.py`), tránh lỗi broadcasting khi trừ $V - R$ trong `ppo.py`.

**Tối ưu bộ nhớ Rollout, suy luận `@torch.no_grad()` và kết quả kiểm thử:**
- Bộ đệm thu thập đoạn thu `(4096, 4, 84, 84)` trong `train.py` được giữ nguyên ở kiểu `uint8` (**110,25 MiB**) và chỉ chuyển sang `float32` chia `255.0` theo từng mini-batch (`512` mẫu) bên trong `forward()`, tiết kiệm **4,0 lần RAM** (giảm 330,75 MiB so với lưu `float32` là 441,00 MiB).
- Phương thức `act(obs)` bọc `@torch.no_grad()` để tắt hoàn toàn việc dựng đồ thị tính đạo hàm trong suốt pha rollout, tự đẩy `obs.to(device)` và trả về ba tensor `(action, logp, value)` trên CPU, tránh rò rỉ VRAM/RAM và giữ tốc độ thu mẫu cao.
- **Kết quả kiểm thử:** Toàn bộ **5/5 bài kiểm tra** trong `tests/test_model.py` (`test_forward_shapes`, `test_forward_accepts_other_action_counts_and_channels`, `test_act_samples_valid_actions_with_matching_logp_and_value`, `test_initial_policy_is_close_to_uniform`, `test_gradients_reach_every_parameter`) đều **PASS**, đóng góp vào kết quả **90/90 PASS** toàn kho mã (`35/35` bài công khai gốc + `55` bài bổ sung của nhóm, bao gồm `22` bài kiểm thử wrapper mê cung `tests/test_nhom_maze.py`).

---

### 1.2. Chủ trì Mục 2 – Thiết lập huấn luyện, Siêu tham số & Hiệu năng tính toán
*(Định mức chuẩn: ~1,0 trang trong Báo cáo 8 trang.)*

Nhóm sử dụng **cùng một cấu hình thuật toán PPO cốt lõi** trích từ `configs/default.yaml` cho bốn lượt chạy chính thức (Màn 1-1, Màn thưởng 1-2, Thí nghiệm đối chứng $\gamma = 0{,}99$, và Màn điểm thưởng 5-1), và điều chỉnh có kiểm soát cho màn lâu đài mê cung **4-4** (`gamma = 0.97`, `lr = 1.5e-4`, `ent_coef = 0.005`, `target_kl = 0.02`, cùng wrapper định hình hành lang mê cung chỉ bật khi huấn luyện) nhằm đảm bảo tính so sánh công bằng và khả năng tái lập hoàn toàn từ tệp `config.yaml` của từng lần chạy (Bảng 2.1).

**Bảng 2.1. Bảng tổng hợp siêu tham số PPO & môi trường (trích từ `configs/default.yaml` và `runs/*/config.yaml`).**

| Nhóm | Tham số | Màn 1-1 (`run1`) | Màn 1-2 (`transfer`) | Ablation (`gamma099`) | Màn 5-1 (`transfer`, +10đ) | Màn 4-4 (`v3_guide`, +10đ) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Màn & Khởi tạo** | `level` / `seed` | `1-1` / `1` | `1-2` / `1` | `1-1` / `1` | `5-1` / `1` | `4-4` / `1` |
| | Khởi tạo trọng số | Ngẫu nhiên | `init_from`: ckpt 1-1 (`5M`) | Ngẫu nhiên | `init_from`: ckpt 1-1 (`5M`) | `init_from`: ckpt 1-1 (`5M`) |
| **Thu dữ liệu** | `num_envs` $\times$ `num_steps` | `16 × 256 = 4096` | **`8`** `× 256 = 2048` | `16 × 256 = 4096` | **`8`** `× 256 = 2048` | `16 × 256 = 4096` |
| | `num_minibatches` $\times$ `update_epochs` | `8 × 4` (512 mẫu/MB) | `8 × 4` (256 mẫu/MB) | `8 × 4` (512 mẫu/MB) | `8 × 4` (256 mẫu/MB) | `8 × 4` (512 mẫu/MB) |
| | Tổng bước cấu hình / Thực chạy | `5.000.000` / `5.001.216` | `4.000.000` / `4.001.792` | `5.000.000` / `2.002.944`\* | `4.000.000` / `4.001.792` | `8.000.000` / `4.132.864`\*\* |
| **Tối ưu PPO** | `lr` / `anneal_lr` / `adam_eps` | `2,5e-4` / `true` / `1e-5` | Như 1-1 | Như 1-1 (cùng lịch LR) | Như 1-1 | **`1,5e-4`** / `true` / `1e-5` |
| | `gamma` ($\gamma$) / `gae_lambda` ($\lambda$) | **`0,9`** / `0,95` | `0,9` / `0,95` | **`0,99`** / `0,95` | `0,9` / `0,95` | **`0,97`** / `0,95` |
| | `clip_coef` / `clip_vloss` / `norm_adv` | `0,2` / `false` / `true` | Như 1-1 | Như 1-1 | Như 1-1 | Như 1-1 |
| | `vf_coef` / `ent_coef` / `max_grad_norm` / `target_kl` | `0,25` / `0,01` / `0,5` / tắt | Như 1-1 | Như 1-1 | Như 1-1 | `0,25` / **`0,005`** / `0,5` / **`0,02`** |
| **Môi trường** | `actions` / `frame_skip` / `frame_stack` / `size` | `simple` (7) / 4 / 4 / 84 | Như 1-1 | Như 1-1 | Như 1-1 | Như 1-1 |
| | `weights` `[x, time, death, coin, enemy]` | `[1, 1, 2, 0.05, 0.05]` | Như 1-1 | Như 1-1 | Như 1-1 | Như 1-1 |
| | `noop_max` / `normalize_reward` | `30` / `true` | Như 1-1 | Như 1-1 | Như 1-1 | Như 1-1 |
| | Mẹo huấn luyện thêm (`eval_mode=False`) | Tắt (`0`) | Tắt (`0`) | Tắt (`0`) | `max_no_progress=200` | `max_no_progress=250`, `loop_pen=15`, `guide_bonus=25` |
| **Giám sát** | `checkpoint_every` / `eval_episodes` | `500.000` / `5` | `500.000` / `5` | `500.000` / `5` | `500.000` / `5` | **`250.000` / `10`** |

*\*Run `gamma099` đặt `total_steps = 5.000.000` để giữ trùng khớp tuyệt đối lịch giảm tốc độ học (`linear_schedule`) với `run1` trên cửa sổ so sánh `0–2.000.000` bước, sau đó dừng ở `2.002.944` bước.*
*\*\*Run `4-4` (`v3_guide_from_1_1`) dừng sớm tại `4.132.864` bước sau khi hai mốc đánh giá định kỳ liên tiếp (`3,75M` và `4,00M`) đạt `10/10` (`flag_rate = 1,00`); checkpoint nộp là bước `4.001.792`.*

**Cấu hình phần cứng, hiệu năng SPS và phân tích nút thắt cổ chai CPU:**

Các lần chạy được phân bổ song song trên hai nền tảng phần cứng để tối ưu thời gian trong sprint 14 ngày (Bảng 2.2):
- **Máy trạm cá nhân (Laptop Người 2 — chạy `1-1 / run1` và `4-4 / v3_guide`):** Windows 11, CPU **Intel Core i7-13650HX (14 nhân / 20 luồng)**, RAM **23,80 GB**, GPU **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)**, Python `3.11.18`, PyTorch `2.6.0+cu124` (`CUDA = True`).
- **Nền tảng đám mây (Kaggle — chạy `1-2 / transfer`, `gamma099`, `5-1 / transfer`):** Linux, **4 vCPU**, GPU NVIDIA T4 (`torch_threads = 4`, `device = auto`).

**Bảng 2.2. Hiệu năng thực tế (SPS), số lần cập nhật và thời gian huấn luyện theo phần cứng.**

| Lần chạy | Nền tảng phần cứng | `num_envs` / `torch_threads` | Tổng bước | Số cập nhật | SPS tích lũy\* | Thời gian ước tính | `flag_rate` (seed 2026) |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: |
| **1-1 (`run1`)** | Laptop i7-13650HX (14c/20t) + RTX 4060 | `16` / `2` | 5.001.216 | 1.221 | **773,5** | ~1g 48p | **0,95** (recheck: 1,00) |
| **1-2 (`transfer`)** | Kaggle (4 vCPU + GPU T4) | `8` / `4` | 4.001.792 | 1.954 | **120,4** | ~9g 14p | **0,95** (19/20) |
| **1-1 (`gamma099`)** | Kaggle (4 vCPU + GPU T4) | `16` / `4` | 2.002.944 | 489 | **125,1** | ~4g 27p | **0,70** (tại mốc 2M) |
| **5-1 (`transfer`)** | Kaggle (4 vCPU) | `8` / `4` | 4.001.792 | 1.954 | **112,5** | ~9g 53p | **0,90** (18/20) |
| **4-4 (`v3_guide`)** | Laptop i7-13650HX (14c/20t) + RTX 4060 | `16` / `2` | 4.132.864 | 1.009 | **309,9** | ~3g 42p | **0,95** (19/20) |

*\*SPS tích lũy là giá trị `sps` ở dòng cuối `progress.csv` (`tổng số bước / tổng thời gian vòng lặp`, đã bao gồm đánh giá định kỳ và ghi video); thời gian chạy = `tổng số bước / SPS tích lũy`. Run 4-4 có SPS tích lũy thấp hơn 1-1 trên cùng máy do chạy đánh giá định kỳ 10 lượt mỗi 250k bước + quay 16 video (SPS tức thời trung vị đạt 409,1).*

**Phân tích nút thắt cổ chai tính toán:**
1. **Nút thắt nằm ở trình giả lập NES trên CPU, không phải ở mạng nơ-ron:** Dù cả máy trạm Người 2 (RTX 4060) và Kaggle (T4) đều có GPU rời để tăng tốc cập nhật mini-batch (`forward` 256 mẫu trên CUDA chỉ tốn **1,33 ms** tương đương ~192.000 khung/s, và `act` 16 mẫu chỉ tốn **2,43 ms**), tốc độ thực tế trên Laptop 14 nhân (`773,5 SPS` ở 1-1) vẫn nhanh gấp **~6,2 lần** Kaggle 4 vCPU (`120–125 SPS`). Nguyên nhân là mỗi môi trường `nes-py` chạy mô phỏng phần cứng NES đơn luồng hoàn toàn trên CPU (`frame_skip = 4` đòi hỏi 4 khung NES/bước tác tử).
2. **Chiến lược tinh chỉnh `torch_threads` và `num_envs`:** Khi chạy trên GPU, đặt `torch_threads = 2` giúp nhường toàn bộ nhân CPU còn lại cho 16 tiến trình giả lập `AsyncVectorEnv` (`spawn` trên Windows, `forkserver` trên Linux). Ngược lại, trên Kaggle chỉ có 4 vCPU, giảm `num_envs` từ 16 xuống 8 tránh tranh chấp chuyển ngữ cảnh CPU (context switching), tuy nhiên kích thước lô giảm còn 2.048 mẫu khiến số lần cập nhật trên 4 triệu bước tăng lên 1.954 lần.
3. **Đồng bộ hóa đã hoàn tất:** Thông tin phần cứng của `1-1 / run1` (Laptop i7-13650HX + RTX 4060), kết quả `4-4` (`0,95`), số liệu máy recheck (`Windows 11, Python 3.11.9, PyTorch 2.15.0+cpu`) và kết quả `90/90` test đã được đồng bộ vào `docs/bao-cao/bao-cao-nhap.md`, `docs/bao-cao/dan-y-slide.md`, `scripts/setup_table.py` và `results/bao_cao_so_lieu/`.

*(Mục hành chính còn chờ điền chung cả nhóm: `[CẦN ĐIỀN: Số nhóm, họ tên + MSSV 4 thành viên & tỷ lệ % đóng góp Mục 6]`.)*

---

## PHẦN 2. NỘI DUNG SLIDE 4 & SLIDE 5 + KỊCH BẢN THUYẾT TRÌNH (`02:30 – 05:00`)

> **Mạch tổng thể bài thuyết trình 10 phút:**
> - `00:00 – 02:30` (**Người 1**, Slide 1–3): Giới thiệu bài toán `mo-supermario-v0`, chuỗi Wrapper (`FrameSkip`, `GrayResize`, `ScalarizeReward`) kết thúc tại tensor quan sát `(4, 84, 84)` kiểu `uint8`.
> - **`02:30 – 05:00` (Người 2, Slide 4–5 — 2 phút 30 giây):** Kiến trúc mạng Actor-Critic, khởi tạo trực giao `gain=0.01`, tối ưu bộ nhớ/suy luận và thiết lập hiệu năng SPS.
> - `05:00 – 07:30` (**Người 3**, Slide 6–7): Nhận `(logits, V(s))` để tính GAE, Clipped Surrogate Objective và vòng cập nhật PPO.

---

### SLIDE 4 (`02:30 – 03:45` — 75 giây): Kiến trúc Mạng Actor-Critic & Luồng Biến Đổi Tensor

#### Nội dung hiển thị trên Slide 4 (tối đa 4 gạch đầu dòng + sơ đồ trực quan)
- **Tiêu đề:** Kiến trúc Shared Nature CNN Actor-Critic (`1,69 triệu tham số`)
- **Cột trái — Sơ đồ khối luồng Tensor (vẽ dạng hộp mũi tên ngang/dọc):**
  ```mermaid
  flowchart LR
      OBS["(B, 4, 84, 84)<br/>uint8 [0..255]"] --> NORM["/ 255.0<br/>fp32 [0..1]"]
      NORM --> C1["Conv1 8x8 s4<br/>(B, 32, 20, 20)"]
      C1 --> C2["Conv2 4x4 s2<br/>(B, 64, 9, 9)"]
      C2 --> C3["Conv3 3x3 s1<br/>(B, 64, 7, 7)"]
      C3 --> FC["Flatten → FC 512<br/>(B, 512)"]
      FC --> ACT["Actor Head<br/>(B, 7) logits"]
      FC --> CRI["Critic Head<br/>(B,) V(s)"]
  ```
- **Cột phải — 4 ý chốt ngắn gọn:**
  - **Thuần điểm ảnh:** Chỉ nhận 4 khung xám `84×84`, không dùng RAM hay tọa độ `x_pos`.
  - **Thân CNN dùng chung (`99,76%` tham số):** Trích xuất đặc trưng không gian–chuyển động cho cả Actor và Critic, giảm một nửa chi phí tính toán.
  - **Đầu Actor (`512 → 7`):** Xuất trực tiếp **logits** (không gắn Softmax) để `Categorical` tính ổn định số học.
  - **Đầu Critic (`512 → 1` + `squeeze(-1)`):** Xuất vector 1 chiều `(B,)` an toàn cả khi batch size `B = 1` lúc đánh giá.

---

### SLIDE 5 (`03:45 – 05:00` — 75 giây): Khởi tạo Trực giao, Tối ưu Bộ nhớ & Hiệu năng SPS

#### Nội dung hiển thị trên Slide 5 (chia 2 khối rõ ràng)
- **Tiêu đề:** Khởi tạo Trực giao PPO, Tối ưu Rollout & Thực tế Hiệu năng (`SPS`)
- **Khối 1 — Khởi tạo trực giao (`orthogonal_`, `bias = 0`) & Tối ưu bộ nhớ:**
  - **Thân CNN / FC (`gain = √2`):** Giữ ổn định phương sai qua `ReLU`.
  - **Policy Head (`gain = 0,01`):** Logits ban đầu $\approx 0 \implies$ chính sách khởi tạo gần đều, **entropy đo được `1,939` $\approx \ln(7) = 1,946$** (khám phá đủ 7 phím, không kẹt phím sớm).
  - **Critic Head (`gain = 1,0`):** Hồi quy tuyến tính giá trị $V(s)$.
  - **Tối ưu RAM & tốc độ:** Lưu rollout buffer `uint8` giảm **4× RAM** (`110 MiB` vs `441 MiB`); `@torch.no_grad()` trong `act()` tắt đồ thị đạo hàm và trả tensor CPU sạch.
- **Khối 2 — Bảng tóm tắt Cấu hình & Nút thắt cổ chai CPU (`SPS` thực tế):**

  | Lần chạy | Phần cứng | `num_envs` | Tổng bước | SPS | Thời gian |
  | :--- | :--- | :---: | :---: | :---: | :---: |
  | **1-1 (`run1`)** | Laptop i7-13650HX (14c) + RTX 4060 | 16 | 5,0M | **773,5** | ~1g 48p |
  | **1-2 (`transfer`)** | Kaggle (4 vCPU + GPU T4) | 8 | 4,0M | **120,4** | ~9g 14p |
  | **5-1 (`transfer`)** | Kaggle (4 vCPU) | 8 | 4,0M | **112,5** | ~9g 53p |
  | **4-4 (`v3_guide`)** | Laptop i7-13650HX (14c) + RTX 4060 | 16 | 4,13M | **309,9** | ~3g 42p |

  *(Nhấn mạnh 1 dòng chốt cuối slide: Trình giả lập NES chạy đơn luồng CPU nên số nhân CPU mới là nút thắt cổ chai quyết định SPS; `tests/test_model.py` đạt **5/5 PASS**.)*

---

### Kịch bản lời nói (Speaker Notes) — Chuẩn từng mốc giây `02:30 – 05:00`

- **`02:30 – 02:40` (Chuyển tiếp từ Người 1 — 10 giây):**
  > *"Cảm ơn phần trình bày về tiền xử lý môi trường của bạn [Tên Người 1]. Sau khi chuỗi wrapper trả về khối ảnh xếp chồng kích thước `(4, 84, 84)` kiểu `uint8`, tôi xin tiếp tục trình bày kiến trúc mạng nơ-ron `ActorCritic` tiếp nhận trực tiếp đầu vào này."*
- **`02:40 – 03:45` (Slide 4 — 65 giây):**
  > *"Như thầy/cô thấy trên Slide 4, nhóm thiết kế mạng theo mô hình Shared Nature CNN gồm 3 tầng tích chập: `Conv 8×8` bước 4, `Conv 4×4` bước 2 và `Conv 3×3` bước 1, nén khung hình `84×84` xuống `7×7×64 = 3136` đặc trưng, rồi chiếu qua tầng ẩn `512` nơ-ron. Tổng mạng chỉ có **1,69 triệu tham số**, trong đó **99,8%** dùng chung cho cả hai đầu ra — giúp giảm một nửa chi phí tính toán và buộc thân CNN học biểu diễn thị giác phục vụ đồng thời cả chọn hành động lẫn định giá trạng thái. Từ vector `512` chiều, mạng tách hai nhánh: **Actor** xuất trực tiếp `7` logits cho 7 phím tập `simple` mà không bọc Softmax để giữ ổn định số học; **Critic** xuất một giá trị vô hướng `V(s)` và ép phẳng chiều cuối bằng `squeeze(-1)` thành `(B,)`, tránh lỗi broadcasting và đảm bảo an toàn ngay cả khi batch size bằng 1 lúc đánh giá."*
- **`03:45 – 04:45` (Slide 5 — 60 giây):**
  > *"Sang Slide 5 là hai kỹ thuật then chốt giúp mạng học ổn định và chạy nhanh. Thứ nhất là **khởi tạo trực giao với hệ số gain phân tầng**: thân CNN dùng `gain = √2` để bù phương sai bị cắt qua ReLU, đầu Critic dùng `gain = 1,0`, và đặc biệt **đầu Policy bắt buộc dùng `gain = 0,01`**. Trọng số siêu nhỏ khiến logits ban đầu gần 0, nên xác suất 7 hành động gần phân bố đều — trên thực tế, entropy ngay dòng đầu huấn luyện Màn 1-1 đạt **1,939**, sát cực đại lý thuyết $\ln(7) \approx 1,946$, giúp Mario khám phá toàn diện ngay từ bước đầu. Thứ hai là **tối ưu tài nguyên**: chúng tôi giữ bộ đệm 4.096 khung hình dạng `uint8` và chỉ chia `255.0` theo mini-batch trong `forward()`, tiết kiệm **4 lần RAM** (110 MB thay vì 441 MB), đồng thời bọc `@torch.no_grad()` trong `act()` để ngắt đồ thị đạo hàm lúc thu mẫu. Bảng dưới cho thấy rõ nút thắt cổ chai của bài toán: dù có GPU rời, laptop 14 nhân CPU đạt tới **774 bước/giây** (chạy xong 5 triệu bước Màn 1-1 chỉ trong **1 giờ 48 phút**), nhanh gấp 6 lần Kaggle 4 vCPU (**120 bước/giây**), vì trình giả lập NES chạy đơn luồng trên CPU."*
- **`04:45 – 05:00` (Chuyển giao sang Người 3 — 15 giây):**
  > *"Toàn bộ 5/5 bài kiểm thử đơn vị của `model.py` đều đã vượt qua. Từ cặp đầu ra `logits` và giá trị trạng thái `V(s)` mà mạng `ActorCritic` vừa cung cấp, tiếp theo bạn [Tên Người 3] sẽ trình bày cách tính lợi thế GAE và hàm mục tiêu cắt của PPO."*

---

## PHẦN 3. SỔ TAY PHẢN BIỆN VẤN ĐÁP THỰC CHIẾN (MỖI CÂU DƯỚI 45 GIÂY)

### 3.1. Bộ 5 câu hỏi chuyên sâu dành riêng cho Người 2 (bám sát `mario_ppo/model.py`)

1. **Hỏi: Tại sao dùng chung thân CNN (Shared Backbone) cho cả Actor và Critic thay vì hai mạng riêng?**
   - **Đáp (~25 giây):** Dùng chung thân CNN (`self.trunk`, chiếm 99,76% tổng 1,69M tham số) giúp giảm gần một nửa chi phí tính toán và bộ nhớ RAM/VRAM. Quan trọng hơn, tín hiệu hồi quy của Critic buộc thân CNN học các đặc trưng thị giác giàu thông tin không gian (hố sâu, ống nước, kẻ địch), trực tiếp giúp Actor quyết định chính xác hơn. Để hạn chế xung đột gradient giữa hai đầu, hệ số mất mát giá trị được đặt nhỏ (`vf_coef = 0,25`).

2. **Hỏi: Tại sao Policy Head (`self.policy`) bắt buộc khởi tạo trực giao với `gain = 0,01`?**
   - **Đáp (~25 giây):** Trong `model.py`, `_init(nn.Linear(512, n_actions), gain=0.01)` giữ trọng số rất nhỏ (`std ≈ 4,4e-4`) và `bias = 0`, khiến logits của 7 hành động ban đầu gần bằng 0. Khi qua Softmax, xác suất chọn mỗi hành động gần phân bố đều $1/7 \approx 14,3\%$ — thực nghiệm `test_initial_policy_is_close_to_uniform` đo sai lệch tối đa chỉ `0,00295` và entropy bước đầu Màn 1-1 đạt `1,939 ≈ ln(7)`. Nhờ vậy Mario khám phá đủ mọi tổ hợp phím ngay từ đầu, không bị kẹt vào một phím cố định.

3. **Hỏi: Tại sao Critic Head (`self.value`) lại dùng `gain = 1,0` (khác `√2` của thân và `0,01` của Actor)?**
   - **Đáp (~20 giây):** Thân CNN và FC1 đứng trước `ReLU` (cắt nửa phân phối âm) nên cần `gain = √2` để bảo toàn phương sai. Ngược lại, `self.value` là tầng hồi quy tuyến tính không có `ReLU` phía sau, ước lượng tổng phần thưởng chiết khấu $V(s)$ có biên độ lớn hơn nhiều so với logits; dùng `gain = 1,0` giữ đúng thang phương sai đơn vị để Critic hội tụ nhanh.

4. **Hỏi: Tại sao không chuẩn hóa ảnh sang `float32` ở Wrapper mà lại chia `255.0` bên trong `ActorCritic.forward()`?**
   - **Đáp (~25 giây):** Hai lý do kỹ thuật: (1) Nếu để nguyên `[0, 255]`, giá trị kích hoạt qua 3 tầng Conv2D sẽ phình lên hàng nghìn gây bùng nổ gradient, nên bắt buộc phải chia `255.0` về `[0, 1]`. (2) Đặt phép chia trong `forward()` giúp bộ đệm rollout `b_obs` kích thước `(4096, 4, 84, 84)` trong `train.py` được lưu hoàn toàn ở `uint8` chỉ tốn **110,25 MiB** thay vì **441,00 MiB** ở `float32` (tiết kiệm 4 lần RAM) và chỉ chuyển `float32` theo từng mini-batch 512 mẫu.

5. **Hỏi: Tại sao `act(obs)` dùng `@torch.no_grad()` và gọi `.cpu()` trước khi trả về?**
   - **Đáp (~25 giây):** Pha rollout chỉ cần lan truyền xuôi để lấy mẫu hành động, không cập nhật trọng số. `@torch.no_grad()` ngăn PyTorch lưu các feature map trung gian để dựng đồ thị đạo hàm, tiết kiệm hàng GB VRAM và tăng tốc độ thu mẫu. Việc gọi `.cpu()` đồng bộ dữ liệu đầu ra `(action, logp, value)` về CPU để `envs.step(action.numpy())` và bộ đệm rollout CPU trong `train.py` / `evaluate.py` dùng trực tiếp mà không lỗi device.

---

### 3.2. Bộ 6 câu hỏi chung toàn nhóm (Kế hoạch 14 ngày & thực tế đồ án)

1. **Hỏi: Tại sao bài toán Super Mario Bros lại chọn PPO Actor-Critic thay vì DQN?**
   - **Đáp (~30 giây):** PPO là thuật toán on-policy tối ưu trực tiếp chính sách ngẫu nhiên với hàm mục tiêu cắt (`clip_coef = 0,2`), giúp bước cập nhật ổn định hơn nhiều so với Q-learning vốn dễ phân kỳ khi kết hợp mạng CNN và bootstrapping. Ngoài ra, PPO tận dụng tự nhiên thu thập song song 8–16 môi trường (`AsyncVectorEnv`) để phá vỡ tương quan chuỗi thời gian mà không cần Replay Buffer hàng triệu khung hình tốn hàng chục GB RAM như DQN.

2. **Hỏi: Tại sao đề bài cấm đưa tọa độ `x_pos` hay RAM của máy NES làm đầu vào mạng?**
   - **Đáp (~25 giây):** Mục tiêu cốt lõi là Deep RL **end-to-end từ điểm ảnh (pixel-to-action)** để mạng CNN tự học nhận diện vật cản, kẻ địch và khoảng cách nhảy từ khung hình thị giác — kỹ năng tổng quát hóa được sang màn mới như 1-2 và 5-1. Nếu đưa trực tiếp RAM hay `x_pos`, tác tử có thể "học vẹt" thuộc lòng kịch bản bấm nút theo tọa độ `x` mà không thực sự hiểu môi trường. Trong mã của nhóm, `x_pos` chỉ dùng cho reward và ghi log.

3. **Hỏi: Vì sao tiêu chí đánh giá lại cố định 20 lượt, `seed=2026` với 0–30 bước NOOP và ngưỡng `flag_rate >= 0,8`?**
   - **Đáp (~30 giây):** Trong NES, chu kỳ di chuyển của kẻ địch phụ thuộc vào thời điểm bắt đầu. `seed=2026` sinh ra đúng 20 độ trễ NOOP ngẫu nhiên từ 0 đến 30 bước giống hệt nhau cho mọi nhóm, tránh việc tác tử chỉ học thuộc một nhịp bấm duy nhất và đảm bảo chấm công bằng. Ngưỡng `0,8` (tối thiểu 16/20 lượt chạm cờ) với chính sách lấy mẫu ngẫu nhiên chứng minh chính sách đủ vững trước nhiễu, không phải thắng ăn may (nhóm đạt `0,95` ở 1-1, `0,95` ở 1-2, `0,90` ở 5-1 và `0,95` ở lâu đài mê cung 4-4).

4. **Hỏi: Tại sao cùng checkpoint Màn 1-1 và `seed=2026`, máy Người 2 đánh giá ra `0,95` (19/20) còn máy Người 4 chạy lại ra `1,00` (20/20)?**
   - **Đáp (~30 giây):** `evaluate.py` dùng `torch.manual_seed(2026)` để lấy mẫu **ngẫu nhiên** từ phân phối `Categorical(logits)`. Sai khác số thực cực nhỏ ($\sim 10^{-7}$) giữa khác biệt phần cứng/thư viện (CPU vs CUDA, phiên bản BLAS/PyTorch) có thể làm lệch một hành động ở một bước nhạy cảm, kéo theo quỹ đạo phía sau tách nhánh. Tuy nhiên chênh lệch chỉ là ±1 lượt (`0,95` vs `1,00`), cả hai đều vượt xa ngưỡng `0,8` và Màn 1-2/5-1 trùng khớp từng lượt.

5. **Hỏi: Nhóm làm học chuyển giao (Transfer Learning) sang Màn 1-2 và 5-1 như thế nào, và gặp lỗi gì với `resume=`?**
   - **Đáp (~30 giây):** Khi thử dùng `resume=` từ checkpoint 1-1 (`global_step ≈ 5 triệu`), `train.py` khôi phục luôn cả optimizer cũ và `global_step = 5 triệu`, khiến điều kiện `while global_step < total_steps` dừng ngay hoặc tốc độ học `linear_schedule` gần bằng 0. Nhóm đã bổ sung cờ `init_from=` chỉ nạp trọng số `model.state_dict()`, khởi tạo Adam mới và đếm lại từ bước 0 (có bài test riêng trong `test_nhom_pipeline.py`), giúp Màn 1-2 đạt `0,95` và Màn điểm thưởng 5-1 đạt `0,90` sau 4 triệu bước.

6. **Hỏi: Kết quả thí nghiệm đối chứng $\gamma = 0,9$ so với $\gamma = 0,99$ cho thấy điều gì và có giới hạn nào?**
   - **Đáp (~30 giây):** Trên Màn 1-1 (0–2 triệu bước, cùng seed 1 và cùng lịch LR), $\gamma = 0,9$ hội tụ nhanh hơn rõ rệt — đạt `flag_rate >= 0,8` sớm hơn khoảng 217 nghìn bước (`0,84M` vs `1,06M`) vì phần thưởng Mario dày nên tầm nhìn hiệu dụng ~10 bước đã đủ, trong khi $\gamma = 0,99$ làm lợi thế nhiễu hơn và giữ entropy cao hơn. Đến 1,5–2M bước hai cấu hình gần ngang nhau. Giới hạn là nhóm mới chạy 1 seed cho mỗi cấu hình do hạn chế thời gian.
