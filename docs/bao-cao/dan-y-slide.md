# Dàn ý slide: Dạy Mario vượt màn bằng PPO

Thời lượng: 10 phút trình bày + 5 phút hỏi đáp. 12 slide. Người trình bày theo kế hoạch: slide 1–3 Người 1, 4–5 Người 2, 6–7 Người 3, 8–12 Người 4.

> [CHÈN: số nhóm, họ tên 4 thành viên trên slide 1, nguồn: nhóm xác nhận]

## Phần trình bày

| # | Tiêu đề | Nội dung chính (3–4 ý) | Hình / video | Người | Thời gian |
|---|---|---|---|---|---|
| 1 | Dạy Mario vượt màn bằng PPO | Mục tiêu: tự cài PPO actor–critic, học từ điểm ảnh · Kết quả chính: 1-1 `0,95`, màn thưởng 1-2 `0,95`; điểm thưởng ngoài danh sách: 5-1 `0,90` & lâu đài mê cung 4-4 `0,95` (ngưỡng 0,8) · Bố cục bài trình bày | Ảnh chụp một khung từ `results/man_1_1/1-1.mp4` | Người 1 | 0:40 |
| 2 | Bài toán học tăng cường | `mo-supermario-v0`: phần thưởng véc-tơ `[x_pos, time, death, coin, enemy]` · Hành động: tập `simple` (7 tổ hợp nút) · Kết thúc (chết, chạm cờ) và bị cắt (hết giờ, kẹt) là hai trường hợp khác nhau · Tiêu chí: 20 lượt, seed 2026, NOOP 0–30 | Sơ đồ MDP đơn giản (quan sát → mạng → hành động → phần thưởng) | Người 1 | 0:50 |
| 3 | Chuỗi wrapper tiền xử lý | `FrameSkip` 4 + max hai khung cuối (chống nhấp nháy sprite) · `GrayResize` 84×84 theo độ sáng, xếp chồng 4 khung → `(4, 84, 84)` · `ScalarizeReward` trọng số `[1; 1; 2; 0,05; 0,05]` · Chỉ khi huấn luyện: NOOP ngẫu nhiên, chuẩn hóa phần thưởng (`NoProgressTruncation` đã cài, để tắt) | Sơ đồ chuỗi wrapper (lấy từ Mục 1 báo cáo); ảnh RGB gốc so với 4 khung xám | Người 1 | 1:00 |
| 4 | Mạng actor–critic | Thân Nature CNN dùng chung: 3 tầng tích chập + FC 512 · Hai đầu: 7 logits và V(s) · 1,69 triệu tham số; đầu vào `uint8`, chia 255 trong mạng · Tiết kiệm bộ nhớ đoạn thu 4 lần | Bảng kích thước tensor từng tầng (rút gọn từ `docs/ban-giao-nguoi-2.md`) | Người 2 | 1:15 |
| 5 | Khởi tạo và cấu hình huấn luyện | Khởi tạo trực giao: gain √2 (thân), 0,01 (đầu chính sách), 1,0 (đầu giá trị) · Entropy ban đầu 1,939 ≈ ln 7, tức chính sách gần đều · 16 môi trường × 256 bước = 4096 mẫu, 4 epoch × 8 mini-batch · Laptop 14c + RTX 4060: 774 SPS (~1g 48p, 1-1) & 310 SPS (~3g 42p, 4-4); Kaggle 4 vCPU: 120 SPS (~9g 14p, 1-2) | Bảng cấu hình rút gọn (Bảng 2 báo cáo) | Người 2 | 1:15 |
| 6 | GAE: kết thúc khác bị cắt | δ_t = r_t + γ(1 − term)V_next − V(s_t) · Bị cắt: bootstrap từ V(final_obs) nhờ `SAME_STEP` + `info["final_obs"]` · Ngắt chuỗi lợi thế ở cả hai trường hợp · γ = 0,9, λ = 0,95 | Công thức + hình vẽ một đoạn thu có một lượt chết, một lượt bị cắt | Người 3 | 1:15 |
| 7 | PPO: mục tiêu cắt và chẩn đoán | min(r·A, clip(r, 0,8; 1,2)·A); chuẩn hóa lợi thế theo mini-batch · Mất mát = L_π + 0,25·L_V − 0,01·H; cắt chuẩn gradient 0,5; LR giảm tuyến tính · approxKL (k3) và clipfrac để theo dõi bước cập nhật · 1-1: approxKL trung bình 0,0062, không lần nào > 0,05 | `results/man_1_1/05_approx_kl.png` và `06_clipfrac.png` | Người 3 | 1:15 |
| 8 | Kết quả màn 1-1 | `flag_rate` khi huấn luyện ≥ 0,8 tại 0,84 triệu bước · Đợt suy giảm quanh 3 triệu bước rồi hồi phục · Giao thức chấm: 0,95 (19/20), chạy lại trên máy khác 1,00 | `results/man_1_1/learning_curves_6_panel.png` | Người 4 | 0:50 |
| 9 | Màn thưởng 1-2 & Điểm thưởng 5-1, 4-4 | Lỗi `resume=` → sửa bằng `init_from=` + bài kiểm tra · 1-2: kẹt x ≈ 960–980 >1M bước, entropy tăng 0,62 → 1,6, bứt phá đạt `0,95` · **5-1** (+10đ): transfer 1-1 + cắt kẹt 200 bước → `0,90` (18/20) · **4-4 lâu đài mê cung** (+10đ): transfer 1-1 + `MazeCorridorGuide` → `0,95` (19/20 chạm rìu sau 4M bước) | `results/man_1_2/learning_curves_6_panel.png`, `results/man_4_4/learning_curves_6_panel.png` | Người 4 | 1:10 |
| 10 | Thí nghiệm γ = 0,9 so với 0,99 | Giả thuyết: γ lớn → tầm nhìn dài, lợi thế nhiễu hơn, hội tụ chậm hơn · Cùng seed và lịch LR, 0–2 triệu bước: γ = 0,99 chậm hơn 130–260 nghìn bước, entropy cao hơn · Ở 2 triệu bước hai cấu hình ngang nhau; γ = 0,99 theo giao thức chấm: 0,70 · Giới hạn: 1 seed | `results/thi_nghiem_gamma/07_gamma_compare.png` (+ `09_gamma_losses.png` nếu có) | Người 4 | 1:00 |
| 11 | Phân tích thất bại | 100 lượt mỗi màn: 1-1 đạt 0,97, 1-2 đạt 0,92 · 1-1: cả 3 lượt thua ở x ≈ 1800 (có thể do Goomba) · 1-2: rải rác, có thể do Goomba và cây ăn thịt; 1 lượt kẹt cạnh ống cao ở x ≈ 2674 · "Bức tường" khi huấn luyện: 1-2 kẹt ở x ≈ 978 hơn 1 triệu bước | `results/phan_tich_that_bai/08_failure_analysis.png` (Hình 5) | Người 4 | 0:40 |
| 12 | Demo và kết luận | Video 1-1, 1-2, 5-1 và 4-4 (cắt ngắn mỗi video ≈ 15 giây) · Bài học: phân biệt kết thúc/bị cắt, theo dõi approxKL/entropy, thiết kế reward shaping có nguyên lý cho mê cung 4-4, giữ nhiều checkpoint · Hướng tiếp: thêm seed, hoàn thiện 8-1 | `results/man_1_1/1-1.mp4`, `results/man_1_2/1-2.mp4`, `results/man_5_1/5-1.mp4`, `results/man_4_4/4-4.mp4` | Người 4 | 1:00 |

Tổng ≈ 12:20 nếu nói đầy đủ; mục tiêu là **≤ 10:00**. Khi tập, rút slide 2 và 5 trước (mỗi slide còn 0:30), và chỉ chiếu video 1-2 nếu thiếu giờ.

## Câu hỏi vấn đáp dự kiến

1. **Vì sao `FrameSkip` lấy max hai khung cuối?**
   NES làm nhấp nháy sprite xen kẽ giữa các khung. Lấy max theo pixel giữ lại Mario và kẻ địch trên quan sát; chỉ lấy khung cuối có thể làm mất đối tượng. (Người 1)
2. **`terminated` và `truncated` khác nhau thế nào, và mã xử lý ra sao?**
   `terminated` là kết thúc thật (chết, chạm cờ), giá trị tương lai bằng 0. `truncated` là cắt nhân tạo: Mario vẫn sống nên phải bootstrap từ V(quan sát cuối). Với `SAME_STEP`, `next_obs` đã là quan sát đầu lượt mới, nên `train.py` tính V(`info["final_obs"]`) và đưa vào `final_values` của GAE. Ở cả hai trường hợp, chuỗi lợi thế bị ngắt. (Người 1 / Người 3)
3. **Vì sao đầu chính sách khởi tạo gain 0,01?**
   Logits ban đầu gần 0 nên chính sách gần đều trên 7 hành động; entropy đo được 1,939 ≈ ln 7. Nhờ vậy tác tử khám phá đều, không thiên về một tổ hợp nút ngay từ đầu. (Người 2)
4. **Vì sao dùng chung thân CNN cho actor và critic?**
   Rẻ hơn về tính toán và bộ nhớ, và tín hiệu học của critic giúp thân học đặc trưng thị giác mà actor cũng dùng. Bất lợi là gradient của hai mất mát có thể xung đột, nên hệ số giá trị chỉ là 0,25. (Người 2)
5. **GAE cân bằng độ chệch và phương sai thế nào?**
   λ = 0 là TD(0): ít phương sai nhưng chệch theo critic. λ = 1 là Monte Carlo: không chệch nhưng phương sai lớn. λ = 0,95 lấy trung bình có trọng số giảm theo hàm mũ của các ước lượng k bước. (Người 3)
6. **Vì sao approxKL dùng (r − 1) − log r?**
   Đây là ước lượng k3, luôn ≥ 0 vì x − 1 ≥ log x, và ít phương sai hơn −mean(log r) (đại lượng có thể âm do nhiễu mẫu). (Người 3)
7. **Vì sao chọn γ = 0,9 trong khi Atari thường dùng 0,99?**
   Phần thưởng của Mario dày: mỗi bước tiến sang phải đều được thưởng, nên tầm nhìn khoảng 10 bước tác tử (≈ 40 khung) đã đủ. Thí nghiệm cho thấy γ = 0,99 đạt ngưỡng 0,8 chậm hơn khoảng 220 nghìn bước và đến 2 triệu bước thì không tốt hơn. Kết luận này chỉ dựa trên một seed. (Người 3 / Người 4)
8. **Học chuyển giao sang 1-2 làm thế nào, và lỗi `resume=` là gì?**
   `resume=` khôi phục cả optimizer và `global_step` ≈ 5 triệu của 1-1. Vì vòng lặp chạy khi `global_step < total_steps` và LR giảm theo `global_step`, lần chạy 1-2 dừng ngay hoặc có LR ≈ 0. Nhóm thêm `init_from=`: chỉ nạp trọng số, tạo optimizer mới, đếm bước từ 0. Bài kiểm tra trong `tests/test_nhom_pipeline.py` xác nhận lần chạy đủ bước, LR bắt đầu lại từ 2,5·10⁻⁴ và trọng số nguồn được nạp đúng. (Người 4)
9. **Học chuyển giao có thật sự giúp ích không?**
   Nhóm không có lần chạy 1-2 từ đầu để đối chứng, nên không khẳng định tiết kiệm bao nhiêu bước. Có thể thấy chính sách 1-1 gần tất định phải "quên" một phần: entropy tăng từ 0,62 lên ≈ 1,6, và tác tử kẹt ở x ≈ 960–980 hơn 1 triệu bước trước khi bứt phá. (Người 4)
10. **Vì sao cùng checkpoint, cùng seed 2026 mà 1-1 ra 0,95 trên máy này và 1,00 trên máy khác?**
    `evaluate.py` lấy mẫu hành động ngẫu nhiên từ chính sách (đã đặt seed). Sai khác số thực rất nhỏ giữa phần cứng hoặc phiên bản thư viện có thể đổi một hành động được lấy mẫu, và sau đó cả quỹ đạo tách ra. Vì vậy kết quả có thể lệch ±1 lượt. Cả hai con số đều vượt ngưỡng 0,8. (Người 4)
11. **Vì sao dùng NOOP ngẫu nhiên khi huấn luyện?**
    Kẻ địch di chuyển theo thời gian, nên nếu luôn xuất phát cùng một nhịp, tác tử có thể học thuộc một chuỗi hành động. NOOP 0–30 giống phân bố điểm xuất phát của giao thức chấm. (Người 1)
12. **Vì sao không đưa tọa độ x hay RAM vào mạng?**
    Đề bài cấm: đầu vào chỉ là khung hình đã tiền xử lý. `x_pos` chỉ dùng để tính phần thưởng và ghi nhật ký. (Cả nhóm)
13. **Vì sao `flag_rate` 1-1 giảm quanh 3 triệu bước?**
    Ở giai đoạn đó LR vẫn còn khoảng 40% giá trị ban đầu, nên chính sách vẫn trôi giữa các cực tiểu; approxKL không vượt ngưỡng nên đây không phải một bước cập nhật hỏng. Khi LR giảm về 0, chính sách ổn định ở 0,95. Bài học là nên giữ checkpoint ở nhiều mốc. (Người 4)
