# Phân tích thất bại — Màn 1-1 và 1-2 (tư liệu cho Mục 5 của báo cáo)

Hình: `08_failure_analysis.png` (tạo bằng `python scripts/plot_failure_analysis.py`).
Số liệu: `eval100-1-1.json`, `eval100-1-2.json` (tạo bằng `scripts/failure_analysis.py`), khung hình ~0,5 giây trước mỗi lần thất bại trong `khung_hinh/`.

## 1. Cách làm

- Kết quả chính thức (seed 2026, 20 lượt) quá ít lượt thất bại để thống kê (mỗi màn chỉ 1 lượt), nên nhóm chạy thêm một đợt **100 lượt/màn với seed 7**, cùng giao thức của `mario_ppo/evaluate.py` (NOOP ngẫu nhiên 0–30 bước đầu lượt, chính sách lấy mẫu ngẫu nhiên, tối đa 3000 bước). Không ghi đè tệp chính thức.
- `scripts/failure_analysis.py` chỉ import `make_env`, `load_model` từ `mario_ppo` (không sửa mã nguồn) và ghi thêm cho từng lượt: x, y cuối lượt, số bước, đồng hồ trò chơi và **nguyên nhân kết thúc**: `flag` (chạm cờ), `died` (môi trường kết thúc lượt mà không chạm cờ — môi trường gốc dừng ngay khi Mario bắt đầu chết), `time_up` (đồng hồ trò chơi về 0), `timeout` (hết 3000 bước tác tử).
- Dữ liệu lúc huấn luyện: `evals.csv` (5 lượt đánh giá mỗi ~0,5M bước) và `x_pos` trung bình 100 lượt trong `progress.csv`.

## 2. Kết quả đánh giá 100 lượt (seed 7)

| Màn | Checkpoint | flag_rate | Thất bại | Chết | Hết giờ / kẹt | Vị trí thất bại (x, gom cụm) |
|---|---|---|---|---|---|---|
| 1-1 | `runs/1-1/run1/.../step_005001216.pt` | **0,97** | 3 | 3 | 0 | 1790–1816 (3 lượt) |
| 1-2 | `runs/1-2/transfer/.../step_004001792.pt` | **0,92** | 8 | 7 | 1 | 677–679 (2), 1199 (1), 1647 (1), 1744 (1), 2154–2155 (2), 2674 (1, hết giờ) |

So với đánh giá chính thức (seed 2026, 20 lượt): 1-1 đạt 0,95 và 1-2 đạt 0,95 (lượt hỏng duy nhất ở x = 2550). Cả hai màn vẫn vượt ngưỡng 0,8 với biên an toàn rõ ràng. Lượt thành công chạm cờ sau 276–293 bước (1-1) và 266–279 bước (1-2), tức tác tử đi một lộ trình gần như cố định.

Đặc điểm các lượt thất bại:
- **1-1:** cả 3 lượt chết ở cùng một chỗ, x ≈ 1790–1816, sau khoảng 160 bước, Mario đang ở dạng nhỏ, trên mặt đất (y = 79). Khung hình cho thấy đoạn có hàng gạch/khối "?" phía trên và một nhóm Goomba đi tới; điểm "200" vừa hiện cho thấy Mario vừa giẫm một Goomba. Có thể nguyên nhân là va vào Goomba tiếp theo sau cú giẫm, khi hành động lấy mẫu ngẫu nhiên lệch nhịp nhảy. Đây cũng chính là vùng x ≈ 1790–1820 nơi các lượt đánh giá lúc train thất bại ở 3,0M và 4,5M bước.
- **1-2:** thất bại rải rác hơn nhưng phần lớn là **chết vì kẻ địch** chứ không phải rơi hố (y cuối lượt 79–143 đều trên mặt đất hoặc trên bậc, không thấp bất thường):
  - x ≈ 677–679 (sau ~58 bước): khu đầu màn ngầm, có Goomba đi tới gần các cột gạch — có thể là va chạm Goomba.
  - x ≈ 1199: đoạn hành lang có Goomba, Mario đang nhảy giữa các khối gạch — có thể chạm địch khi tiếp đất.
  - x ≈ 1647 và 1744: khu ống nước có **cây ăn thịt (Piranha Plant)** và một hàng Goomba/Bọ rùa phía trước — có thể Mario nhảy lên ống đúng lúc cây ngoi lên, hoặc va vào địch đi bộ dưới chân ống.
  - x ≈ 2154–2155 (2 lượt, cùng ~195 bước): đoạn bậc thang nối các trụ gạch, có kẻ địch trên bậc — có thể va chạm khi leo bậc.
  - x = 2674 (1 lượt, **hết giờ**, đồng hồ = 0 sau 1992 bước): Mario đứng cạnh ống nước xanh cao gần cuối màn và không vượt qua được trong hơn 1700 bước — tác tử bị **kẹt** trước chướng ngại, không phải chết. x ≈ 2674 cũng là chỗ kẹt trong các lần đánh giá lúc train (1,45M và 3,5M bước), và lượt hỏng của đánh giá chính thức (x = 2550) cũng ở vùng cuối màn này.

Lưu ý: nguyên nhân "va phải Goomba/cây ăn thịt" là **suy luận** từ x, y, số bước và một khung hình ~0,5 giây trước khi kết thúc; môi trường không trả về loại kẻ địch gây chết.

## 3. Các "bức tường" khi huấn luyện (cột trái của Biểu đồ 8)

- **Màn 1-1 (train từ đầu):** x_pos trung bình tăng nhanh tới ~1800 trong 0,4M bước đầu rồi chững lại ở **x ≈ 1950** (lần đánh giá 0,5M: 3/5 lượt dừng ở 1951–1953, flag_rate 0,2) — đây là vùng có hố và các bậc thang/hàng gạch giữa màn. Tác tử vượt được sau ~0,8–1,0M bước (đánh giá 1,0M: 0,8; 1,5M: 1,0). Ở 3,0M bước có một đợt suy giảm tạm thời (flag_rate 0,4; dừng ở 1822–1823 và 2469), sau đó hồi phục.
- **Màn 1-2 (transfer từ 1-1):** tác tử kẹt lâu ở **x ≈ 978** — cả hai lần đánh giá 0,5M và 1,0M đều dừng ở 910–978 (10/10 lượt, flag_rate 0), x_pos trung bình khi train đi ngang ~950 suốt 0,5M–1,15M bước rồi bật lên ~1600 trong vài chục lần cập nhật. Đây là điểm khó đầu tiên của màn ngầm; nhiều khả năng tác tử phải học một chuỗi nhảy cụ thể (nhảy lên/qua khối gạch) mà chính sách của 1-1 chưa có. Bức tường thứ hai ở **x ≈ 2470–2674** (đánh giá 1,5M–2,0M: dừng ở 2470, 2550, 2558, 2674), được vượt từ ~2,5M bước (flag_rate 1,0), và vẫn thỉnh thoảng gây thất bại ở mô hình cuối (x = 2674 ở trên; x = 2550 ở đánh giá chính thức).

## 4. Nhóm đã làm gì

- **Transfer learning cho 1-2:** khởi tạo từ checkpoint 1-1 (`init_from: runs/1-1/run1/checkpoints/step_005001216.pt` trong `runs/1-2/transfer/config.yaml`, đếm bước từ 0) thay vì học từ đầu; sau 4M bước đạt flag_rate 0,95 (chính thức) / 0,92 (100 lượt).
- **Phần thưởng chết đúng:** chuỗi môi trường (phần có sẵn của khung dự án) dùng `DeathPenaltyFix` để lượt chết thật sự nhận phạt −25 (môi trường gốc kết thúc trước khi trừ mạng nên thành phần "death" luôn bằng 0), với trọng số death = 2,0 trong `env.weights`; nhờ đó tác tử có tín hiệu rõ để tránh kẻ địch.
- **Khởi đầu đa dạng:** `noop_max: 30` khi huấn luyện (NOOP ngẫu nhiên đầu lượt, cả hai run) để chính sách không học thuộc một quỹ đạo duy nhất; giao thức đánh giá cũng dùng NOOP ngẫu nhiên.
- **Cắt lượt khi không tiến (NoProgressTruncation):** đã cài sẵn tùy chọn `env.max_no_progress_steps`, nhưng cả `runs/1-1/run1/config.yaml` và `runs/1-2/transfer/config.yaml` đều đặt **`max_no_progress_steps: 0` (tắt)** — không cần dùng vì các bức tường x ≈ 1950 (1-1) và x ≈ 978 (1-2) đều được vượt qua chỉ bằng huấn luyện thêm. Trường hợp kẹt tới hết giờ ở x = 2674 (1/100 lượt) cho thấy tùy chọn này có thể hữu ích nếu muốn giảm thời gian lãng phí cho lượt kẹt khi train.
- **Chọn γ = 0,9:** thí nghiệm γ = 0,99 (xem `results/thi_nghiem_gamma/`) học chậm hơn trên 1-1 nên nhóm giữ γ = 0,9.

## 5. Hạn chế

- 100 lượt/màn vẫn là mẫu nhỏ cho các sự kiện hiếm (3 và 8 thất bại); khoảng tin cậy 95% của flag_rate xấp xỉ ±0,03 (1-1) và ±0,05 (1-2).
- Kết quả không hoàn toàn tất định giữa các lần chạy cùng seed (ví dụ `ket-qua-1-1.json` và `ket-qua-1-1-recheck.json` khác nhau 0,95 so với 1,0), nên con số cụ thể có thể dao động nhẹ khi chạy lại.
- `evals.csv` chỉ có 5 lượt mỗi checkpoint, nên vị trí các "bức tường" khi huấn luyện mang tính định tính.
