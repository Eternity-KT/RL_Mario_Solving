# Biểu đồ 9 — Các đại lượng tối ưu hóa PPO theo γ (Màn 1-1, 0–2M bước)

Hình: `09_gamma_losses.png` (tạo bằng `python scripts/plot_gamma_losses.py`). So sánh run `runs/1-1/run1` (γ = 0.9) với `runs/1-1/gamma099` (γ = 0.99); hai run cùng cấu hình, cùng lịch LR, chỉ khác γ. Đường trên hình là trung bình trượt 15 lần cập nhật; bảng dưới đây là trung bình số liệu thô của `progress.csv` trong từng cửa sổ 0,5M bước.

**Lưu ý về thang đo của value loss.** Về lý thuyết, lợi tức chiết khấu có độ lớn cỡ 1/(1−γ) lần phần thưởng mỗi bước, tức γ = 0.99 cho mục tiêu lớn gấp khoảng 10 lần γ = 0.9, nên value loss của hai run không so trực tiếp được. Tuy nhiên trong cấu hình của nhóm, `env.normalize_reward: true` và `NormalizeReward` được tạo với cùng γ của thuật toán (`mario_ppo/env.py`, `train.py` truyền `gamma` vào `env_cfg`): phần thưởng được chia cho độ lệch chuẩn của lợi tức chiết khấu đang chạy, nên phần lớn chênh lệch 1/(1−γ) đã bị khử. Vì vậy hai đường value loss nằm cùng một bậc độ lớn, nhưng việc so sánh vẫn chỉ mang tính tham khảo (hai bài toán hồi quy có mục tiêu khác nhau).

| Cửa sổ (bước) | Đại lượng | γ = 0.9 | γ = 0.99 | Tỉ số (0.99 / 0.9) |
|---|---|---|---|---|
| 0.0–0.5M | value_loss | 0.26 | 0.2268 | 0.87 |
| 0.0–0.5M | policy_loss | -0.007062 | -0.008458 | 1.20 |
| 0.0–0.5M | approx_kl | 0.006453 | 0.006943 | 1.08 |
| 0.0–0.5M | clipfrac | 0.08193 | 0.08566 | 1.05 |
| 0.5–1.0M | value_loss | 0.1019 | 0.08966 | 0.88 |
| 0.5–1.0M | policy_loss | -0.01233 | -0.01427 | 1.16 |
| 0.5–1.0M | approx_kl | 0.01068 | 0.008921 | 0.84 |
| 0.5–1.0M | clipfrac | 0.1241 | 0.1145 | 0.92 |
| 1.0–1.5M | value_loss | 0.04056 | 0.03479 | 0.86 |
| 1.0–1.5M | policy_loss | -0.01126 | -0.01494 | 1.33 |
| 1.0–1.5M | approx_kl | 0.009817 | 0.008887 | 0.91 |
| 1.0–1.5M | clipfrac | 0.1041 | 0.1076 | 1.03 |
| 1.5–2.0M | value_loss | 0.03529 | 0.02019 | 0.57 |
| 1.5–2.0M | policy_loss | -0.01211 | -0.01441 | 1.19 |
| 1.5–2.0M | approx_kl | 0.008951 | 0.008691 | 0.97 |
| 1.5–2.0M | clipfrac | 0.09653 | 0.1018 | 1.05 |

## Nhận xét

1. Cả hai run đều tối ưu ổn định: value loss giảm đều khoảng 10 lần trong 2M bước, KL xấp xỉ luôn dưới ~0,013 và clipfrac nằm trong khoảng 0,05–0,13, không có dấu hiệu cập nhật quá mạnh hay sụp đổ chính sách ở γ nào.
2. Value loss của γ = 0.99 thấp hơn một chút suốt quá trình (tỉ số 0,86–0,88, còn 0,57 ở đoạn 1,5–2M); do phần thưởng đã được chuẩn hóa theo chính γ đó nên đây không phải là bằng chứng critic của γ = 0.99 "tốt hơn", chỉ cho thấy mục tiêu sau chuẩn hóa của nó trơn hơn (lợi tức trung bình hóa trên chân trời dài hơn).
3. Policy loss của γ = 0.99 âm hơn khoảng 15–35%, trong khi KL ở đoạn 0,5–1,5M lại thấp hơn (0,84–0,91 lần); điều này khớp với Biểu đồ 7: entropy của γ = 0.99 cao hơn, chính sách còn ngẫu nhiên nên mỗi lần cập nhật cải thiện surrogate nhiều hơn nhưng dịch chuyển phân phối hành động ít hơn.
4. Nhìn chung khác biệt về các đại lượng tối ưu hóa là nhỏ; khác biệt chính giữa hai γ nằm ở tốc độ học (γ = 0.9 đạt flag_rate 0,8 khi train sớm hơn ~0,2M bước, xem `gamma_compare_summary.txt`), không phải ở độ ổn định của PPO.
