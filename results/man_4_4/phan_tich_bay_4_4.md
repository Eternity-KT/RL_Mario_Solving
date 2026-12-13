# Màn 4-4: các "bẫy quay vòng", chỗ kẹt và cách giải

Hình: `ban_do_me_cung_4_4.png` (tạo bằng `python scripts/maze_map_4_4.py`). Thí nghiệm xác nhận cơ chế cổng 1: `python scripts/maze_map_4_4.py --verify`.
Mã: `MazeGate`, `MAZE_GATES`, `MazeCorridorGuide` trong `mario_ppo/wrappers.py`; bật bằng `env.maze_guide_bonus` (notebook `notebooks/train_mario_4_4.ipynb`, tham số `MAZE_GUIDE_BONUS`). Kiểm thử: `tests/test_nhom_maze.py`.

Mọi con số dưới đây đo trực tiếp trên trình giả lập (đọc RAM: x = `0x6D*256+0x86`, độ cao `0x00CE`, trạng thái nhảy `0x001D`), không suy từ video. Độ cao `y` là đỉnh hình Mario lúc **đứng**: 64 = hành lang trên, 128 = hành lang giữa, 176 = hành lang dưới cùng / sàn.

## 1. Cơ chế mê cung (ROM + đo lại)

Bảng `LoopCmdPageNumber` / `LoopCmdYPosition` trong ROM có hai cổng cho thế giới 4. Trò chơi kiểm tra **một khung duy nhất**, khi màn hình cuộn tới cột đầu của trang. Nếu lúc đó Mario không đứng trên nền ở đúng độ cao, trò chơi lùi Mario 4 trang (1024 px) và lặp lại đoạn mê cung ở đúng các tọa độ cũ.

| Cổng | Trang | Mario ở x lúc kiểm tra | Phải đứng ở | Sai thì bị lùi về |
|---|---|---|---|---|
| 1 | 5 | ≈ 1000–1075 (tùy chỗ Mario đứng trên màn hình) | hành lang **trên**, y = 64 | x ≈ 0–54; có thể **âm** (x 16 bit tràn thành ~65530, `XPosWrapFix` xử lý) |
| 2 | 9 | ≈ 2010–2100 | hành lang **dưới cùng**, y = 176 | x ≈ 990–1080, ngay sau cổng 1 (cổng 1 **không** bị kiểm tra lại) |

Đã đo: ở cổng 1, đứng y = 176 thì bị lùi, y = 64 thì qua. Ở cổng 2, đứng y = 128 (hành lang giữa) và y = 64 (hành lang trên) đều bị lùi, y = 176 thì qua.

## 2. Các bẫy và chỗ kẹt (theo thứ tự trên đường đi)

1. **Hố dung nham đầu màn** (x ≈ 112–144 và 176–208). Chạy thẳng không nhảy sẽ chết ở x ≈ 138.
2. **Cổng 1: chỗ rẽ nằm rất xa trước chỗ kiểm tra.** Lối lên hành lang trên duy nhất là bậc nâng ở x ≈ 208–256, từ đó nhảy lên khối giữa (bắt đầu ở x ≈ 290). Từ sàn dưới, đỉnh khối giữa cao 112 px, không nhảy tới được. Vì vậy đã đi dưới từ x ≈ 296 trở đi thì chắc chắn bị lùi, dù kiểm tra mãi tới x ≈ 1000–1075 mới diễn ra. Bộ lập kế hoạch (nhìn trước 96 khung) đứng ở x ≈ 870–930 trên hành lang dưới thì không lần nào thoát được.
3. **Khe trên hành lang trên** (6 khe rộng 1 ô ở x ≈ 400–576). Rơi xuống là sai hành lang.
4. **Đang nhảy ở khung kiểm tra = sai, dù đúng hành lang.** Đứng đúng y = 64, các cú nhảy bắt đầu 18–32 khung (≈ 5–8 bước tác tử) trước khung kiểm tra đều bị lùi về. Nhảy sớm hơn hoặc muộn hơn thì qua. Với tác tử hay nhảy, bẫy này trông như "bị lùi ngẫu nhiên".
5. **Sàn dưới đoạn 2 dẫn vào dung nham** (x ≈ 1160–1408, rồi dung nham 1408–1440 và 1456–1520). Trong ≈ 800 lượt thăm dò ngẫu nhiên từ sau cổng 1, không lượt nào đứng được trên sàn dưới quá x ≈ 1428; các lượt đi xa nhất đều chết ở x ≈ 1415–1434.
6. **Cổng 2: lối vào hành lang dưới cùng là một lỗ rộng 1 ô, chỉ vào được bằng cách đi SANG TRÁI.** Lỗ nằm ở x ≈ 1518–1536 trên sàn giữa. Phía trên lỗ có khối chặn, bên trái là cột, nên không vào từ trái được (400 lượt thử từ bên trái đều hỏng). Đường đúng: từ bệ trên (x ≈ 1520–1568) rơi qua khe x ≈ 1568–1600 xuống sàn giữa (y = 128, x ≈ 1580), **đi trái ≈ 60 px** (≈ 10 bước tác tử "left" liên tiếp), rơi xuống y = 176 ở x ≈ 1518, rồi chạy phải dọc hành lang dưới cùng (cao 32 px) tới cổng 2.
7. **Túi cụt trên sàn giữa** (x ≈ 1536–1683, tường ở x ≈ 1683). Rơi xuống sàn giữa rồi chạy phải thì kẹt ở x ≈ 1666.
8. **Chướng ngại trong hành lang dưới cùng** ở x ≈ 1950–1970. Đi bộ chậm thì chết ở x = 1970, chạy (phải + B) thì qua.
9. **Bowser trên cầu** (x ≈ 2560–2780) rồi tới rìu. Từ sau cổng 2, bộ lập kế hoạch ngẫu nhiên tới rìu chỉ trong 20–55 giây, nên đây không phải nút thắt chính.

## 3. Vì sao cấu hình cũ (MazeLoopPenalty + NoProgressTruncation) khó học

Đơn vị dưới đây là phần thưởng sau trọng số `[1, 1, 2, 0.05, 0.05]`. Chạy bình thường được ≈ +0,33 mỗi bước, chết −1,67, phạt vòng lặp (10) −0,67.

- **Tín hiệu tới quá muộn.** Ở cổng 1, chỗ rẽ (x ≈ 200–300) cách chỗ kiểm tra ≈ 70–80 bước tác tử. Với γ = 0,9, phạt vòng lặp chỉ còn 0,9^75 ≈ 0,04% khi truyền về chỗ rẽ. Ở cổng 2 (rơi qua khe x ≈ 1568, kiểm tra x ≈ 2050) là ≈ 45–55 bước, còn ≈ 0,5%. Thực tế tác tử không thấy được phạt ở chỗ cần quyết định.
- **Đường sai trông "lời" hơn.** Hai hành lang cho cùng phần thưởng x mỗi bước cho tới khung kiểm tra. Ở cổng 2, nhảy qua khe rồi chạy tiếp hành lang trên được +0,33/bước, còn rơi xuống rồi đi trái thì **bị trừ** (≈ −2,0 cho 60 px đi lùi) và không được thưởng x thêm cho tới khi vượt lại x lớn nhất.
- **Thao tác đúng ở cổng 2 gần như không thể tình cờ gặp.** Cần ≈ 10 bước "left" liên tiếp đúng chỗ; chính sách ngẫu nhiên đều có xác suất ≈ (1/7)^10 ≈ 3·10⁻⁹ mỗi lần đi qua.

## 4. Cách giải: `MazeCorridorGuide` (chỉ khi huấn luyện)

Wrapper đọc độ cao và trạng thái nhảy từ RAM **chỉ để tính phần thưởng**. Đầu vào của mạng vẫn chỉ là khung hình (đúng Mục 3.5.2); script đánh giá chạy `eval_mode=True` nên không dùng wrapper này. Wrapper giữ nguyên `MazeLoopPenalty` và cắt lượt khi không tiến, rồi thêm ba phần:

1. **Thế năng hành lang** (Ng và cộng sự, 1999): Φ = bonus × số cổng [đã qua, hoặc đang trong vùng cổng và **đứng** ở hành lang đúng]. Phần thưởng cộng thêm là F = γΦ(s') − Φ(s).
   - Lên đúng hành lang được thưởng ngay ≈ +0,75 (bonus 25). Trên đường đi mẫu, điểm này rơi ở x = 333, sớm hơn khung kiểm tra 64 bước. Rời hành lang đúng hoặc bị lùi về thì mất 0,83. Nhảy trong hành lang không làm thế năng bật/tắt, vì hành lang xét theo lần đứng cuối.
   - Chết thì thế năng về 0, nên "vào đúng hành lang rồi chết" không có lời. Chạm rìu thì giữ nguyên. Ra vào hành lang liên tục thì lỗ (γ < 1).
2. **Hành lang sai đã hết đường rẽ không được thưởng x** (`wrong_from`): cổng 1 là hành lang dưới từ x = 360, cổng 2 là hành lang giữa/trên từ x = 1600. Đi tiếp ở đó chắc chắn bị lùi về, nên bỏ phần thưởng x dương là đúng với thực tế và không thể "cày".
3. **Đường vòng** (`detour`, cổng 2): trên sàn giữa x ∈ [1500, 1690), thành phần x bị đảo dấu. Đi trái về phía lỗ được thưởng như đi phải ở chỗ khác. Đi trái rồi lại phải trong vùng thì hai phần triệt tiêu.

Kiểm tra trên trình giả lập (đường đi mẫu `duong_di_mau_4_4.json`, 575 bước tác tử, phát lại qua đúng chuỗi `make_env` khi huấn luyện):

| Bước | x | Sự kiện | x-reward (sau định hình) |
|---|---|---|---|
| 97, 188, 298 | 14 / 32 / 45 | bị lùi ở cổng 1 (đi dưới, cố ý) | 0; phạt vòng lặp ở thành phần death −0,33 (sau trọng số −0,67) |
| 327 | 333 | đứng lên hành lang trên | +0,75 |
| 391 | 1101 | qua cổng 1 | |
| 446–457 | 1579 → 1519 | đi trái trên sàn giữa | +0,02 … +0,15 mỗi bước |
| 460 | 1518 | rơi vào hành lang dưới cùng | +0,67 |
| 518 | 2133 | qua cổng 2 | |
| 574 | 2766 | chạm rìu, `flag_get = True` | |

## 5. Cấu hình đề xuất cho 4-4

`env.maze_loop_penalty=10`, `env.maze_guide_bonus=25`, `env.max_no_progress_steps=400`, `algo.ent_coef=0.02`, transfer từ checkpoint 5-1, 8M bước (notebook đã đặt sẵn).

Theo dõi khi huấn luyện:
- Trong `evals.csv`, cụm x cuối lượt ≈ 0–1075 nghĩa là còn kẹt ở cổng 1.
- Cụm ≈ 1100–1700 thường là chết ở dung nham hoặc kẹt ở túi sàn giữa.
- Cụm ≈ 990–2100 kèm lượt dài nghĩa là đi vòng ở cổng 2.

## 6. Giới hạn

- Bảng cổng, `wrong_from` và `detour` là **riêng cho 4-4** (đo bằng tay trên trình giả lập). 7-4 và 8-4 có bảng ROM khác và chưa được đo.
- Đã chạy huấn luyện PPO đầy đủ với wrapper mới: `runs/4-4/v3_guide_from_1_1` (transfer từ 1-1, `maze_guide_bonus=25`, `maze_loop_penalty=15`, γ = 0,97), checkpoint 4.001.792 bước đạt `flag_rate` = 0,95 theo giao thức chấm (bản chạy lại 1,00). Chưa có lần chạy đối chứng không có `maze_guide_bonus` cùng cấu hình.
- Bẫy "đang nhảy ở khung kiểm tra" chỉ được dạy gián tiếp: mất thế năng và bị phạt vòng lặp ngay sau quyết định nhảy ≈ 5–8 bước, nằm trong tầm γ = 0,9.
