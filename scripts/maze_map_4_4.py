"""Vẽ bản đồ màn 4-4 kèm các "bẫy quay vòng" (cổng kiểm tra mê cung) để đưa vào phần phân tích thất bại.

Phát lại một đường đi mẫu (chỉ số hành động 'simple' theo từng bước tác tử, mã hóa RLE; mỗi bước = 4 khung
NES) trên trình giả lập, ghép các khung hình thành một ảnh toàn màn, rồi đánh dấu theo MAZE_GATES
(mario_ppo/wrappers.py):
  - quỹ đạo Mario (vàng = đứng trên nền, tím = đang nhảy/rơi; các vòng bị lùi về vẽ chồng lên nhau);
  - với mỗi cổng: hành lang đúng (xanh) / sai (đỏ) trong vùng dẫn đường, đoạn hành lang sai đã hết đường rẽ
    (gạch chéo đỏ), vùng đi lùi (cam) và khung trắng = khoảng x mà trò chơi có thể kiểm tra.
Đường đi mẫu chỉ dùng để VẼ bản đồ và kiểm tra wrapper, không dùng khi huấn luyện hay đánh giá.

Ngoài ra `--verify` chạy lại hai thí nghiệm xác nhận cơ chế kiểm tra của trò chơi:
  1. ở cổng 1, đi hành lang dưới (y=176) thì bị đưa ngược về ~1021 px;
  2. ở đúng hành lang trên (y=64) nhưng đang nhảy đúng khung kiểm tra thì CŨNG bị đưa ngược về.

Ví dụ:
    python scripts/maze_map_4_4.py --path results/man_4_4/duong_di_mau_4_4.json --out results/man_4_4/ban_do_me_cung_4_4.png
    python scripts/maze_map_4_4.py --verify
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

R, A, B = 0x80, 0x01, 0x02  # nút NES: phải, nhảy (A), chạy (B)


class Nes:
    """Bước từng khung NES trên môi trường gốc của 4-4 và đọc RAM."""

    def __init__(self, level=(4, 4)):
        import mo_gymnasium as mo
        from nes_py import nes_env
        self._lib = nes_env._LIB
        self.env = mo.make("mo-supermario-v0", target=level)
        self.env.reset()
        self.u = self.env.unwrapped
        self.ram = self.u.ram

    def x(self):
        x = int(self.ram[0x6D]) * 256 + int(self.ram[0x86])
        return x - 0x10000 if x >= 0x8000 else x  # bị đưa ngược về có thể làm x âm

    def state(self):
        r = self.ram
        return {"x": self.x(), "y": int(r[0xCE]), "airborne": int(r[0x1D]) != 0,
                "page": int(r[0x0725]), "check_pending": bool(r[0x0745])}

    def screen_left(self):
        return int(self.ram[0x071A]) * 256 + int(self.ram[0x071C])

    def dead(self):
        return self.ram[0x0E] in (0x06, 0x0B) or self.ram[0xB5] > 1

    def won(self):
        return self.ram[0x0770] == 2 or self.u._is_stage_over

    def step(self, buttons):
        self.u.controllers[0][:] = buttons
        self._lib.Step(self.u._env)

    def close(self):
        self.env.close()


def rle_decode(pairs):
    return [int(b) for b, n in pairs for _ in range(int(n))]


def route_frames(path_json):
    """Đọc đường đi mẫu (RLE chỉ số hành động theo bước tác tử) -> danh sách nút bấm theo từng khung NES."""
    from mario_ppo.wrappers import _BUTTON_BITS, ACTION_SETS
    doc = json.loads(Path(path_json).read_text(encoding="utf-8"))
    masks = [sum(_BUTTON_BITS[b] for b in combo) for combo in ACTION_SETS[doc["actions"]]]
    return [masks[a] for a in rle_decode(doc["actions_rle"]) for _ in range(int(doc["frame_skip"]))]


def step_checked(nes, buttons):
    """Một khung; trả 'pass' / 'loopback' nếu khung này chạy cổng kiểm tra, ngược lại None."""
    before = nes.state()
    nes.step(buttons)
    if before["check_pending"] and not nes.ram[0x0745]:
        return ("loopback" if before["x"] - nes.x() > 256 else "pass"), before
    return None, before


def verify():
    """Hai thí nghiệm ở cổng 1 với một bộ điều khiển đơn giản: chạy phải, nhảy theo chu kỳ 40 khung."""
    policy = lambda t: R | B | (A if t % 40 < 20 else 0)  # noqa: E731
    nes = Nes()
    print("1) Chạy phải + nhảy theo chu kỳ từ đầu màn:")
    for t in range(1600):
        kind, before = step_checked(nes, policy(t))
        if kind:
            print(f"   khung {t}: cổng trang {before['page']} x={before['x']} y={before['y']} "
                  f"đang_nhảy={before['airborne']} -> {kind} (x sau = {nes.x()})")
    nes.close()

    print("2) Đúng hành lang trên, nhảy ở các thời điểm khác nhau ngay trước khung kiểm tra:")
    nes = Nes()
    for t in range(1525):
        nes.step(policy(t))
    nes.u._backup()
    for k in range(0, 36, 4):
        nes.u._restore()
        for j in range(80):
            kind, before = step_checked(nes, R | B | (A if k <= j < k + 18 else 0))
            if kind:
                print(f"   nhảy sớm {k:2d} khung: lúc kiểm tra y={before['y']} đang_nhảy={before['airborne']} -> {kind}")
                break
    nes.close()


def draw_map(path_json, out):
    import cv2

    from mario_ppo.wrappers import MAZE_GATES

    nes = Nes()
    width = 256 * 12
    canvas = np.zeros((240, width, 3), np.uint8)
    painted, path, events = 0, [], []
    for a in route_frames(path_json):
        kind, before = step_checked(nes, a)
        if kind:
            events.append((kind, before))
        left = nes.screen_left()
        if 0 <= left and left + 256 > painted and left + 256 <= width:
            lo = max(painted, left)
            canvas[:, lo:left + 256] = nes.u.screen[:, lo - left:256]
            painted = left + 256
        s = nes.state()
        path.append((s["x"], s["y"], s["airborne"]))
        if nes.won() or nes.dead():
            break
    result = "chạm rìu" if nes.won() else ("chết" if nes.dead() else "hết đường đi mẫu")
    nes.close()

    img = canvas[:, :painted].copy()
    overlay = img.copy()
    green, red, orange = (0, 200, 0), (230, 0, 0), (255, 150, 0)
    for gate in MAZE_GATES["4-4"]:
        cut = gate.split_y + 32  # y là đỉnh hình Mario lúc đứng; chân Mario thấp hơn 32 px
        top, bottom = (40, cut), (cut, 207)
        for (y0, y1), right in ((top, gate.upper), (bottom, not gate.upper)):
            cv2.rectangle(overlay, (gate.zone_start, y0), (gate.pass_x, y1), green if right else red, -1)
        if gate.detour:
            x_lo, x_hi, y_lo, y_hi = gate.detour
            cv2.rectangle(overlay, (x_lo, y_lo + 16), (x_hi, y_hi + 32), orange, -1)
    img = cv2.addWeighted(overlay, 0.22, img, 0.78, 0)
    for gate in MAZE_GATES["4-4"]:
        if gate.wrong_from is not None:
            cut = gate.split_y + 32
            y0, y1 = (cut, 207) if gate.upper else (40, cut)
            for xh in range(gate.wrong_from, gate.pass_x, 12):
                cv2.line(img, (xh, y1), (min(xh + 12, gate.pass_x), y0 + (y1 - y0) // 2), (255, 60, 60), 1)
    for k in range(1, len(path)):
        (xa, ya, _), (xb, yb, air) = path[k - 1], path[k]
        if abs(xb - xa) < 64:
            cv2.line(img, (xa + 8, ya + 24), (xb + 8, yb + 24), (255, 0, 255) if air else (255, 220, 0), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, gate in enumerate(MAZE_GATES["4-4"], 1):
        cx0, cx1 = gate.check_x
        cv2.rectangle(img, (cx0, 40), (cx1, 207), (255, 255, 255), 1)
        side = "TREN y=64" if gate.upper else "DUOI CUNG y=176"
        cv2.putText(img, f"CONG {i}: dung yen o hanh lang {side}", (cx0 - 150, 228), font, 0.33,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "sai / dang nhay -> lui 1024 px", (cx0 - 150, 238), font, 0.33, (255, 140, 140), 1,
                    cv2.LINE_AA)
        if gate.detour:
            cv2.putText(img, "di TRAI vao lo", (gate.detour[0], 104), font, 0.33, orange, 1, cv2.LINE_AA)
    for xm in range(0, painted, 128):
        cv2.line(img, (xm, 208), (xm, 214), (255, 255, 255), 1)
        cv2.putText(img, str(xm), (xm + 2, 216), font, 0.3, (255, 255, 255), 1, cv2.LINE_AA)

    rows = 3
    seg = (painted + rows - 1) // rows
    parts = [img[:, k * seg:(k + 1) * seg] for k in range(rows)]
    parts = [np.pad(p, ((0, 8), (0, seg - p.shape[1]), (0, 0))) for p in parts]
    sheet = cv2.resize(np.vstack(parts), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print(f"{out}: {painted} px, đường đi mẫu: {result}")
    for kind, st in events:
        print(f"  cổng trang {st['page']}: x={st['x']} y={st['y']} đang_nhảy={st['airborne']} -> {kind}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--path", default="results/man_4_4/duong_di_mau_4_4.json")
    p.add_argument("--out", default="results/man_4_4/ban_do_me_cung_4_4.png")
    p.add_argument("--verify", action="store_true", help="chỉ chạy hai thí nghiệm xác nhận cổng 1")
    args = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252 không in được tiếng Việt
    if args.verify:
        verify()
    else:
        draw_map(args.path, args.out)


if __name__ == "__main__":
    main()
