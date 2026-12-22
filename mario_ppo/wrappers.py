"""Wrapper Gymnasium cho mo-supermario-v0.

Phần CÓ SẴN (không cần sửa): chuyển hành động, sửa lỗi của môi trường gốc, xuất phát ngẫu nhiên, ghi khung hình.
Phần tiền xử lý: FrameSkip, GrayResize, ScalarizeReward. Có thể thêm wrapper riêng của nhóm ở cuối tệp
(ví dụ cắt lượt khi Mario đứng yên, thưởng khi chạm cờ, ...) và bật chúng trong env.py.
"""
import cv2
import gymnasium as gym
import numpy as np
from gym_super_mario_bros.actions import COMPLEX_MOVEMENT, RIGHT_ONLY, SIMPLE_MOVEMENT

# Các tập hành động có thể chọn qua cấu hình env.actions. Hành động 0 luôn là NOOP.
ACTION_SETS = {
    "right_only": RIGHT_ONLY,
    "simple": SIMPLE_MOVEMENT,
    "simple_down": SIMPLE_MOVEMENT + [["down"]],  # thêm DOWN để chui ống
    "complex": COMPLEX_MOVEMENT,
}

_BUTTON_BITS = {"right": 0x80, "left": 0x40, "down": 0x20, "up": 0x10,
                "start": 0x08, "select": 0x04, "B": 0x02, "A": 0x01, "NOOP": 0x00}


# ---------------------------------------------------------------------------------------------------------
# CÓ SẴN
# ---------------------------------------------------------------------------------------------------------

class ButtonActions(gym.ActionWrapper):
    """Discrete(256) (mặt nạ bit của tay cầm NES) -> Discrete(len(movements))."""

    def __init__(self, env, movements=SIMPLE_MOVEMENT):
        super().__init__(env)
        self._masks = [sum(_BUTTON_BITS[b] for b in combo) for combo in movements]
        self.action_space = gym.spaces.Discrete(len(self._masks))

    def action(self, action):
        return self._masks[int(action)]


class DeathPenaltyFix(gym.Wrapper):
    """Môi trường gốc kết thúc lượt ngay khi Mario bắt đầu chết, trước khi số mạng giảm, nên thành phần
    phần thưởng 'death' luôn bằng 0. Wrapper này trả lại phần phạt -25 (đã co giãn như các thành phần khác).
    Bọc trực tiếp môi trường gốc (trước FrameSkip)."""

    DEATH_INDEX = 2  # thứ tự mục tiêu: [x_pos, time, death, coin, enemy]

    def __init__(self, env):
        super().__init__(env)
        self.penalty = -25.0 * env.unwrapped.reward_space.shape[0] / 150.0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated and not info.get("flag_get", False):
            reward = np.array(reward, dtype=np.float32, copy=True)
            if reward[self.DEATH_INDEX] == 0.0:
                reward[self.DEATH_INDEX] = self.penalty
        return obs, reward, terminated, truncated, info


class XPosWrapFix(gym.Wrapper):
    """Tọa độ x 16 bit có thể tràn (lâu đài mê cung đưa Mario về bên trái x = 0), khiến môi trường trả một
    phần thưởng x khổng lồ trong một khung. Bỏ các bước nhảy x không thể có. Bọc môi trường gốc."""

    MAX_DX = 16

    def __init__(self, env):
        super().__init__(env)
        self.scale = env.unwrapped.reward_space.shape[0] / 150.0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if abs(reward[0]) > self.MAX_DX * self.scale:
            reward = np.array(reward, dtype=np.float32, copy=True)
            reward[0] = 0.0
        x = info.get("x_pos")
        if x is not None and x >= 0x8000:
            info = dict(info, x_pos=int(x) - 0x10000)
        return obs, reward, terminated, truncated, info


class RandomNoopStart(gym.Wrapper):
    """Mỗi lượt bắt đầu sau một số ngẫu nhiên 0..max_noops bước NOOP, để chính sách không học thuộc một
    nhịp thời gian duy nhất. Script đánh giá dùng cùng ý tưởng với các số NOOP cố định theo seed.

    Wrapper giữ bộ sinh số riêng, chỉ đặt lại khi reset(seed=...). Không dùng self.np_random: môi trường gốc
    tạo lại nó từ entropy hệ thống ở mỗi lần reset không có seed (autoreset), khiến hai lần huấn luyện cùng
    seed vẫn khác nhau."""

    NOOP = 0

    def __init__(self, env, max_noops):
        super().__init__(env)
        self.max_noops = max_noops
        self._rng = np.random.default_rng()

    def reset(self, **kwargs):
        if kwargs.get("seed") is not None:
            self._rng = np.random.default_rng(kwargs["seed"])
        obs, info = self.env.reset(**kwargs)
        for _ in range(int(self._rng.integers(0, self.max_noops + 1))):
            obs, _, terminated, truncated, info = self.env.step(self.NOOP)
            if terminated or truncated:
                return self.env.reset()
        return obs, info


class RecordFrames(gym.Wrapper):
    """Giữ mọi khung hình RGB của lượt hiện tại trong self.frames (để ghi video)."""

    def __init__(self, env):
        super().__init__(env)
        self.frames = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames = [obs.copy()]
        return obs, info

    def step(self, action):
        out = self.env.step(action)
        self.frames.append(out[0].copy())
        return out


# ---------------------------------------------------------------------------------------------------------
# Tiền xử lý
# ---------------------------------------------------------------------------------------------------------

class FrameSkip(gym.Wrapper):
    """Cho một quyết định của tác tử kéo dài qua nhiều khung hình NES.

    Dùng `FrameSkip(env, skip=4)` sau wrapper chuyển hành động. Gọi `reset()`
    để bắt đầu lượt, rồi `step(action)` cho mỗi quyết định của tác tử.
    """

    def __init__(self, env, skip=4):
        """Nhận môi trường `env` trả ảnh RGB và phần thưởng véc-tơ.

        `skip` là số khung tối đa cho mỗi hành động, mặc định là 4. Hàm lưu
        `skip` và trả về `None`, hoặc báo `ValueError` nếu `skip` không hợp lệ.
        """
        super().__init__(env)
        if not isinstance(skip, (int, np.integer)) or skip < 1:
            raise ValueError("skip must be a positive integer")
        self.skip = skip

    def step(self, action):
        """Nhận `action` hợp lệ trong `action_space` và lặp tối đa `skip` lần.

        Trả `(obs, total_reward, terminated, truncated, info)`. `obs` là ảnh
        lấy max theo từng pixel của hai khung cuối để giảm nhấp nháy sprite.
        Nếu chỉ chạy một khung, dùng ảnh của khung đó. `total_reward` là tổng
        véc-tơ `float32`. Hai cờ và `info` lấy từ khung cuối. Dừng lặp ngay
        khi một trong hai cờ bật.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        total_reward = np.array(reward, dtype=np.float32, copy=True)
        previous_obs = None
        for _ in range(1, self.skip):
            if terminated or truncated:
                break
            # Trình giả lập có thể ghi đè bộ đệm ảnh ở lần step tiếp theo.
            previous_obs = obs.copy()
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += np.asarray(reward, dtype=np.float32)
        if previous_obs is not None:
            obs = np.maximum(previous_obs, obs)
        return obs, total_reward, terminated, truncated, info


class GrayResize(gym.ObservationWrapper):
    """Giảm kích thước ảnh đầu vào của mạng bằng ảnh xám có kích thước cố định.

    Dùng `GrayResize(env, size=84)` trước khi xếp chồng khung hình. Gymnasium
    gọi `observation()` tự động khi `reset()` và `step()`.
    """

    def __init__(self, env, size=84):
        """Nhận môi trường `env` trả ảnh RGB và cạnh `size` tính bằng pixel.

        Khai báo `observation_space` là `Box` có shape `(size, size)`, kiểu
        `uint8`, giá trị từ 0 đến 255. Hàm khởi tạo trả về `None`.
        """
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(0, 255, (size, size), dtype=np.uint8)

    def observation(self, obs):
        """Nhận ảnh RGB `obs` kiểu `uint8`, shape `(H, W, 3)`.

        Trả ảnh xám `uint8` có shape `(size, size)`. OpenCV tính độ sáng từ
        ba kênh bằng `COLOR_RGB2GRAY` rồi thu nhỏ ảnh bằng `INTER_AREA`.
        """
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)


class ScalarizeReward(gym.Wrapper):
    """Gộp các mục tiêu của Mario thành một phần thưởng vô hướng cho PPO.

    Dùng `ScalarizeReward(env, weights=[1.0, 1.0, 2.0, 0.05, 0.05])` sau
    `FrameSkip` và các wrapper huấn luyện. Trọng số lần lượt ứng với tiến
    ngang, thời gian, chết, nhặt xu và hạ địch.
    """

    def __init__(self, env, weights):
        """Nhận môi trường `env` và véc-tơ một chiều `weights` có một trọng số cho mỗi mục tiêu.

        Lấy số mục tiêu từ `env.unwrapped.reward_space.shape[0]` hoặc dùng 5
        nếu thiếu `reward_space`. Hàm lưu trọng số dưới dạng `float32` và trả
        về `None`, hoặc báo `ValueError` nếu kích thước véc-tơ không hợp lệ.
        """
        super().__init__(env)
        reward_space = getattr(env.unwrapped, "reward_space", None)
        num_objectives = reward_space.shape[0] if reward_space is not None else 5
        self.weights = np.array(weights, dtype=np.float32)
        if self.weights.shape != (num_objectives,):
            raise ValueError(f"weights must be a vector of length {num_objectives}")

    def step(self, action):
        """Nhận `action` hợp lệ và chuyển véc-tơ phần thưởng thành tích vô hướng với `weights`.

        Trả `(obs, reward, terminated, truncated, info)`. `reward` là `float`
        của Python. `info["vector_reward"]` chứa bản sao véc-tơ `float32`
        để có thể xem đóng góp của từng mục tiêu.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        vector_reward = np.array(reward, dtype=np.float32, copy=True)
        scalar_reward = float(np.dot(self.weights, vector_reward))
        return obs, scalar_reward, terminated, truncated, dict(info, vector_reward=vector_reward)


# ---------------------------------------------------------------------------------------------------------
# Wrapper bổ sung của nhóm (tùy chọn) - thêm ở đây
# ---------------------------------------------------------------------------------------------------------

class NoProgressTruncation(gym.Wrapper):
    """Cắt lượt khi Mario bị kẹt và không tiến sang phải đủ lâu.

    Dùng `make_env("1-1", max_no_progress_steps=200)` để bật khi huấn luyện,
    hoặc đặt `max_no_progress_steps: 200` trong mục `env` của cấu hình YAML.
    """

    def __init__(self, env, max_steps=200):
        """Nhận môi trường `env` cung cấp `info["x_pos"]` khi chơi.

        `max_steps` là ngưỡng số bước tác tử liên tiếp thiếu tiến triển. Hàm
        khởi tạo bộ đếm và trả về `None`, hoặc báo `ValueError` nếu ngưỡng
        không phải số nguyên dương.
        """
        super().__init__(env)
        if not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        self.max_steps = max_steps
        self.steps_without_progress = 0
        self.max_x = None

    def reset(self, **kwargs):
        """Nhận tham số reset của môi trường, ví dụ `seed` hoặc `options`.

        Trả `(obs, info)` đầu lượt. Xóa bộ đếm và lấy mốc `x_pos` từ `info`
        nếu có. Nếu thiếu, dùng vị trí đầu tiên quan sát được khi chơi.
        """
        obs, info = self.env.reset(**kwargs)
        self.steps_without_progress = 0
        self.max_x = info.get("x_pos")
        return obs, info

    def step(self, action):
        """Nhận `action` hợp lệ và kiểm tra vị trí ngang sau một bước tác tử.

        Trả `(obs, reward, terminated, truncated, info)`. Khi `x_pos` vượt
        mốc trước quá 2 pixel, cập nhật mốc và đặt lại bộ đếm. Khi chạm ngưỡng
        `max_steps`, đặt `truncated=True`. Nếu môi trường đã báo kết thúc
        hoặc cắt lượt, trả nguyên hai cờ của môi trường.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        x = info.get("x_pos")
        if not (terminated or truncated) and x is not None:
            # mo-supermario-v0 chỉ trả x_pos từ bước đầu tiên.
            if self.max_x is None or x > self.max_x + 2:
                self.max_x = x
                self.steps_without_progress = 0
            else:
                self.steps_without_progress += 1
                truncated = self.steps_without_progress >= self.max_steps
        return obs, reward, terminated, truncated, info


class MazeLoopPenalty(gym.Wrapper):
    """Chống "cày" thưởng x trong màn mê cung (4-4, 7-4, 8-4).

    Khi Mario đi sai đường, trò chơi đưa Mario ngược về bên trái vài trăm pixel. Môi trường gốc bỏ qua
    bước tụt x này (phần thưởng x bị cắt về 0 khi dx < -5), nên Mario có thể đi vòng mãi và được thưởng x
    mỗi vòng. Wrapper này (chỉ dùng khi huấn luyện, đặt sau FrameSkip, trước ScalarizeReward):
      - chỉ giữ phần thưởng x dương khi Mario vượt mốc x lớn nhất của lượt (đi lại đoạn cũ không được gì);
      - khi x tụt hơn `loop_drop` pixel trong một bước (bị đưa ngược về), cộng phạt `-loop_penalty`
        (đơn vị gốc, cùng thang với phạt chết -25) vào thành phần 'death', và đặt info["maze_loop"]=True.
    """

    X_INDEX, DEATH_INDEX = 0, 2

    def __init__(self, env, loop_penalty=10.0, loop_drop=128):
        super().__init__(env)
        if loop_penalty < 0 or loop_drop <= 0:
            raise ValueError("loop_penalty must be >= 0 and loop_drop > 0")
        reward_space = getattr(env.unwrapped, "reward_space", None)
        n_obj = reward_space.shape[0] if reward_space is not None else 5
        self.penalty = -float(loop_penalty) * n_obj / 150.0  # cùng hệ số co giãn với DeathPenaltyFix
        self.loop_drop = loop_drop
        self.max_x = self.prev_x = None
        self.loops = 0

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.max_x = self.prev_x = info.get("x_pos")
        self.loops = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        x = info.get("x_pos")
        if x is None or terminated:
            return obs, reward, terminated, truncated, info
        reward = np.array(reward, dtype=np.float32, copy=True)
        if self.prev_x is not None and self.prev_x - x > self.loop_drop:
            reward[self.DEATH_INDEX] += self.penalty
            self.loops += 1
            info = dict(info, maze_loop=True)
        if self.max_x is not None and x <= self.max_x:
            reward[self.X_INDEX] = min(reward[self.X_INDEX], 0.0)
        self.max_x = x if self.max_x is None else max(self.max_x, x)
        self.prev_x = x
        return obs, reward, terminated, truncated, info


class MazeGate:
    """Một cổng kiểm tra đường trong lâu đài mê cung.

    Trò chơi kiểm tra MỘT khung duy nhất, khi màn hình cuộn tới cột đầu của trang `page` (lúc đó Mario ở
    x trong khoảng `check_x`, tùy Mario đứng chỗ nào trên màn hình): Mario phải ĐỨNG TRÊN NỀN (không đang
    nhảy/rơi) ở đúng độ cao `y` (RAM 0x00CE) của hành lang đúng; nếu không, trò chơi lùi Mario 4 trang
    (1024 pixel) và lặp lại đoạn mê cung ở đúng các tọa độ cũ.
      - `zone_start`..`pass_x`: đoạn x mà lựa chọn hành lang còn có ý nghĩa; tới `pass_x` là chắc chắn đã qua;
      - `split_y`: ranh giới độ cao giữa hành lang đúng và các hành lang sai (y nhỏ = phía trên màn hình);
      - `wrong_from` (tùy chọn): từ x này tới `pass_x`, ai đứng ở hành lang sai thì chắc chắn bị lùi về (không
        còn lối sang hành lang đúng), nên tiến sang phải ở đó không được thưởng x;
      - `detour` (tùy chọn) = (x_lo, x_hi, y_lo, y_hi): vùng mà đường đúng đi SANG TRÁI. Khi Mario đứng ở độ
        cao [y_lo, y_hi) và x trong [x_lo, x_hi), thành phần x của phần thưởng bị đảo dấu (đi trái được
        thưởng, đi phải bị trừ).
    """

    def __init__(self, page, y, zone_start, check_x, pass_x, split_y, wrong_from=None, detour=None):
        self.page, self.y = page, y
        self.zone_start, self.check_x, self.pass_x = zone_start, tuple(check_x), pass_x
        self.split_y = split_y
        self.upper = y < split_y  # hành lang đúng nằm phía trên split_y?
        self.wrong_from = wrong_from
        self.detour = tuple(detour) if detour is not None else None

    def on_right_side(self, y):
        return y < self.split_y if self.upper else y >= self.split_y

    def in_zone(self, x):
        return self.zone_start <= x < self.pass_x

    def doomed(self, x, y):
        """Mario đứng ở hành lang sai, đã qua chỗ còn rẽ được: chắc chắn bị lùi về ở cổng này."""
        return (self.wrong_from is not None and y is not None and self.wrong_from <= x < self.pass_x
                and not self.on_right_side(y))

    def in_detour(self, x, y):
        if self.detour is None or y is None:
            return False
        x_lo, x_hi, y_lo, y_hi = self.detour
        return x_lo <= x < x_hi and y_lo <= y < y_hi


# Lấy từ ROM SMB (bảng LoopCmdWorldNumber / LoopCmdPageNumber / LoopCmdYPosition) rồi đo lại trên trình
# giả lập (scripts/maze_map_4_4.py; bản đồ results/man_4_4/ban_do_me_cung_4_4.png; phân tích
# results/man_4_4/phan_tich_bay_4_4.md). y là độ cao lúc ĐỨNG: 64 = hành lang trên, 128 = giữa, 176 = dưới.
#   Cổng 1 (trang 5, kiểm tra ở x ~ 1000..1075): phải đứng ở hành lang TRÊN (y = 64). Lối lên duy nhất là
#     bậc nâng ở x ~ 200..250 rồi nhảy lên khối giữa (x >= 296); từ x ~ 576 khối giữa liền một dải nên ai
#     đi dưới thì chắc chắn bị lùi về x ~ 0..50. Hành lang trên có các khe (x ~ 400..576) rơi xuống là sai.
#   Cổng 2 (trang 9, kiểm tra ở x ~ 2010..2100): phải đứng ở hành lang DƯỚI CÙNG (y = 176). Lối vào duy nhất
#     là một lỗ rộng 1 ô ở x ~ 1518..1536 trên sàn giữa, chỉ vào được từ bên phải: rơi qua khe x ~ 1568..1600
#     xuống sàn giữa (y = 128), rồi ĐI SANG TRÁI ~ 60 px. Sàn giữa x ~ 1536..1683 là túi cụt (tường ở
#     x ~ 1683). Đi hành lang giữa hoặc trên tới cổng 2 thì bị lùi về x ~ 990..1080 (cổng 1 không bị kiểm tra
#     lại). Sàn dưới trước hố dung nham (x ~ 1160..1408) KHÔNG phải hành lang đúng: nó dẫn vào dung nham.
MAZE_GATES = {
    "4-4": (
        MazeGate(page=5, y=0x40, zone_start=200, check_x=(990, 1085), pass_x=1100, split_y=112,
                 wrong_from=360),
        MazeGate(page=9, y=0xB0, zone_start=1500, check_x=(2005, 2110), pass_x=2125, split_y=152,
                 wrong_from=1600, detour=(1500, 1690, 112, 152)),
    ),
}


class MazeCorridorGuide(gym.Wrapper):
    """Dẫn đường trong mê cung bằng định hình phần thưởng (chỉ dùng khi huấn luyện).

    Vấn đề: phạt vòng lặp (MazeLoopPenalty) chỉ đến ở khung kiểm tra, cách chỗ Mario thật sự chọn hành lang
    45..75 bước tác tử; với gamma = 0.9 tín hiệu còn lại ở chỗ rẽ chỉ khoảng 0.9^45 ~ 1% (0.9^75 ~ 0.04%).
    Wrapper này đưa tín hiệu về đúng chỗ rẽ:

    1. Thế năng hành lang (Ng và cộng sự, 1999): cộng F = gamma * Phi(s') - Phi(s) vào thành phần x, với
           Phi(s) = bonus * sum_g [ đã qua cổng g  hoặc  (x trong vùng của g và Mario đang ở hành lang đúng) ]
       - "đang ở hành lang nào" xét theo độ cao lần cuối Mario ĐỨNG TRÊN NỀN, nên nhảy trong hành lang không
         làm thế năng bật/tắt; rơi xuống hố (y_viewport != 1) thì mất;
       - lên / xuống đúng hành lang: nhận ngay ~ +bonus; rời hành lang đúng: -bonus; ra vào liên tục bị lỗ;
       - qua cổng: giữ nguyên thế năng (không bị trừ khi ra khỏi vùng);
       - bị đưa ngược về (sai hành lang, hoặc đúng hành lang nhưng đang nhảy ở khung kiểm tra): mất thế năng
         của cổng đó và các cổng sau; cổng trước vẫn giữ, vì trò chơi không kiểm tra lại cổng đã qua;
       - chết: thế năng về 0 (trả lại toàn bộ phần đã ứng trước), nên "vào đúng hành lang rồi chết" không có
         lời; chạm rìu (flag_get) thì giữ nguyên.
    2. Hành lang sai đã hết đường rẽ (`MazeGate.wrong_from`): tiến sang phải không được thưởng x (chỉ giữ phần
       âm), vì đi tiếp chỉ dẫn tới khung kiểm tra và bị lùi về. Nếu không, với gamma = 0.9 tác tử thấy đi
       thẳng hành lang sai "lời" hơn rẽ vào đường đúng (ví dụ nhảy qua khe x ~ 1568 thay vì rơi xuống).
    3. Đường vòng (`MazeGate.detour`): trong vùng mà đường đúng đi sang trái, thành phần x bị đảo dấu (thay
       cho phần thưởng x gốc, kể cả khi MazeLoopPenalty đã cắt nó), để thao tác "đi lùi tới lỗ" không bị phạt.
       Đi trái rồi lại đi phải trong vùng thì hai phần triệt tiêu, nên không "cày" được.

    Đọc độ cao và trạng thái nhảy từ RAM (0x00CE, 0x001D, 0x00B5) CHỈ để tính phần thưởng; đầu vào của mạng
    vẫn chỉ là khung hình. Đặt sau FrameSkip (và sau MazeLoopPenalty nếu có), trước ScalarizeReward.
    """

    X_INDEX = 0
    LOOP_DROP = 512  # vòng lặp lùi Mario 1024 pixel; các bước lùi bình thường nhỏ hơn nhiều

    def __init__(self, env, gates, bonus=25.0, gamma=0.9):
        super().__init__(env)
        if bonus < 0 or not 0 < gamma <= 1:
            raise ValueError("bonus must be >= 0 and gamma in (0, 1]")
        reward_space = getattr(env.unwrapped, "reward_space", None)
        n_obj = reward_space.shape[0] if reward_space is not None else 5
        self.scale = n_obj / 150.0  # hệ số co giãn của môi trường gốc
        self.unit = float(bonus) * self.scale
        self.gates = tuple(gates)
        self.gamma = float(gamma)
        self.passed = [False] * len(self.gates)
        self.phi = 0.0
        self.prev_x = self.stand_y = None

    def _read_y(self, info):
        """(độ cao Mario, có đang đứng trên nền không); độ cao None khi Mario rơi xuống hố."""
        ram = getattr(self.env.unwrapped, "ram", None)
        if ram is not None:
            if ram[0xB5] != 1:
                return None, False
            return int(ram[0xCE]), int(ram[0x1D]) == 0
        return info.get("mario_y"), not info.get("mario_air", False)  # môi trường giả trong bài kiểm tra

    def _track_y(self, info):
        y, grounded = self._read_y(info)
        if y is None:
            self.stand_y = None
        elif grounded:
            self.stand_y = y

    def _potential(self, x):
        total = 0
        for g, gate in enumerate(self.gates):
            if self.passed[g] or (gate.in_zone(x) and self.stand_y is not None and gate.on_right_side(self.stand_y)):
                total += 1
        return total * self.unit

    def _update_gates(self, x):
        if self.prev_x is not None and self.prev_x - x > self.LOOP_DROP:
            # cổng vừa kiểm tra là cổng có check_x gần prev_x nhất; nó và mọi cổng sau coi như chưa qua
            fired = min(range(len(self.gates)), key=lambda g: abs(sum(self.gates[g].check_x) / 2 - self.prev_x))
            for g in range(fired, len(self.gates)):
                self.passed[g] = False
        for g, gate in enumerate(self.gates):
            if x >= gate.pass_x:
                self.passed[g] = True

    def _in_detour(self, x, y):
        return any(not self.passed[g] and gate.in_detour(x, y) for g, gate in enumerate(self.gates))

    def _doomed(self, x, y):
        return any(not self.passed[g] and gate.doomed(x, y) for g, gate in enumerate(self.gates))

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.passed = [False] * len(self.gates)
        self.stand_y = self.prev_x = None
        self._track_y(info)
        x = info.get("x_pos")
        if x is not None:
            self._update_gates(x)  # trường hợp lượt bắt đầu giữa màn
        self.prev_x = x
        self.phi = self._potential(x) if x is not None else 0.0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        x = info.get("x_pos")
        if x is None:
            return obs, reward, terminated, truncated, info
        prev_x, prev_stand = self.prev_x, self.stand_y
        self._update_gates(x)
        self._track_y(info)
        detour = (prev_x is not None and abs(x - prev_x) <= self.LOOP_DROP
                  and self._in_detour(prev_x, prev_stand) and self._in_detour(x, self.stand_y))
        doomed = not detour and self._doomed(x, self.stand_y)
        died = terminated and not info.get("flag_get", False)
        phi = 0.0 if died else self._potential(x)
        shaping = self.gamma * phi - self.phi
        self.phi, self.prev_x = phi, x
        if shaping or detour or (doomed and reward[self.X_INDEX] > 0):
            reward = np.array(reward, dtype=np.float32, copy=True)
            if detour:
                reward[self.X_INDEX] = -(x - prev_x) * self.scale
            elif doomed:
                reward[self.X_INDEX] = min(reward[self.X_INDEX], 0.0)
            reward[self.X_INDEX] += shaping
        info = dict(info, maze_gates=int(sum(self.passed)))
        return obs, reward, terminated, truncated, info
