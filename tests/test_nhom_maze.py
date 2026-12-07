"""Kiểm tra MazeLoopPenalty (mẹo huấn luyện cho màn mê cung 4-4, 7-4, 8-4)."""
import gymnasium as gym
import numpy as np
import pytest

from mario_ppo.wrappers import MazeLoopPenalty


class _XEnv(gym.Env):
    """Môi trường giả: đi theo danh sách x cho trước; phần thưởng x = dx bị cắt về 0 khi dx < -5
    (giống mo-supermario-v0), các thành phần khác bằng 0."""

    observation_space = gym.spaces.Box(0, 255, (4,), np.uint8)
    action_space = gym.spaces.Discrete(2)
    reward_space = gym.spaces.Box(-np.inf, np.inf, (5,), np.float32)

    def __init__(self, xs, end_at=None):
        self.xs, self.end_at, self.i = xs, end_at, 0

    def reset(self, seed=None, options=None):
        self.i = 0
        return np.zeros(4, np.uint8), {}

    def step(self, action):
        self.i += 1
        prev = self.xs[self.i - 1] if self.i > 1 else self.xs[0]
        dx = self.xs[self.i] - prev if self.i > 0 else 0
        r = np.zeros(5, np.float32)
        r[0] = 0.0 if dx < -5 else dx
        term = self.end_at is not None and self.i >= self.end_at
        return np.zeros(4, np.uint8), r, term, False, {"x_pos": self.xs[self.i]}


def _run(xs, **kw):
    env = MazeLoopPenalty(_XEnv(xs, **kw.pop("env_kw", {})), **kw)
    env.reset()
    return [env.step(0) for _ in range(len(xs) - 1)], env


def test_loop_back_is_penalised_once_and_flagged():
    steps, env = _run([100, 300, 600, 100, 110], loop_penalty=15.0)
    deaths = [s[1][2] for s in steps]
    assert deaths[2] == pytest.approx(-15.0 * 5 / 150)
    assert deaths[0] == deaths[1] == deaths[3] == 0.0
    assert steps[2][4]["maze_loop"] is True and "maze_loop" not in steps[3][4]
    assert env.loops == 1


def test_walking_over_already_visited_x_gives_no_x_reward():
    # 0 -> 5 -> 10 (mốc 10), lùi về 6, đi lại 9, 10 (chưa vượt mốc), rồi 14 (vượt mốc)
    steps, _ = _run([0, 5, 10, 6, 9, 10, 14])
    xr = [s[1][0] for s in steps]
    assert xr[:2] == [5, 5]
    assert xr[2] == -4  # đi lùi vẫn bị trừ như cũ
    assert xr[3] == 0 and xr[4] == 0
    assert xr[5] == 4


def test_small_leftward_moves_are_not_loops():
    steps, env = _run([200, 190, 180, 175], loop_penalty=10.0)
    assert env.loops == 0 and all(s[1][2] == 0.0 for s in steps)


def test_terminal_step_is_untouched():
    steps, env = _run([500, 10], env_kw={"end_at": 1})
    assert steps[0][1][2] == 0.0 and env.loops == 0


def test_rejects_bad_arguments():
    with pytest.raises(ValueError):
        MazeLoopPenalty(_XEnv([0, 1]), loop_penalty=-1)
    with pytest.raises(ValueError):
        MazeLoopPenalty(_XEnv([0, 1]), loop_drop=0)


def test_make_env_enables_wrapper_only_in_training():
    from mario_ppo.env import make_env

    def has_wrapper(env):
        while hasattr(env, "env"):
            if isinstance(env, MazeLoopPenalty):
                return True
            env = env.env
        return False

    train_env = make_env("4-4", maze_loop_penalty=10)
    eval_env = make_env("4-4", maze_loop_penalty=10, eval_mode=True)
    try:
        assert has_wrapper(train_env) and not has_wrapper(eval_env)
    finally:
        train_env.close()
        eval_env.close()



# ---------------------------------------------------------------------------------------------------------
# MazeCorridorGuide: định hình thế năng dẫn Mario vào đúng hành lang trước mỗi cổng kiểm tra
# ---------------------------------------------------------------------------------------------------------

from mario_ppo.wrappers import MAZE_GATES, MazeCorridorGuide, MazeGate  # noqa: E402


class _XYEnv(_XEnv):
    """Như _XEnv nhưng có thêm độ cao Mario (info["mario_y"]; y nhỏ = phía trên màn hình) và cờ đang nhảy
    (info["mario_air"]). Mỗi điểm là (x, y) hoặc (x, y, đang_nhảy). Có thể nối thêm điểm giữa chừng
    (xem _push) để mô phỏng bị đưa ngược về."""

    def __init__(self, pts, end_at=None):
        pts = [tuple(p) + (False,) * (3 - len(p)) for p in pts]
        super().__init__([p[0] for p in pts], end_at)
        self.ys = [p[1] for p in pts]
        self.air = [p[2] for p in pts]

    def _info(self, info):
        return dict(info, x_pos=self.xs[self.i], mario_y=self.ys[self.i], mario_air=self.air[self.i])

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        return obs, self._info(info)

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        return obs, r, term, trunc, self._info(info)


# hai cổng giả, khoảng cách như 4-4: cổng 1 cần hành lang TRÊN (y < 112), cổng 2 cần hành lang DƯỚI
_GATES = (MazeGate(page=5, y=0x40, zone_start=200, check_x=(1030, 1080), pass_x=1090, split_y=112),
          MazeGate(page=9, y=0xB0, zone_start=1500, check_x=(2050, 2100), pass_x=2110, split_y=152))
_UNIT = 30.0 * 5 / 150
_G = 0.9


def _approx(v):
    return pytest.approx(v, abs=1e-5)  # phần thưởng véc-tơ là float32


def _guide(xys, bonus=30.0, gamma=_G):
    """Chạy hết `xys`; trả (các bước, phần định hình thêm vào thành phần x ở mỗi bước, env)."""
    env = MazeCorridorGuide(_XYEnv(xys), _GATES, bonus=bonus, gamma=gamma)
    env.reset()
    steps = [env.step(0) for _ in range(len(xys) - 1)]
    dx = [xys[i + 1][0] - xys[i][0] for i in range(len(xys) - 1)]
    base = [0 if d < -5 else d for d in dx]  # phần thưởng x gốc của _XEnv
    return steps, [float(s[1][0]) - b for s, b in zip(steps, base)], env


def _push(env, x, y, air=False):
    env.env.xs.append(x)
    env.env.ys.append(y)
    env.env.air.append(air)
    return env.step(0)


def test_guide_rewards_entering_the_right_corridor_at_once():
    # đi dưới (y=176) vào vùng, rồi nhảy lên hành lang trên (y=64)
    _, sh, _ = _guide([(150, 176), (220, 176), (230, 64), (240, 64)])
    assert sh[0] == _approx(0.0)
    assert sh[1] == _approx(_G * _UNIT)          # lên đúng hành lang: thưởng ngay
    assert sh[2] == _approx((_G - 1) * _UNIT)    # ở yên trên đó: chỉ còn phần chiết khấu nhỏ


def test_guide_wrong_corridor_gets_nothing_and_leaving_costs():
    _, sh, _ = _guide([(220, 176), (300, 176), (310, 64), (320, 176)])
    assert sh[0] == _approx(0.0)
    assert sh[2] == _approx(-_UNIT)


def test_guide_jumping_inside_a_corridor_does_not_flip_the_potential():
    # đứng hành lang trên (64), nhảy lên (y=20, đang nhảy), đáp lại: thế năng giữ nguyên suốt
    _, sh, _ = _guide([(220, 64), (230, 40, True), (240, 20, True), (250, 64)])
    assert all(v == _approx((_G - 1) * _UNIT) for v in sh)
    # nhảy từ hành lang dưới (176) lên cao (y=100) nhưng chưa đứng được trên hành lang trên: chưa thưởng
    _, sh, _ = _guide([(220, 176), (230, 100, True), (240, 176)])
    assert sh == [_approx(0.0), _approx(0.0)]


def test_guide_middle_corridor_is_wrong_at_gate2():
    # cổng 2 cần hành lang dưới cùng (176); hành lang giữa (128) cũng sai
    env = MazeCorridorGuide(_XYEnv([(1500, 64), (1600, 128), (1700, 176), (1800, 128)]), _GATES[1:],
                            bonus=30.0, gamma=_G)
    env.reset()
    sh = [float(env.step(0)[1][0]) - 100 for _ in range(3)]
    assert sh == [_approx(0.0), _approx(_G * _UNIT), _approx(-_UNIT)]


def test_guide_enter_leave_cycles_cannot_be_farmed():
    xys = [(250, 176)] + [(250 + i, 64 if i % 2 else 176) for i in range(1, 21)]
    _, sh, _ = _guide(xys)
    assert sum(sh) < 0


def test_guide_passing_a_gate_keeps_the_potential():
    # trên hành lang trên tới quá pass_x rồi xuống dưới: không bị trừ khi ra khỏi vùng cổng 1
    steps, sh, env = _guide([(1000, 64), (1070, 64), (1100, 64), (1150, 176)])
    assert env.passed == [True, False]
    assert all(v == _approx((_G - 1) * _UNIT) for v in sh)
    assert steps[-1][4]["maze_gates"] == 1


def test_guide_loopback_at_gate2_keeps_gate1_but_drops_gate2():
    env = MazeCorridorGuide(_XYEnv([(1080, 64), (1100, 64), (1600, 176), (2080, 176)]), _GATES,
                            bonus=30.0, gamma=_G)
    env.reset()
    for _ in range(3):
        env.step(0)
    assert env.passed == [True, False] and env.phi == _approx(2 * _UNIT)
    # cổng 2 bắn (sai hành lang hoặc đang nhảy): lùi 1024 px, về vùng cổng 1 ở hành lang dưới
    _, r, *_ = _push(env, 2080 - 1024, 176)
    assert env.passed == [True, False]   # trò chơi không kiểm tra lại cổng 1, nên vẫn giữ
    assert float(r[0]) == _approx(_G * _UNIT - 2 * _UNIT)


def test_guide_loopback_at_gate1_drops_everything():
    env = MazeCorridorGuide(_XYEnv([(900, 64), (1040, 64)]), _GATES, bonus=30.0, gamma=_G)
    env.reset()
    env.step(0)
    assert env.phi == _approx(_UNIT)
    _, r, *_ = _push(env, 1040 - 1021, 176)
    assert env.passed == [False, False] and env.phi == 0.0
    assert float(r[0]) == _approx(-_UNIT)  # mất thế năng ngay ở bước bị đưa ngược


def test_guide_terminal_and_missing_y():
    # không có y (Mario rơi xuống hố): không được tính là ở hành lang nào
    _, sh, _ = _guide([(220, 64), (230, None)])
    assert sh[0] == _approx(-_UNIT)


def test_guide_death_returns_the_potential_but_reaching_the_axe_keeps_it():
    class _Flag(_XYEnv):
        def step(self, action):
            obs, r, term, trunc, info = super().step(action)
            return obs, r, term, trunc, dict(info, flag_get=term)

    pts = [(220, 176), (230, 64), (240, 64)]
    for cls, expected in ((_XYEnv, -_UNIT), (_Flag, (_G - 1) * _UNIT)):
        env = MazeCorridorGuide(cls(pts, end_at=2), _GATES, bonus=30.0, gamma=_G)
        env.reset()
        env.step(0)
        _, r, term, *_ = env.step(0)
        assert term and float(r[0]) - 10 == _approx(expected)


_DETOUR_GATES = (MazeGate(page=9, y=0xB0, zone_start=1500, check_x=(2050, 2100), pass_x=2110, split_y=152,
                          detour=(1500, 1690, 112, 152)),)


def _detour_run(pts):
    env = MazeCorridorGuide(_XYEnv(pts), _DETOUR_GATES, bonus=30.0, gamma=_G)
    env.reset()
    return [float(env.step(0)[1][0]) for _ in range(len(pts) - 1)], env


def test_detour_rewards_walking_left_to_the_hole_on_the_middle_floor():
    # rơi xuống sàn giữa (y=128) ở x=1580, đi trái tới lỗ x~1520, rơi xuống hành lang dưới (y=176)
    rs, _ = _detour_run([(1585, 64), (1580, 128), (1560, 128), (1540, 128), (1522, 128), (1520, 176)])
    assert rs[1] == _approx(20 * 5 / 150) and rs[2] == _approx(20 * 5 / 150)   # đi trái: được thưởng
    assert rs[3] == _approx(18 * 5 / 150)
    assert rs[4] == _approx(-2 + _G * _UNIT)  # vào hành lang dưới: thưởng thế năng (x gốc không bị đảo)


def test_detour_is_not_farmable_and_only_on_the_middle_floor():
    rs, _ = _detour_run([(1600, 128), (1560, 128), (1600, 128)])
    assert sum(rs) == _approx(0.0)              # trái rồi phải trong vùng: triệt tiêu
    # (môi trường giả trả phần thưởng x gốc = dx chưa co giãn, như mo-supermario-v0 mỗi khung)
    rs, _ = _detour_run([(1600, 64), (1596, 64)])
    assert rs == [_approx(-4)]                   # hành lang trên: phần thưởng x gốc, không đảo
    rs, _ = _detour_run([(1700, 128), (1696, 128)])
    assert rs == [_approx(-4)]                   # ngoài vùng (x >= 1690): không đảo


def test_doomed_corridor_gets_no_progress_reward():
    gates = (MazeGate(page=5, y=0x40, zone_start=200, check_x=(1030, 1080), pass_x=1090, split_y=112,
                      wrong_from=360),)
    env = MazeCorridorGuide(_XYEnv([(300, 176), (304, 176), (400, 176), (404, 176), (402, 176), (404, 64)]),
                            gates, bonus=30.0, gamma=_G)
    env.reset()
    rs = [float(env.step(0)[1][0]) for _ in range(5)]
    assert rs[0] == _approx(4)          # trước wrong_from: còn lối lên, thưởng x bình thường
    assert rs[2] == _approx(0)          # hành lang dưới sau wrong_from: tiến không được gì
    assert rs[3] == _approx(-2)         # lùi vẫn bị trừ
    assert rs[4] == _approx(2 + _G * _UNIT)  # hành lang đúng: thưởng x + thế năng


def test_guide_rejects_bad_arguments():
    with pytest.raises(ValueError):
        MazeCorridorGuide(_XYEnv([(0, 0), (1, 0)]), _GATES, bonus=-1)
    with pytest.raises(ValueError):
        MazeCorridorGuide(_XYEnv([(0, 0), (1, 0)]), _GATES, gamma=0)


def test_gate_table_4_4_matches_rom():
    g1, g2 = MAZE_GATES["4-4"]
    assert (g1.page, g1.y, g1.upper) == (5, 0x40, True)    # cổng 1: hành lang TRÊN
    assert (g2.page, g2.y, g2.upper) == (9, 0xB0, False)   # cổng 2: hành lang DƯỚI
    for g in (g1, g2):
        assert g.zone_start < g.check_x[0] <= g.check_x[1] < g.pass_x
        assert g.on_right_side(g.y)
    # đo trên trình giả lập: cổng 2 lùi Mario khi đứng ở y = 128 hoặc y = 64
    assert not g1.on_right_side(176)
    assert not g2.on_right_side(128) and not g2.on_right_side(64)
    assert g1.pass_x <= g2.zone_start
    # cổng 2: túi sàn giữa (y = 128) ngay phải lỗ x ~ 1518..1536 phải đi trái
    assert g2.in_detour(1580, 128) and g2.in_detour(1520, 128)
    assert not g2.in_detour(1580, 64) and not g2.in_detour(1580, 176) and not g2.in_detour(1700, 128)
    assert g1.detour is None
    assert g1.doomed(600, 176) and not g1.doomed(600, 64) and not g1.doomed(250, 176)
    assert g2.doomed(1800, 64) and g2.doomed(1800, 128) and not g2.doomed(1800, 176)
    assert not g2.doomed(1550, 64)       # bệ trên x ~ 1520..1568 là một phần đường đúng


def test_make_env_enables_guide_only_in_training_and_only_for_maze_levels():
    from mario_ppo.env import make_env

    def find(env, cls):
        while hasattr(env, "env"):
            if isinstance(env, cls):
                return env
            env = env.env
        return None

    train_env = make_env("4-4", maze_guide_bonus=25)
    eval_env = make_env("4-4", maze_guide_bonus=25, eval_mode=True)
    try:
        guide = find(train_env, MazeCorridorGuide)
        assert guide is not None and guide.gates == MAZE_GATES["4-4"]
        assert find(eval_env, MazeCorridorGuide) is None
    finally:
        train_env.close()
        eval_env.close()
    with pytest.raises(ValueError):
        make_env("1-1", maze_guide_bonus=25)
