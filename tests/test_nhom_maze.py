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
