"""Behavioral contracts for GAE and the recorded training artifacts."""

import csv

import torch

from mario_ppo.ppo import compute_gae


def test_single_step_gae_distinguishes_terminal_cut_and_live_envs():
    rewards = torch.tensor([[2.0, 2.0, 2.0]], dtype=torch.float64)
    values = torch.ones_like(rewards)
    terminated = torch.tensor([[1.0, 0.0, 0.0]], dtype=rewards.dtype)
    truncated = torch.tensor([[0.0, 1.0, 0.0]], dtype=rewards.dtype)
    final_values = torch.tensor([[20.0, 4.0, 20.0]], dtype=rewards.dtype)
    last_value = torch.tensor([8.0, 8.0, 8.0], dtype=rewards.dtype)

    advantages, returns = compute_gae(
        rewards, values, terminated, truncated, final_values, last_value, 0.5, 0.95
    )

    torch.testing.assert_close(
        advantages, rewards.new_tensor([[1.0, 3.0, 5.0]]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        returns, rewards.new_tensor([[2.0, 4.0, 6.0]]), rtol=0, atol=0
    )


def test_training_artifact_contract(tmp_path):
    from mario_ppo.train import load_config, train

    run = tmp_path / "run"
    cfg = load_config([
        f"run_dir={run.as_posix()}",
        "device=cpu",
        "algo.num_envs=1",
        "algo.num_steps=8",
        "algo.num_minibatches=2",
        "algo.update_epochs=1",
        "algo.total_steps=16",
        "checkpoint_every=8",
        "eval_episodes=1",
        "eval_max_steps=10",
        "video=false",
    ])
    assert train(cfg) == run

    with (run / "progress.csv").open(newline="") as stream:
        rows = csv.DictReader(stream)
        assert rows.fieldnames == [
            "global_step", "sps", "lr", "policy_loss", "value_loss", "entropy",
            "approx_kl", "clipfrac", "minibatch_updates", "episodes",
            "ep_return", "ep_length", "x_pos", "flag_rate",
        ]
        progress = list(rows)
    assert [int(row["global_step"]) for row in progress] == [8, 16]
    assert [float(row["lr"]) for row in progress] == [cfg.algo.lr, cfg.algo.lr / 2]

    with (run / "evals.csv").open(newline="") as stream:
        rows = csv.DictReader(stream)
        assert rows.fieldnames == ["global_step", "flag_rate", "x_pos"]
        assert [int(row["global_step"]) for row in rows] == [8, 16]

    assert (run / "config.yaml").is_file()
    assert sorted(path.name for path in (run / "checkpoints").glob("*.pt")) == [
        "step_000000008.pt", "step_000000016.pt"
    ]
    checkpoint = torch.load(
        run / "checkpoints/step_000000016.pt", map_location="cpu", weights_only=False
    )
    assert set(checkpoint) == {"model", "optimizer", "global_step", "config"}
    assert checkpoint["global_step"] == 16
    assert checkpoint["config"]["algo"]["total_steps"] == 16
    assert checkpoint["optimizer"]["state"]

    # With zero updates remaining, the saved optimizer probes what was loaded.
    resumed = tmp_path / "resumed"
    cfg.run_dir = str(resumed)
    cfg.resume = str(run / "checkpoints/step_000000016.pt")
    cfg.eval_episodes = 0
    train(cfg)
    resumed_checkpoint = torch.load(
        resumed / "checkpoints/step_000000016.pt", map_location="cpu", weights_only=False
    )
    torch.testing.assert_close(
        resumed_checkpoint["optimizer"], checkpoint["optimizer"], rtol=0, atol=0
    )

    transferred = tmp_path / "transferred"
    cfg.run_dir = str(transferred)
    cfg.init_from, cfg.resume = cfg.resume, None
    cfg.algo.total_steps = 0
    train(cfg)
    transferred_checkpoint = torch.load(
        transferred / "checkpoints/step_000000000.pt", map_location="cpu", weights_only=False
    )
    assert transferred_checkpoint["global_step"] == 0
    assert transferred_checkpoint["optimizer"]["state"] == {}
    torch.testing.assert_close(
        transferred_checkpoint["model"], checkpoint["model"], rtol=0, atol=0
    )
