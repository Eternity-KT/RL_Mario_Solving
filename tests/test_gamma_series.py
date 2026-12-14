import numpy as np

from scripts._gamma_series import read, smooth


def test_read_keeps_first_rollout_after_requested_step_within_margin(tmp_path):
    log = tmp_path / "progress.csv"
    log.write_text("global_step,value_loss\n100,1.0\n101,2.0\n102,3.0\n", encoding="utf-8")

    assert read(log, 100) == [
        {"global_step": "100", "value_loss": "1.0"},
        {"global_step": "101", "value_loss": "2.0"},
    ]


def test_smooth_preserves_trailing_window_padding_and_missing_values():
    values = np.array([2.0, 4.0, np.nan, 8.0, 10.0])

    np.testing.assert_array_equal(smooth(values, 2), [2.0, 3.0, np.nan, np.nan, 9.0])
    assert smooth(values, 1) is values
    assert smooth(values, 6) is values
