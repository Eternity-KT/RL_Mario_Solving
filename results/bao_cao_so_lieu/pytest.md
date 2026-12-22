# Kết quả `pytest` (Mục 6.1)

Lệnh: `.venv/Scripts/python.exe -m pytest -v` (Windows 11, Python 3.11.9, torch 2.15.0+cpu, pytest 9.2.0, chạy ngày 2026-12-22 trên commit `cd765b6` cộng các sửa đổi cùng ngày: NOOP theo seed, kiểm tra khóa cấu hình, resume).
Kết quả: **98 passed, 0 failed, 0 skipped**, chia thành 3 tiến trình pytest chạy song song. (Các lần trước: 90 passed trong 47,08 s trên commit `cc649c5`, 68 passed trên commit `1b2e82e`.) Bản đầy đủ: [`pytest_raw.txt`](pytest_raw.txt).

## Theo tệp kiểm thử

| Tệp | Chủ đề | Nguồn | Số test | Đạt | Trượt |
|---|---|---|---:|---:|---:|
| `tests/test_wrappers.py` | wrappers (`FrameSkip`, `GrayResize`, `ScalarizeReward`, cắt lượt khi kẹt) | đề (7) + nhóm thêm (4) | 11 | 11 | 0 |
| `tests/test_model.py` | model (`ActorCritic.forward` / `act`) | đề | 5 | 5 | 0 |
| `tests/test_gae.py` | GAE (`compute_gae`) | đề | 8 | 8 | 0 |
| `tests/test_ppo.py` | PPO (mất mát cắt, value loss, approxKL/clipfrac, `ppo_update`) | đề | 10 | 10 | 0 |
| `tests/test_pipeline.py` | pipeline đầu-cuối (`make_env`, huấn luyện tí hon, `evaluate`) | đề | 5 | 5 | 0 |
| `tests/test_nhom_wrappers.py` | wrappers — kiểm thử bổ sung của nhóm, NOOP theo seed | nhóm | 9 | 9 | 0 |
| `tests/test_nhom_ppo.py` | PPO — kiểm thử bổ sung của nhóm | nhóm | 11 | 11 | 0 |
| `tests/test_nhom_pipeline.py` | pipeline — resume, `init_from`, train và evaluate tái lập, khóa cấu hình lạ, … | nhóm | 13 | 13 | 0 |
| `tests/test_nhom_maze.py` | wrapper mê cung 4-4 (`MazeLoopPenalty`, `MazeCorridorGuide`) | nhóm | 22 | 22 | 0 |
| `tests/test_refactor_contracts.py` | hồi quy: GAE một bước, tệp kết quả | nhóm | 2 | 2 | 0 |
| `tests/test_gamma_series.py` | số liệu thí nghiệm γ | nhóm | 2 | 2 | 0 |
| **Tổng** | | | **98** | **98** | **0** |

Số test tính theo mục pytest thu thập (một hàm có `@pytest.mark.parametrize` được tính thành nhiều test).

## Bài kiểm tra công khai

- Tính trên các tệp đi kèm đề (`test_wrappers/model/gae/ppo/pipeline.py`, đúng như ở commit `c872028` khi nhận khung dự án): **35 test, đạt 35/35**
  (wrappers 7, model 5, GAE 8, PPO 10, pipeline 5).
- Nhóm đã bổ sung 4 test vào `tests/test_wrappers.py` (commit `cc243c1`): `test_frameskip_pools_reused_frames_until_truncation`
  và 3 test `test_no_progress_*` cho wrapper cắt lượt khi kẹt. Chúng không thuộc bộ công khai; 7 test gốc của tệp vẫn giữ nguyên tên.
- **Lưu ý trung thực:** bảng chấm điểm trong đề ghi số bài công khai là *wrappers 6, model 6, GAE 9, PPO 9* (30 bài), không khớp với
  số bài trong các tệp đi kèm khung (7 / 5 / 8 / 10). Có thể giảng viên chấm bằng một bộ test khác (bộ chấm riêng). Nhóm chỉ khẳng định được:
  toàn bộ test đi kèm khung và toàn bộ test nhóm tự viết đều đạt.

## Danh sách test công khai (theo tệp)

- **wrappers (7 gốc):** `test_frameskip_repeats_action_and_sums_vector_reward`, `test_frameskip_max_pools_last_two_frames`,
  `test_frameskip_stops_at_episode_end`, `test_grayresize_shape_dtype_and_brightness`, `test_grayresize_uses_luminance_not_channel_mean`,
  `test_scalarize_reward_dot_product_and_info`, `test_scalarize_reward_rejects_wrong_weight_count`.
- **model (5):** `test_forward_shapes`, `test_forward_accepts_other_action_counts_and_channels`,
  `test_act_samples_valid_actions_with_matching_logp_and_value`, `test_initial_policy_is_close_to_uniform`, `test_gradients_reach_every_parameter`.
- **GAE (8):** `test_two_step_terminal`, `test_two_step_truncated_bootstraps_from_final_obs`, `test_rollout_boundary_bootstraps_from_last_value`,
  `test_truncation_mid_rollout_cuts_recursion`, `test_terminal_mid_rollout_no_bootstrap`, `test_lambda_zero_is_td_error`,
  `test_lambda_one_full_episode_is_monte_carlo`, `test_shapes_and_independent_envs`.
- **PPO (10):** `test_clipped_policy_loss_hand_batch`, `test_clipped_policy_loss_never_above_unclipped_objective`, `test_value_loss_hand_batch`,
  `test_value_loss_clipped_variant`, `test_diagnostics_hand_batch`, `test_total_loss_hand_batch`, `test_total_loss_gradients_hand_batch`,
  `test_total_loss_normalised_advantages`, `test_ppo_update_improves_surrogate_and_reports_stats`, `test_ppo_update_kl_early_stop`.
- **pipeline (5):** `test_parse_level`, `test_make_env_observation_and_reward`, `test_eval_env_has_raw_reward_and_no_noops`,
  `test_train_smoke_writes_progress_and_checkpoints`, `test_evaluate_checkpoint_reports_flag_rate`.
