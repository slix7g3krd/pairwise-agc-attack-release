"""AGC 六项修复的数值行为自检。

原始 tests/test_agc_attack_release.py 只验证 15 个入口可调用；这里从题目
描述的实际问题出发，检查时间换算、跨块 RMS、限幅余量、声道独立性、
离线预热和采样率重建。
"""

import math

import media.agc_attack_release as agc


def test_time_is_converted_in_physical_seconds():
    rep = agc.time_in_seconds(1)
    assert rep["ok"]
    assert rep["samples"]["release_48k"] == round(rep["release_seconds"] * 48000)
    assert rep["samples"]["release_44_1k"] == round(rep["release_seconds"] * 44100)
    assert rep["same_physical_duration_at_rates"]
    # 44.1k 正确采样预算正好是 48k 的 0.91875，对应约一成差异。
    assert rep["release_rate_ratio_44100_over_48000"] == 44100 / 48000


def test_rms_window_accumulates_across_blocks_and_matches_offline():
    rep = agc.accumulate_across_blocks(1)
    assert rep["ok"]
    assert rep["max_offline_error"] < 1e-12
    assert rep["retains_previous_block_samples"]
    assert rep["block_local_has_boundary_drop"]

    # 任意切块的有状态流式结果必须与离线 trailing window 一致。
    samples = [0.03 * ((i * 37) % 11 - 5) for i in range(3000)]
    meter = agc.CrossBlockRMS(window_samples=512)
    streamed = []
    for start in (0, 137, 400, 1999):
        end = {0: 137, 137: 400, 400: 1999, 1999: 3000}[start]
        for x in samples[start:end]:
            streamed.append(meter.update(x)[0])
    offline = agc.offline_rms(samples, 512)
    assert max(abs(a - b) for a, b in zip(streamed, offline)) < 1e-10


def test_target_leaves_limiter_headroom():
    rep = agc.target_headroom(1)
    assert rep["ok"]
    assert rep["old_limiter_hits"] > 1000
    assert rep["new_limiter_hits"] == 0
    assert rep["integrated_limiter_hits"] == 0
    assert rep["new_output_peak"] <= rep["safe_ceiling_linear"] + 1e-12
    assert rep["old_thd_percent"] > 5.0
    assert rep["new_thd_percent"] < 0.001
    assert rep["harmonic_distortion_reduced"]


def test_gain_is_independent_per_channel():
    rep = agc.gain_per_channel(1)
    assert rep["ok"]
    assert rep["gains_are_not_shared"]
    assert rep["loud_left_gets_lower_gain_first_half"]
    assert rep["loud_right_gets_lower_gain_second_half"]
    assert rep["channel_isolation_error"] == 0.0


def test_offline_prewarm_matches_realtime():
    rep = agc.offline_prewarm(1)
    assert rep["ok"]
    assert rep["prewarm_seconds"] == 2.0
    assert rep["prewarm_samples"] == 96000
    assert rep["offline_realtime_max_error"] == 0.0
    assert rep["skipping_prewarm_changes_opening"]


def test_state_rebuilds_with_sample_rate():
    rep = agc.rebuild_on_rate(1)
    assert rep["ok"]
    assert rep["old_sample_rate"] == 48000
    assert rep["new_sample_rate"] == 44100
    assert rep["new_window_samples"] == round(rep["window_seconds"] * 44100)
    assert rep["window_rebuilt_for_rate"]
    assert rep["release_time_unchanged"]
    assert rep["output_finite_after_rebuild"]


def test_streaming_is_block_size_invariant():
    error = agc.block_invariance_check({"sample_rate": 16000, "channels": 1}, chunk_size=127)
    assert error == 0.0


def test_process_render_export_and_reports_are_safe():
    processed = agc.process([0.1 * math.sin(i / 7) for i in range(2048)], 44100)
    assert len(processed) == 2048
    assert all(math.isfinite(x) for x in processed)

    rendered = agc.render([[0.1] * 1024, [0.2] * 1024], 44100, prewarm=False)
    assert len(rendered) == 2
    assert [len(ch) for ch in rendered] == [1024, 1024]

    exported = agc.export(1)
    assert exported["exported"]
    assert exported["wav_size_bytes"] > 44
    assert exported["ok"]

    validation = agc.validate_agc(1)
    assert validation["ok"]
    assert validation["bad_config_rejected"]

    fallback = agc.fallback(1)
    assert fallback["all_safe"]
    assert fallback["case_count"] >= 4

    audit = agc.audit(1)
    assert audit["blocks"] > 0
    assert len(audit["events"]) == audit["blocks"]

    deterministic = agc.determinism(1)
    assert deterministic["identical"]

    metrics = agc.metrics(1)
    assert all(metrics["checks"].values()), metrics["checks"]
    assert metrics["all_requirements_met"]
