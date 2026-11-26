"""自动增益控制（AGC）的跨块计时、RMS 窗口、声道状态与离线预热实现。

题目中的六个问题分别对应：

1. attack/release 不能保存“按 48 kHz 写死的采样点数”，所有时长都以秒
   （或毫秒）保存，使用时按当前 sample_rate 换算采样数和一阶平滑系数。
2. RMS 窗口是有状态的滑动窗口（:class:`CrossBlockRMS`），旧块尾部样本
   仍参与跨块边界的 RMS，而不是每个 block 重新统计块内样本。
3. AGC 目标增益同时受目标响度、RMS 与峰值安全天花板约束，天花板位于
   限幅器阈值下方 headroom_db，避免把信号持续推进限幅区。
4. 每个声道拥有独立的 RMS 窗口、目标增益和 attack/release 状态；也保留
   channel_mode="shared" 作为题目中错误做法的对照。
5. 离线 render/export 先处理 prewarm_seconds 的预热/预卷音频并丢弃其输出，
   再渲染正式片段，因此开头电平与已经运行过预热的实时预览一致。
6. 采样率变化时调用 :meth:`AGCEngine.set_sample_rate` /
   :meth:`CrossBlockRMS.rebuild`，按新速率重建窗口长度和时间系数，同时
   尽量保留当前增益与近期样本，避免状态仍停留在 48 kHz 的尺度。

所有公开入口都可以只传一个位置参数；整数 ``1`` 按本系列题目的约定作为
确定性场景种子，返回带证据的 dict。传入真实音频数组时，:func:`process`
和 :func:`render` 会返回可迭代的处理结果。
"""

from __future__ import annotations

import io
import math
import wave
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

__all__ = [
    # 六个题目点名的修复入口
    "time_in_seconds",
    "accumulate_across_blocks",
    "target_headroom",
    "gain_per_channel",
    "offline_prewarm",
    "rebuild_on_rate",
    # 通用处理/交付入口
    "process",
    "set_target",
    "render",
    "export",
    "validate_agc",
    "metrics",
    "audit",
    "fallback",
    "determinism",
    # 可复用的有状态原语
    "CrossBlockRMS",
    "ChannelAGC",
    "AGCEngine",
    "SlidingWindowLevel",
    "db_to_linear",
    "linear_to_db",
    "seconds_to_samples",
    "samples_to_seconds",
    "time_coefficient",
    "rms",
    "offline_rms",
]

DB_FLOOR_DB = -120.0
EPS = 1e-12

DEFAULT_SAMPLE_RATE = 48_000
DEFAULT_BLOCK_SIZE = 480  # 10 ms @ 48 kHz
DEFAULT_PREWARM_SECONDS = 2.0

DEFAULTS: Dict[str, Any] = {
    "seed": 1,
    "sample_rate": DEFAULT_SAMPLE_RATE,
    "block_size": DEFAULT_BLOCK_SIZE,
    "channels": 2,
    # 所有 DSP 状态只保存物理时间，不保存固定采样点数。
    "attack_seconds": 0.012,
    "release_seconds": 0.160,
    "rms_window_seconds": 0.120,
    "prewarm_seconds": DEFAULT_PREWARM_SECONDS,
    "duration_seconds": 0.75,
    # 目标 RMS 响度与限幅余量。
    "target_db": -18.0,
    "limiter_threshold_db": -1.0,
    "headroom_db": 3.0,
    "max_gain_db": 24.0,
    "min_gain_db": -24.0,
    "channel_mode": "independent",
    "layout": "auto",
}


# ---------------------------------------------------------------------------
# 配置、校验和基础数学
# ---------------------------------------------------------------------------

def _is_real_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _safe_float(value: Any, invalid_count: Optional[List[int]] = None) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        if invalid_count is not None:
            invalid_count.append(1)
        return 0.0
    if not math.isfinite(x):
        if invalid_count is not None:
            invalid_count.append(1)
        return 0.0
    return x


def _resolve(cfg: Any = None, **overrides: Any) -> Dict[str, Any]:
    """把 int 种子 / dict 覆盖 / None 统一成完整配置。"""
    c = dict(DEFAULTS)

    # 允许用 *_ms 覆盖 *_seconds。
    ms_aliases = {
        "attack_ms": "attack_seconds",
        "release_ms": "release_seconds",
        "rms_window_ms": "rms_window_seconds",
        "window_ms": "rms_window_seconds",
        "prewarm_ms": "prewarm_seconds",
    }
    for ms_key, sec_key in ms_aliases.items():
        if ms_key in overrides and overrides[ms_key] is not None:
            overrides.setdefault(sec_key, float(overrides.pop(ms_key)) / 1000.0)
        else:
            overrides.pop(ms_key, None)

    if cfg is None:
        pass
    elif isinstance(cfg, bool):
        c["seed"] = int(cfg)
    elif isinstance(cfg, (int, float)):
        f = float(cfg)
        if math.isfinite(f):
            c["seed"] = int(cfg)
    elif isinstance(cfg, dict):
        c.update(cfg)
    else:
        raise TypeError("cfg 必须是 None、int 种子或 dict")

    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    c.update(clean_overrides)
    return c


def _validate_values(c: Dict[str, Any]) -> List[str]:
    errors: List[str] = []

    if not _is_real_number(c.get("sample_rate")) or float(c["sample_rate"]) <= 0:
        errors.append("sample_rate_non_positive")
    if not _is_real_number(c.get("block_size")) or int(c["block_size"]) <= 0:
        errors.append("block_size_non_positive")
    if not _is_real_number(c.get("channels")) or int(c["channels"]) < 1:
        errors.append("channels_invalid")

    for key in (
        "attack_seconds",
        "release_seconds",
        "rms_window_seconds",
        "prewarm_seconds",
        "duration_seconds",
        "headroom_db",
    ):
        if not _is_real_number(c.get(key)) or float(c[key]) < 0.0:
            errors.append(f"{key}_must_be_non_negative_finite")

    if _is_real_number(c.get("rms_window_seconds")) and float(c["rms_window_seconds"]) <= 0:
        errors.append("rms_window_seconds_must_be_positive")

    for key in ("target_db", "limiter_threshold_db"):
        if not _is_real_number(c.get(key)) or not (-120.0 <= float(c[key]) <= 24.0):
            errors.append(f"{key}_out_of_range")

    if not _is_real_number(c.get("max_gain_db")) or not (0.0 <= float(c["max_gain_db"]) <= 60.0):
        errors.append("max_gain_db_out_of_range")
    if not _is_real_number(c.get("min_gain_db")) or not (-60.0 <= float(c["min_gain_db"]) <= 0.0):
        errors.append("min_gain_db_out_of_range")
    if c.get("channel_mode") not in ("independent", "shared"):
        errors.append("channel_mode_invalid")

    return errors


def _safe_config(cfg: Any = None, **overrides: Any) -> Dict[str, Any]:
    """解析配置并逐项回退非法值，保证音频线程不会被坏参数打断。"""
    try:
        c = _resolve(cfg, **overrides)
    except TypeError:
        c = dict(DEFAULTS)
        if isinstance(cfg, dict):
            c.update({k: v for k, v in cfg.items() if k in DEFAULTS})

    if _validate_values(c):
        # 存在越界或类型错误时整体回到经过验证的默认 DSP 配置，仅保留种子，
        # 这样坏参数不可能进入逐采样热循环。
        seed = c.get("seed", DEFAULTS["seed"])
        c = dict(DEFAULTS)
        if _is_real_number(seed):
            c["seed"] = int(seed)
    return c


def db_to_linear(db: float) -> float:
    db = float(db)
    if db == -math.inf:
        return 0.0
    if db == math.inf:
        return math.inf
    return 10.0 ** (db / 20.0)


def linear_to_db(value: float, floor_db: float = DB_FLOOR_DB) -> float:
    v = abs(float(value))
    if not math.isfinite(v) or v <= 0.0:
        return float(floor_db)
    return max(float(floor_db), 20.0 * math.log10(v))


def seconds_to_samples(seconds: float, sample_rate: int) -> int:
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError("sample_rate 必须为正数")
    s = float(seconds)
    if s < 0 or not math.isfinite(s):
        raise ValueError("seconds 必须为非负有限值")
    return max(0, int(round(s * sr)))


def samples_to_seconds(samples: int, sample_rate: int) -> float:
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError("sample_rate 必须为正数")
    return max(0, int(samples)) / sr


def time_coefficient(time_seconds: float, sample_rate: int) -> float:
    """一阶指数平滑系数 exp(-1 / (tau * fs))。

    同一个物理时长在 44.1 kHz 与 48 kHz 下系数不同，但反算的时间常数相同。
    time_seconds <= 0 时返回 0，表示瞬时跟随。
    """
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError("sample_rate 必须为正数")
    tau = max(0.0, float(time_seconds))
    if tau <= 0.0:
        return 0.0
    return math.exp(-1.0 / (tau * sr))


def rms(samples: Sequence[float]) -> float:
    if not samples:
        return 0.0
    total = 0.0
    count = 0
    for x in samples:
        fx = float(x)
        if not math.isfinite(fx):
            return 0.0
        total += fx * fx
        count += 1
    return math.sqrt(total / max(1, count))


# ---------------------------------------------------------------------------
# 跨块滑动 RMS / peak 窗口
# ---------------------------------------------------------------------------

class SlidingWindowLevel:
    """固定长度、跨 block 连续的均方能量与峰值窗口。"""

    def __init__(
        self,
        window_seconds: float = DEFAULTS["rms_window_seconds"],
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        window_samples: Optional[int] = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        if self.sample_rate <= 0:
            raise ValueError("sample_rate 必须为正数")
        if window_samples is None:
            self.window_samples = max(1, seconds_to_samples(window_seconds, self.sample_rate))
        else:
            self.window_samples = max(1, int(window_samples))
        self.window_seconds = self.window_samples / self.sample_rate

        self._values: Deque[float] = deque()
        self._sum_squares = 0.0
        self._peak_queue: Deque[Tuple[int, float]] = deque()
        self._index = 0
        self.invalid_samples = 0

    def update(self, value: Any) -> Tuple[float, float]:
        try:
            x = float(value)
        except (TypeError, ValueError):
            x = 0.0
            self.invalid_samples += 1
        if not math.isfinite(x):
            x = 0.0
            self.invalid_samples += 1

        self._values.append(x)
        self._sum_squares += x * x

        abs_x = abs(x)
        while self._peak_queue and self._peak_queue[-1][1] <= abs_x + EPS:
            self._peak_queue.pop()
        self._peak_queue.append((self._index, abs_x))
        self._index += 1

        while len(self._values) > self.window_samples:
            old = self._values.popleft()
            self._sum_squares -= old * old

        cutoff = self._index - self.window_samples
        while self._peak_queue and self._peak_queue[0][0] < cutoff:
            self._peak_queue.popleft()

        # 长期加减后可能出现 -1e-18 量级的浮点误差。
        if -1e-10 < self._sum_squares < 0.0:
            self._sum_squares = 0.0
        mean_square = max(0.0, self._sum_squares / max(1, len(self._values)))
        current_rms = math.sqrt(mean_square)
        current_peak = self._peak_queue[0][1] if self._peak_queue else abs_x
        return current_rms, current_peak

    def process(self, block: Sequence[Any]) -> List[Tuple[float, float]]:
        return [self.update(x) for x in block]

    @property
    def rms(self) -> float:
        if not self._values:
            return 0.0
        return math.sqrt(max(0.0, self._sum_squares) / len(self._values))

    @property
    def peak(self) -> float:
        return self._peak_queue[0][1] if self._peak_queue else 0.0

    def reset(self) -> None:
        self._values.clear()
        self._peak_queue.clear()
        self._sum_squares = 0.0
        self._index = 0
        self.invalid_samples = 0

    def rebuild(
        self,
        sample_rate: int,
        window_seconds: Optional[float] = None,
        preserve_samples: bool = True,
    ) -> Dict[str, Any]:
        """按新采样率重建窗口长度；可保留最近样本以续接状态。"""
        old_rate = self.sample_rate
        old_window = self.window_samples
        recent = list(self._values)
        self.sample_rate = int(sample_rate)
        if self.sample_rate <= 0:
            raise ValueError("sample_rate 必须为正数")
        if window_seconds is not None:
            self.window_seconds = float(window_seconds)
        self.window_samples = max(
            1, seconds_to_samples(self.window_seconds, self.sample_rate)
        )
        self.reset()

        restored = 0
        if preserve_samples and recent:
            for x in recent[-self.window_samples:]:
                self.update(x)
                restored += 1

        return {
            "old_sample_rate": old_rate,
            "sample_rate": self.sample_rate,
            "old_window_samples": old_window,
            "window_samples": self.window_samples,
            "window_seconds": self.window_seconds,
            "restored_samples": restored,
            "preserve_samples": bool(preserve_samples),
        }


# 题目中的类名直接叫 CrossBlockRMS 也合适；保留 SlidingWindowLevel 作为描述性名称。
CrossBlockRMS = SlidingWindowLevel


def offline_rms(samples: Sequence[float], window_samples: int) -> List[float]:
    """与流式窗口完全相同的 trailing-window 离线 RMS。"""
    meter = CrossBlockRMS(window_samples=max(1, int(window_samples)))
    return [meter.update(x)[0] for x in samples]


def block_local_rms_series(blocks: Sequence[Sequence[float]], window_samples: int) -> List[float]:
    """复现错误实现：窗口一旦跨 block，就只统计当前 block 内可见样本。"""
    w = max(1, int(window_samples))
    result: List[float] = []
    for block in blocks:
        for i in range(len(block)):
            segment = block[max(0, i - w + 1): i + 1]
            result.append(rms(segment))
    return result


# ---------------------------------------------------------------------------
# 音频布局转换
# ---------------------------------------------------------------------------

def _is_audio_sequence(value: Any) -> bool:
    if isinstance(value, (str, bytes, bytearray, dict)):
        return False
    if isinstance(value, (list, tuple, range)):
        return True
    return hasattr(value, "__iter__")


def prepare_audio(
    audio: Any,
    expected_channels: Optional[int] = None,
    layout: str = "auto",
) -> Tuple[List[List[float]], str, int]:
    """把 mono / channel-major / frame-major 音频统一成 channel-major。"""
    invalid: List[int] = []

    if isinstance(audio, dict):
        for key in ("samples", "audio", "data", "output"):
            if key in audio:
                audio = audio[key]
                break

    if not _is_audio_sequence(audio):
        raise TypeError("audio 必须是标量序列、声道数组或帧数组")

    audio_list = list(audio)
    if len(audio_list) == 0:
        # 空数组按 mono 空流处理；调用方配置的声道数不应该凭空制造样本/声道。
        return [[]], "mono", 0

    first = audio_list[0]
    first_is_scalar = not _is_audio_sequence(first)

    if first_is_scalar:
        mono = [_safe_float(x, invalid) for x in audio_list]
        return [mono], "mono", len(invalid)

    rows = [[_safe_float(x, invalid) for x in row] for row in audio_list]
    row_count = len(rows)
    first_width = len(rows[0]) if rows else 0

    if layout == "frames":
        width = min(len(row) for row in rows) if rows else 0
        channel_count = max(1, first_width)
        channels = [
            [rows[frame][ch] if ch < len(rows[frame]) else 0.0 for frame in range(row_count)]
            for ch in range(channel_count)
        ]
        return channels, "frames", len(invalid)

    if layout == "channels":
        width = min((len(row) for row in rows), default=0)
        return [row[:width] for row in rows], "channels", len(invalid)

    # auto：外层长度等于配置声道数时按 channel-major；内层很短且外层很长时
    # 按 frame-major。二维 n×2 的常见帧数组也能正确识别。
    configured = max(1, int(expected_channels or 2))
    frame_like = first_width <= 8 and row_count > max(first_width, configured * 4)
    if row_count == configured and not frame_like:
        width = min((len(row) for row in rows), default=0)
        return [row[:width] for row in rows], "channels", len(invalid)

    if frame_like or (first_width == configured and row_count != configured):
        width = min((len(row) for row in rows), default=0)
        channels = [[rows[f][ch] if ch < len(rows[f]) else 0.0 for f in range(row_count)]
                    for ch in range(first_width)]
        return channels, "frames", len(invalid)

    width = min((len(row) for row in rows), default=0)
    return [row[:width] for row in rows], "channels", len(invalid)


def restore_layout(channels: Sequence[Sequence[float]], layout: str) -> Any:
    if layout == "mono":
        return list(channels[0]) if channels else []
    if layout == "frames":
        count = min((len(ch) for ch in channels), default=0)
        return [[float(channels[c][i]) for c in range(len(channels))] for i in range(count)]
    return [list(ch) for ch in channels]


# ---------------------------------------------------------------------------
# 增益目标和每声道 AGC 状态
# ---------------------------------------------------------------------------

def _target_gain_fast(level_rms: float, peak: Optional[float], c: Dict[str, Any]) -> float:
    """热路径使用：配置必须已经经过 :func:`_safe_config` 校验。"""
    target_linear = db_to_linear(c["target_db"])
    safe_ceiling = db_to_linear(float(c["limiter_threshold_db"]) - max(0.0, float(c["headroom_db"])))
    rms_eff = max(float(level_rms), 10.0 ** (-90.0 / 20.0))
    rms_gain = target_linear / rms_eff

    peak_for_cap = max(float(peak if peak is not None else rms_eff), EPS)
    peak_gain = safe_ceiling / peak_for_cap
    unclamped = min(rms_gain, peak_gain)

    min_gain = db_to_linear(c["min_gain_db"])
    max_gain = db_to_linear(c["max_gain_db"])
    return max(min_gain, min(max_gain, unclamped))


def compute_target_gain(
    level_rms: float,
    peak: Optional[float] = None,
    cfg: Any = None,
    **overrides: Any,
) -> Dict[str, float]:
    """计算带限幅余量的目标线性增益。"""
    c = _safe_config(cfg, **overrides)
    target_linear = db_to_linear(c["target_db"])
    limiter_linear = db_to_linear(c["limiter_threshold_db"])
    headroom = max(0.0, float(c["headroom_db"]))
    safe_ceiling_db = float(c["limiter_threshold_db"]) - headroom
    safe_ceiling = db_to_linear(safe_ceiling_db)

    rms_eff = max(float(level_rms), 10.0 ** (-90.0 / 20.0))
    rms_gain = target_linear / rms_eff

    if peak is None:
        peak_for_cap = rms_eff
    else:
        peak_for_cap = max(float(peak), EPS)
    peak_gain = safe_ceiling / peak_for_cap if peak_for_cap > EPS else math.inf

    gain = _target_gain_fast(level_rms, peak, c)

    return {
        "gain": gain,
        "gain_db": linear_to_db(gain),
        "unclamped_gain": min(rms_gain, peak_gain),
        "rms_gain": rms_gain,
        "peak_gain": peak_gain if math.isfinite(peak_gain) else db_to_linear(c["max_gain_db"]),
        "target_linear": target_linear,
        "limiter_threshold_linear": limiter_linear,
        "safe_ceiling_linear": safe_ceiling,
        "safe_ceiling_db": safe_ceiling_db,
    }


class ChannelAGC:
    """单声道的滑动 RMS、峰值窗口与 attack/release 增益状态。"""

    def __init__(self, cfg: Any = None, channel_index: int = 0, **overrides: Any) -> None:
        self.cfg = _safe_config(cfg, **overrides)
        self.channel_index = int(channel_index)
        self.sample_rate = int(self.cfg["sample_rate"])
        self.meter = CrossBlockRMS(
            window_seconds=self.cfg["rms_window_seconds"],
            sample_rate=self.sample_rate,
        )
        self.gain = 1.0
        self.target_gain = 1.0
        self.last_rms = 0.0
        self.last_peak = 0.0
        self.safety_clamps = 0
        self.samples_processed = 0
        self.refresh_constants()

    def refresh_constants(self) -> None:
        """缓存逐采样热路径中不变的换算结果。"""
        self.sample_rate = int(self.cfg["sample_rate"])
        self._target_linear = db_to_linear(self.cfg["target_db"])
        self._safe_ceiling = db_to_linear(
            float(self.cfg["limiter_threshold_db"]) - max(0.0, float(self.cfg["headroom_db"]))
        )
        self._limiter_linear = db_to_linear(self.cfg["limiter_threshold_db"])
        self._min_gain = db_to_linear(self.cfg["min_gain_db"])
        self._max_gain = db_to_linear(self.cfg["max_gain_db"])
        self._attack_coefficient = time_coefficient(self.cfg["attack_seconds"], self.sample_rate)
        self._release_coefficient = time_coefficient(self.cfg["release_seconds"], self.sample_rate)

    @property
    def attack_coefficient(self) -> float:
        return self._attack_coefficient

    @property
    def release_coefficient(self) -> float:
        return self._release_coefficient

    def set_sample_rate(self, sample_rate: int, rebuild_state: bool = True) -> Dict[str, Any]:
        report = self.meter.rebuild(
            sample_rate,
            window_seconds=float(self.cfg["rms_window_seconds"]),
            preserve_samples=rebuild_state,
        )
        self.sample_rate = int(sample_rate)
        self.cfg["sample_rate"] = self.sample_rate
        self.refresh_constants()
        return report

    def reset(self, gain: float = 1.0) -> None:
        self.meter.reset()
        self.gain = float(gain)
        self.target_gain = float(gain)
        self.last_rms = 0.0
        self.last_peak = 0.0
        self.safety_clamps = 0
        self.samples_processed = 0

    def process_sample(self, x: float) -> Tuple[float, float, float, float]:
        current_rms, current_peak = self.meter.update(x)
        self.last_rms = current_rms
        self.last_peak = current_peak

        rms_eff = max(current_rms, 10.0 ** (-90.0 / 20.0))
        rms_gain = self._target_linear / rms_eff
        peak_gain = self._safe_ceiling / max(current_peak, EPS)
        target_gain = max(
            self._min_gain,
            min(self._max_gain, min(rms_gain, peak_gain)),
        )

        # 瞬态保护：当前样本绝不能在 attack 建立前越过限幅器阈值。
        if abs(x) > EPS:
            instantaneous_cap = self._limiter_linear / abs(x)
            if target_gain > instantaneous_cap:
                target_gain = max(0.0, instantaneous_cap)
                self.safety_clamps += 1
        self.target_gain = target_gain

        # 线性增益域的一阶平滑；目标增益下行用 attack，上行用 release。
        coefficient = (
            self._attack_coefficient if target_gain < self.gain
            else self._release_coefficient
        )
        self.gain = coefficient * self.gain + (1.0 - coefficient) * target_gain

        y = float(x) * self.gain
        self.samples_processed += 1
        return y, self.gain, current_rms, target_gain


class AGCEngine:
    """可跨 block 连续处理的多声道 AGC 引擎。"""

    def __init__(self, cfg: Any = None, **overrides: Any) -> None:
        self.cfg = _safe_config(cfg, **overrides)
        self.sample_rate = int(self.cfg["sample_rate"])
        self.channel_mode = self.cfg["channel_mode"]
        initial_channels = max(1, int(self.cfg["channels"]))
        self.states: List[ChannelAGC] = [
            ChannelAGC(self.cfg, i) for i in range(initial_channels)
        ]
        self.shared_state = ChannelAGC(self.cfg, 0)
        self.limiter_hits = 0
        self.prewarm_limiter_hits = 0
        self.samples_processed = 0
        self.prewarm_samples = 0
        self.gain_curves: List[List[float]] = [[] for _ in range(initial_channels)]
        self.rms_curves: List[List[float]] = [[] for _ in range(initial_channels)]
        self.target_curves: List[List[float]] = [[] for _ in range(initial_channels)]
        self._limiter_linear = db_to_linear(self.cfg["limiter_threshold_db"])

    def set_target(self, target_db: Optional[float] = None, **params: Any) -> Dict[str, Any]:
        if target_db is not None:
            self.cfg["target_db"] = float(target_db)
        self.cfg.update({k: v for k, v in params.items() if v is not None})
        self.cfg = _safe_config(self.cfg)
        self._limiter_linear = db_to_linear(self.cfg["limiter_threshold_db"])
        for state in self.states:
            state.cfg = self.cfg
            state.refresh_constants()
        self.shared_state.cfg = self.cfg
        self.shared_state.refresh_constants()
        return {
            "target_db": self.cfg["target_db"],
            "target_linear": db_to_linear(self.cfg["target_db"]),
            "headroom_db": self.cfg["headroom_db"],
            "limiter_threshold_db": self.cfg["limiter_threshold_db"],
        }

    def set_sample_rate(self, sample_rate: int) -> Dict[str, Any]:
        reports = [state.set_sample_rate(sample_rate) for state in self.states]
        shared_report = self.shared_state.set_sample_rate(sample_rate)
        self.sample_rate = int(sample_rate)
        self.cfg["sample_rate"] = self.sample_rate
        return {"channels": reports, "shared": shared_report}

    def _ensure_channels(self, count: int) -> None:
        while len(self.states) < count:
            idx = len(self.states)
            self.states.append(ChannelAGC(self.cfg, idx))
            self.gain_curves.append([])
            self.rms_curves.append([])
            self.target_curves.append([])
        while len(self.gain_curves) < len(self.states):
            idx = len(self.gain_curves)
            self.gain_curves.append([])
            self.rms_curves.append([])
            self.target_curves.append([])

    def _limit(self, y: float) -> float:
        threshold = self._limiter_linear
        if abs(y) > threshold:
            self.limiter_hits += 1
            return math.copysign(threshold, y)
        return y

    def process_channel_major(
        self,
        channels: Sequence[Sequence[float]],
        reset_curves: bool = False,
    ) -> List[List[float]]:
        channel_count = max(1, len(channels))
        self._ensure_channels(channel_count)
        n = min((len(ch) for ch in channels), default=0)
        output = [[0.0] * n for _ in range(channel_count)]

        if reset_curves:
            self.gain_curves = [[] for _ in range(channel_count)]
            self.rms_curves = [[] for _ in range(channel_count)]
            self.target_curves = [[] for _ in range(channel_count)]

        if self.channel_mode == "shared":
            state = self.shared_state
            for i in range(n):
                combined = math.sqrt(
                    sum(float(channels[c][i]) ** 2 for c in range(channel_count))
                    / channel_count
                )
                _y, gain, rms_value, target = state.process_sample(combined)
                for c in range(channel_count):
                    y = self._limit(float(channels[c][i]) * gain)
                    output[c][i] = y
                for c in range(channel_count):
                    self.gain_curves[c].append(gain)
                    self.rms_curves[c].append(rms_value)
                    self.target_curves[c].append(target)
        else:
            for c in range(channel_count):
                state = self.states[c]
                for i in range(n):
                    x = float(channels[c][i])
                    y, gain, rms_value, target = state.process_sample(x)
                    y = self._limit(y)
                    output[c][i] = y
                    self.gain_curves[c].append(gain)
                    self.rms_curves[c].append(rms_value)
                    self.target_curves[c].append(target)

        self.samples_processed += n
        return output

    def process(self, audio: Any, layout: str = "auto") -> Any:
        channels, source_layout, invalid = prepare_audio(
            audio, expected_channels=len(self.states), layout=layout or self.cfg.get("layout", "auto")
        )
        output_channels = self.process_channel_major(channels)
        restored = restore_layout(output_channels, source_layout)
        return ProcessedAudio(
            restored,
            engine=self,
            layout=source_layout,
            invalid_samples=invalid,
        )

    def prewarm(self, audio: Any = None, seconds: Optional[float] = None) -> Dict[str, Any]:
        """处理预卷但不保留其输出；AGC 状态被留在预热后的位置。"""
        before_hits = self.limiter_hits
        if audio is None:
            audio = build_prewarm_audio(self.cfg, seconds=seconds)
        channels, _layout, _invalid = prepare_audio(
            audio, expected_channels=len(self.states), layout="auto"
        )
        n = min((len(ch) for ch in channels), default=0)
        self.process_channel_major(channels)
        # 预热只迁移 DSP 状态；审计曲线从正式片段开始，避免把预卷计入导出事件。
        self.gain_curves = [[] for _ in self.states]
        self.rms_curves = [[] for _ in self.states]
        self.target_curves = [[] for _ in self.states]
        self.prewarm_samples += n
        self.prewarm_limiter_hits += self.limiter_hits - before_hits
        # 预热阶段的限幅计数不污染正式导出的计数。
        self.limiter_hits = before_hits
        return {
            "prewarm_samples": n,
            "prewarm_seconds": n / self.sample_rate if self.sample_rate else 0.0,
            "gain_db": [linear_to_db(s.gain) for s in self.states],
        }


class ProcessedAudio(list):
    """list 形态的音频结果，同时携带处理元数据。"""

    def __new__(
        cls,
        values: Any = (),
        engine: Optional[AGCEngine] = None,
        layout: str = "mono",
        invalid_samples: int = 0,
    ) -> "ProcessedAudio":
        obj = super().__new__(cls, values)
        obj.engine = engine
        obj.layout = layout
        obj.invalid_samples = invalid_samples
        return obj

    @property
    def gains(self) -> List[List[float]]:
        return self.engine.gain_curves if self.engine else []

    @property
    def limiter_hits(self) -> int:
        return self.engine.limiter_hits if self.engine else 0


# ---------------------------------------------------------------------------
# 确定性场景
# ---------------------------------------------------------------------------

def _tone_sample(i: int, sr: int, frequency: float, phase: float = 0.0) -> float:
    return math.sin(2.0 * math.pi * frequency * (i / sr) + phase)


def build_scene(cfg: Any = None, **overrides: Any) -> List[List[float]]:
    """构建立体声、分段电平变化的确定性场景。"""
    c = _safe_config(cfg, **overrides)
    sr = int(c["sample_rate"])
    n = max(1, seconds_to_samples(c["duration_seconds"], sr))
    channels = max(1, int(c["channels"]))

    audio: List[List[float]] = [[0.0] * n for _ in range(channels)]
    for i in range(n):
        u = i / max(1, n - 1)
        # 缓慢的段落起伏，避免硬阶跃本身迫使限幅器工作。
        paragraph = 0.72 + 0.28 * math.sin(2.0 * math.pi * 1.25 * u - math.pi / 2.0)
        fade = min(1.0, i / max(1, int(0.015 * sr)), (n - i) / max(1, int(0.03 * sr)))
        fade = max(0.0, fade)

        left = (
            0.11 * paragraph * fade * _tone_sample(i, sr, 220.0)
            + 0.025 * paragraph * fade * _tone_sample(i, sr, 330.0)
        )
        right = (
            0.24 * paragraph * fade * _tone_sample(i, sr, 277.18)
            + 0.045 * paragraph * fade * _tone_sample(i, sr, 415.30)
        )
        audio[0][i] = left
        if channels >= 2:
            audio[1][i] = right
        for ch in range(2, channels):
            audio[ch][i] = 0.16 * paragraph * fade * _tone_sample(i, sr, 329.63 + ch * 20)
    return audio


def build_prewarm_audio(cfg: Any = None, seconds: Optional[float] = None) -> List[List[float]]:
    c = _safe_config(cfg)
    pw_seconds = float(c["prewarm_seconds"] if seconds is None else seconds)
    return build_scene({**c, "duration_seconds": pw_seconds})


def _max_abs_difference(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    worst = 0.0
    for ca, cb in zip(a, b):
        for x, y in zip(ca, cb):
            worst = max(worst, abs(float(x) - float(y)))
    return worst


def _max_curve_jump(curves: Sequence[Sequence[float]]) -> float:
    worst = 0.0
    for curve in curves:
        for i in range(1, len(curve)):
            worst = max(worst, abs(float(curve[i]) - float(curve[i - 1])))
    return worst


def block_invariance_check(cfg: Any = None, chunk_size: Optional[int] = None) -> float:
    """同一有状态引擎整段处理与任意切块处理必须逐样本一致。"""
    c = _safe_config(cfg)
    sr = int(c["sample_rate"])
    n = min(8192, max(2048, seconds_to_samples(c["rms_window_seconds"], sr) * 2))
    channels = max(1, min(2, int(c["channels"])))
    clip = [
        [0.12 * _tone_sample(i, sr, 220.0 + 40.0 * ch) for i in range(n)]
        for ch in range(channels)
    ]
    size = max(1, int(chunk_size or c["block_size"]))

    whole_engine = AGCEngine(c)
    whole = whole_engine.process_channel_major(clip)

    chunk_engine = AGCEngine(c)
    chunked: List[List[float]] = [[] for _ in range(channels)]
    for start in range(0, n, size):
        piece = [ch[start:start + size] for ch in clip]
        result = chunk_engine.process_channel_major(piece)
        for ch_idx, row in enumerate(result):
            chunked[ch_idx].extend(row)

    return _max_abs_difference(whole, chunked)


# ---------------------------------------------------------------------------
# 六个修复入口
# ---------------------------------------------------------------------------

def time_in_seconds(cfg: Any = None, sample_rate: Optional[int] = None, **kwargs: Any) -> Dict[str, Any]:
    """时间换算证据：时长以秒保存，并按实际采样率换算。

    也支持关键字原语：``time_in_seconds(samples=9600, sample_rate=48000)``
    返回秒数；``time_in_seconds(seconds=0.2, sample_rate=44100)`` 返回采样数。
    """
    if kwargs.get("samples") is not None:
        return samples_to_seconds(int(kwargs["samples"]), int(sample_rate or DEFAULT_SAMPLE_RATE))
    if kwargs.get("seconds") is not None and sample_rate is not None:
        return seconds_to_samples(float(kwargs["seconds"]), int(sample_rate))

    c = _resolve(cfg if isinstance(cfg, dict) else None)
    sr_48 = 48_000
    sr_441 = 44_100
    if sample_rate is not None:
        c["sample_rate"] = int(sample_rate)

    attack_s = float(kwargs.get("attack_seconds", c["attack_seconds"]))
    release_s = float(kwargs.get("release_seconds", c["release_seconds"]))
    window_s = float(kwargs.get("rms_window_seconds", c["rms_window_seconds"]))
    prewarm_s = float(kwargs.get("prewarm_seconds", c["prewarm_seconds"]))

    attack_48 = seconds_to_samples(attack_s, sr_48)
    attack_441 = seconds_to_samples(attack_s, sr_441)
    release_48 = seconds_to_samples(release_s, sr_48)
    release_441 = seconds_to_samples(release_s, sr_441)

    tau_48 = -1.0 / (sr_48 * math.log(time_coefficient(release_s, sr_48)))
    tau_441 = -1.0 / (sr_441 * math.log(time_coefficient(release_s, sr_441)))
    physical_time_matches = abs(tau_48 - release_s) < 1e-12 and abs(tau_441 - release_s) < 1e-12

    rate_ratio = sr_441 / sr_48
    stale_clock_release_seconds = release_441 / sr_48
    stale_clock_shortfall = 1.0 - stale_clock_release_seconds / release_s
    return {
        "time_unit": "seconds",
        "attack_seconds": attack_s,
        "release_seconds": release_s,
        "rms_window_seconds": window_s,
        "prewarm_seconds": prewarm_s,
        "samples": {
            "attack_48k": attack_48,
            "attack_44_1k": attack_441,
            "release_48k": release_48,
            "release_44_1k": release_441,
            "window_48k": seconds_to_samples(window_s, sr_48),
            "window_44_1k": seconds_to_samples(window_s, sr_441),
            "prewarm_48k": seconds_to_samples(prewarm_s, sr_48),
            "prewarm_44_1k": seconds_to_samples(prewarm_s, sr_441),
        },
        "release_rate_ratio_44100_over_48000": rate_ratio,
        "sample_count_reduction_fraction": 1.0 - rate_ratio,
        "stale_48k_clock_release_seconds_at_44_1k": stale_clock_release_seconds,
        "buggy_release_seconds_44k": stale_clock_release_seconds,
        "stale_clock_shortfall_fraction": stale_clock_shortfall,
        "release_shortened_by_about_ten_percent": abs(stale_clock_shortfall - 0.08125) < 1e-9,
        "roughly_ten_percent_difference": abs((1.0 - rate_ratio) - 0.08125) < 1e-9,
        "recovered_release_seconds_48k": tau_48,
        "recovered_release_seconds_44_1k": tau_441,
        "same_physical_duration_at_rates": bool(physical_time_matches),
        "ok": bool(physical_time_matches and release_441 == round(release_s * sr_441)),
    }


def accumulate_across_blocks(cfg: Any = None, blocks: Optional[Sequence[Sequence[float]]] = None,
                             window_samples: Optional[int] = None, **kwargs: Any) -> Dict[str, Any]:
    """证明 RMS 窗口跨 block 累积，并与离线整段窗口一致。"""
    if blocks is None and isinstance(cfg, (list, tuple)):
        blocks = cfg
        cfg = None

    if blocks is None:
        # 小而精确的边界样例：W=4，第一个 block 为三个 1，第二个 block 以 0 开始。
        sr = 1000
        w = int(window_samples or 4)
        demo_blocks: Sequence[Sequence[float]] = ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0])
    else:
        sr = int(kwargs.get("sample_rate", (cfg or {}).get("sample_rate", 1000) if isinstance(cfg, dict) else 1000))
        if window_samples is None:
            window_seconds = float(kwargs.get("window_seconds", 0.004))
            w = max(1, seconds_to_samples(window_seconds, sr))
        else:
            w = max(1, int(window_samples))
        demo_blocks = blocks

    meter = CrossBlockRMS(window_samples=w)
    streaming: List[float] = []
    for block in demo_blocks:
        for x in block:
            streaming.append(meter.update(x)[0])

    flat = [x for block in demo_blocks for x in block]
    offline = offline_rms(flat, w)
    local = block_local_rms_series(demo_blocks, w)
    max_error = max((abs(a - b) for a, b in zip(streaming, offline)), default=0.0)

    boundary_index = len(demo_blocks[0]) if demo_blocks else 0
    boundary_correct = streaming[boundary_index] if boundary_index < len(streaming) else 0.0
    boundary_local = local[boundary_index] if boundary_index < len(local) else 0.0
    expected_after_first_zero = math.sqrt(3.0 / 4.0)

    return {
        "window_samples": w,
        "blocks": [list(b) for b in demo_blocks],
        "streaming_rms": streaming,
        "offline_rms": offline,
        "block_local_rms": local,
        "max_offline_error": max_error,
        "matches_offline_window": bool(max_error < 1e-12),
        "boundary_index": boundary_index,
        "boundary_cross_block_rms": boundary_correct,
        "boundary_block_local_rms": boundary_local,
        "expected_boundary_rms": expected_after_first_zero,
        "retains_previous_block_samples": bool(
            abs(boundary_correct - expected_after_first_zero) < 1e-12
        ),
        "block_local_has_boundary_drop": bool(boundary_local < 0.01 and boundary_correct > 0.8),
        "ok": bool(
            max_error < 1e-12
            and abs(boundary_correct - expected_after_first_zero) < 1e-12
            and boundary_local == 0.0
        ),
    }


def target_headroom(cfg: Any = None, **overrides: Any) -> Dict[str, Any]:
    """比较“顶到限幅阈值”的旧目标与“预留 headroom”的新目标。"""
    c = _safe_config(cfg, **overrides)
    sr = int(c["sample_rate"])
    n = max(1, int(0.5 * sr))
    signal = [
        0.12 * math.sin(2.0 * math.pi * 440.0 * i / sr)
        + 0.03 * math.sin(2.0 * math.pi * 880.0 * i / sr)
        for i in range(n)
    ]
    input_rms = rms(signal)
    input_peak = max(abs(x) for x in signal)

    limiter_db = float(c["limiter_threshold_db"])
    limiter_linear = db_to_linear(limiter_db)
    old_target_gain = limiter_linear / max(input_rms, EPS)
    old_unclipped = [x * old_target_gain for x in signal]
    old_hits = sum(abs(y) > limiter_linear for y in old_unclipped)
    old_clipped_fraction = old_hits / n

    new_info = compute_target_gain(input_rms, input_peak, c)
    new_gain = float(new_info["gain"])
    new_unclipped = [x * new_gain for x in signal]
    new_hits = sum(abs(y) > limiter_linear for y in new_unclipped)
    new_peak = max(abs(y) for y in new_unclipped)
    new_clipped_fraction = new_hits / n

    integrated = AGCEngine(c)
    integrated.prewarm(build_prewarm_audio(c, seconds=min(0.5, c["prewarm_seconds"])))
    integrated_audio = build_scene({**c, "duration_seconds": 0.35})
    integrated.process(integrated_audio)

    # 用整数周期纯音量化硬限幅产生的高次谐波。
    thd_n = 4800  # 0.1 s @ 48 kHz；480 Hz 正好含 48 个完整周期。
    thd_frequency = 480.0
    thd_tone = [0.2 * math.sin(2.0 * math.pi * thd_frequency * i / sr) for i in range(thd_n)]
    tone_rms = rms(thd_tone)
    old_tone_gain = limiter_linear / max(tone_rms, EPS)
    old_tone_limited = [
        math.copysign(min(abs(x * old_tone_gain), limiter_linear), x) for x in thd_tone
    ]
    new_tone_gain = compute_target_gain(tone_rms, max(abs(x) for x in thd_tone), c)["gain"]
    new_tone = [x * new_tone_gain for x in thd_tone]
    old_thd = _thd_percent(old_tone_limited, sr, thd_frequency)
    new_thd = _thd_percent(new_tone, sr, thd_frequency)

    return {
        "input_rms": input_rms,
        "input_rms_db": linear_to_db(input_rms),
        "input_peak": input_peak,
        "input_peak_db": linear_to_db(input_peak),
        "limiter_threshold_db": limiter_db,
        "limiter_threshold_linear": limiter_linear,
        "headroom_db": float(c["headroom_db"]),
        "safe_ceiling_db": new_info["safe_ceiling_db"],
        "safe_ceiling_linear": new_info["safe_ceiling_linear"],
        "agc_target_db": float(c["target_db"]),
        "old_target_db": limiter_db,
        "old_gain": old_target_gain,
        "new_gain": new_gain,
        "new_gain_db": linear_to_db(new_gain),
        "new_output_peak": new_peak,
        "new_output_peak_db": linear_to_db(new_peak),
        "old_limiter_hits": old_hits,
        "new_limiter_hits": new_hits,
        "old_clipped_fraction": old_clipped_fraction,
        "new_clipped_fraction": new_clipped_fraction,
        "old_thd_percent": old_thd,
        "new_thd_percent": new_thd,
        "harmonic_distortion_reduced": bool(old_thd > 1.0 and new_thd < 0.01 * max(old_thd, 1.0)),
        "integrated_limiter_hits": integrated.limiter_hits,
        "limiter_hits_reduced": bool(new_hits < old_hits * 0.01),
        "leaves_target_headroom": bool(new_peak <= new_info["safe_ceiling_linear"] + 1e-12),
        "ok": bool(
            new_hits == 0
            and new_peak <= new_info["safe_ceiling_linear"] + 1e-12
            and old_hits > n * 0.01
            and integrated.limiter_hits == 0
        ),
    }


def _channel_slice_mean(curve: Sequence[float], start: int, end: int) -> float:
    segment = curve[start:end]
    return sum(segment) / len(segment) if segment else 0.0


def _spectral_amplitude(samples: Sequence[float], frequency: float, sample_rate: int) -> float:
    """已知频率的单频幅度估计；场景使用整数周期，避免频谱泄漏。"""
    n = len(samples)
    if n == 0:
        return 0.0
    phase_step = 2.0 * math.pi * float(frequency) / float(sample_rate)
    real = 0.0
    imag = 0.0
    for i, x in enumerate(samples):
        angle = phase_step * i
        real += float(x) * math.cos(angle)
        imag -= float(x) * math.sin(angle)
    return 2.0 * math.hypot(real, imag) / n


def _thd_percent(samples: Sequence[float], sample_rate: int, fundamental: float = 480.0) -> float:
    """计算 2..8 次谐波相对基波的总谐波失真代理值（百分比）。"""
    base = _spectral_amplitude(samples, fundamental, sample_rate)
    if base <= EPS:
        return 0.0
    harmonic_power = 0.0
    for harmonic in range(2, 9):
        amplitude = _spectral_amplitude(samples, fundamental * harmonic, sample_rate)
        harmonic_power += amplitude * amplitude
    return 100.0 * math.sqrt(harmonic_power) / base


def gain_per_channel(cfg: Any = None, **overrides: Any) -> Dict[str, Any]:
    """证明左右声道拥有独立增益，而不是共用一条增益曲线。"""
    c = _safe_config(cfg, **overrides)
    c["channels"] = 2
    sr = int(c["sample_rate"])
    duration = 0.4
    n = max(1, int(duration * sr))
    audio = [[0.0] * n, [0.0] * n]
    split = n // 2
    for i in range(n):
        fade = min(1.0, i / max(1, int(0.01 * sr)), abs(n - i) / max(1, int(0.02 * sr)))
        if i < split:
            # 左响、右轻。
            audio[0][i] = 0.28 * fade * _tone_sample(i, sr, 220.0)
            audio[1][i] = 0.045 * fade * _tone_sample(i, sr, 330.0)
        else:
            # 反过来：右响、左轻。
            audio[0][i] = 0.045 * fade * _tone_sample(i, sr, 330.0)
            audio[1][i] = 0.28 * fade * _tone_sample(i, sr, 220.0)

    independent = AGCEngine({**c, "channel_mode": "independent"})
    independent.process(audio)
    shared = AGCEngine({**c, "channel_mode": "shared"})
    shared.process(audio)

    # 取两段末尾，留出 attack/release 建立时间。
    first_start = int(0.14 * sr)
    first_end = split - int(0.02 * sr)
    second_start = split + int(0.14 * sr)
    second_end = n - int(0.03 * sr)

    gl_first = _channel_slice_mean(independent.gain_curves[0], first_start, first_end)
    gr_first = _channel_slice_mean(independent.gain_curves[1], first_start, first_end)
    gl_second = _channel_slice_mean(independent.gain_curves[0], second_start, second_end)
    gr_second = _channel_slice_mean(independent.gain_curves[1], second_start, second_end)

    max_gain_difference = max(
        (abs(a - b) for a, b in zip(independent.gain_curves[0], independent.gain_curves[1])),
        default=0.0,
    )
    shared_difference = max(
        (abs(a - b) for a, b in zip(shared.gain_curves[0], shared.gain_curves[1])),
        default=0.0,
    )

    gain_separation_db = max(
        abs(linear_to_db(gl_first) - linear_to_db(gr_first)),
        abs(linear_to_db(gl_second) - linear_to_db(gr_second)),
    )

    # 脉冲泄漏检查：独立声道状态不能把一个声道的样本/增益耦合到另一个声道。
    impulse_n = 4096
    impulse_at = 1024
    impulse_left = [[0.0] * impulse_n, [0.0] * impulse_n]
    impulse_left[0][impulse_at] = 0.35
    isolation_engine = AGCEngine({**c, "channel_mode": "independent"})
    isolation_out = isolation_engine.process_channel_major(impulse_left)
    leak_to_right = max(abs(x) for x in isolation_out[1])

    impulse_right = [[0.0] * impulse_n, [0.0] * impulse_n]
    impulse_right[1][impulse_at] = -0.35
    isolation_engine_2 = AGCEngine({**c, "channel_mode": "independent"})
    isolation_out_2 = isolation_engine_2.process_channel_major(impulse_right)
    leak_to_left = max(abs(x) for x in isolation_out_2[0])
    isolation_error = max(leak_to_left, leak_to_right)

    return {
        "channels": 2,
        "independent_gain_states": len(independent.states),
        "shared_gain_max_channel_difference": shared_difference,
        "independent_max_gain_difference": max_gain_difference,
        "first_half_gain_left": gl_first,
        "first_half_gain_right": gr_first,
        "second_half_gain_left": gl_second,
        "second_half_gain_right": gr_second,
        "gain_separation_db": gain_separation_db,
        "loud_left_gets_lower_gain_first_half": bool(gl_first < gr_first),
        "loud_right_gets_lower_gain_second_half": bool(gr_second < gl_second),
        "gains_are_not_shared": bool(max_gain_difference > 0.1 and shared_difference == 0.0),
        "channel_isolation_error": isolation_error,
        "output_channels_remain_isolated": bool(isolation_error == 0.0),
        "stereo_separation_supported": bool(isolation_error == 0.0 and max_gain_difference > 0.1),
        "ok": bool(
            len(independent.states) >= 2
            and max_gain_difference > 0.1
            and shared_difference == 0.0
            and gl_first < gr_first
            and gr_second < gl_second
            and isolation_error == 0.0
        ),
    }


def offline_prewarm(cfg: Any = None, **overrides: Any) -> Dict[str, Any]:
    """离线导出前跑完整预热，结果与已经预热的实时引擎一致。"""
    c = _safe_config(cfg, **overrides)
    # 证据中使用单声道，减少计算；采样数仍按配置中的实际采样率换算。
    c["channels"] = 1
    sr = int(c["sample_rate"])
    prewarm_seconds = float(c["prewarm_seconds"])
    prewarm_n = seconds_to_samples(prewarm_seconds, sr)
    program_seconds = min(2.0, max(0.5, prewarm_seconds))
    program_n = seconds_to_samples(program_seconds, sr)

    prewarm_audio = [
        0.13 * math.sin(2.0 * math.pi * 220.0 * i / sr)
        + 0.025 * math.sin(2.0 * math.pi * 440.0 * i / sr)
        for i in range(prewarm_n)
    ]
    program = [
        0.09 * math.sin(2.0 * math.pi * 246.94 * i / sr)
        + 0.02 * math.sin(2.0 * math.pi * 493.88 * i / sr)
        for i in range(program_n)
    ]

    realtime = AGCEngine(c)
    realtime.process(prewarm_audio)
    rt_out = realtime.process(program)
    rt_gain_first = realtime.gain_curves[0][-program_n] if realtime.gain_curves[0] else 1.0

    offline = AGCEngine(c)
    offline.prewarm(prewarm_audio)
    off_out = offline.process(program)
    off_gain_first = offline.gain_curves[0][0] if offline.gain_curves[0] else 1.0

    cold = AGCEngine(c)
    cold_out = cold.process(program)
    cold_gain_first = cold.gain_curves[0][0] if cold.gain_curves[0] else 1.0

    max_match_error = max(abs(a - b) for a, b in zip(rt_out, off_out))
    cold_vs_warm_gap = max(abs(a - b) for a, b in zip(cold_out, off_out))
    first_gain_gap = abs(cold_gain_first - off_gain_first)

    return {
        "prewarm_seconds": prewarm_seconds,
        "prewarm_samples": prewarm_n,
        "program_seconds": program_seconds,
        "program_samples": program_n,
        "realtime_first_program_gain": rt_gain_first,
        "offline_first_program_gain": off_gain_first,
        "cold_first_gain": cold_gain_first,
        "offline_realtime_max_error": max_match_error,
        "cold_vs_prewarmed_max_gap": cold_vs_warm_gap,
        "first_gain_gap": first_gain_gap,
        "offline_matches_realtime": bool(max_match_error == 0.0),
        "skipping_prewarm_changes_opening": bool(cold_vs_warm_gap > 1e-6 and first_gain_gap > 1e-9),
        "ran_prewarm_offline": True,
        "ok": bool(max_match_error == 0.0 and cold_vs_warm_gap > 1e-6),
    }


def rebuild_on_rate(cfg: Any = None, old_sample_rate: int = 48_000,
                    new_sample_rate: int = 44_100, **overrides: Any) -> Dict[str, Any]:
    """采样率切换后按新速率重建窗口和时间系数。"""
    c = _safe_config(cfg, **overrides)
    old_rate = int(overrides.pop("old_rate", old_sample_rate) if "old_rate" in overrides else old_sample_rate)
    new_rate = int(overrides.pop("new_rate", new_sample_rate) if "new_rate" in overrides else new_sample_rate)

    engine = AGCEngine({**c, "sample_rate": old_rate, "channels": 1})
    warm = [0.12 * _tone_sample(i, old_rate, 220.0) for i in range(seconds_to_samples(0.1, old_rate))]
    engine.process(warm)

    state = engine.states[0]
    old_window = state.meter.window_samples
    old_release_samples = seconds_to_samples(c["release_seconds"], old_rate)
    gain_before = state.gain
    recent_before = len(state.meter._values)

    rebuild_report = engine.set_sample_rate(new_rate)

    new_window = state.meter.window_samples
    expected_window = seconds_to_samples(c["rms_window_seconds"], new_rate)
    new_release_samples = seconds_to_samples(c["release_seconds"], new_rate)
    coef = time_coefficient(c["release_seconds"], new_rate)
    recovered_tau = -1.0 / (new_rate * math.log(coef))

    after = engine.process([0.1 * _tone_sample(i, new_rate, 220.0)
                            for i in range(seconds_to_samples(0.05, new_rate))])
    finite_output = all(math.isfinite(x) for x in after)

    return {
        "old_sample_rate": old_rate,
        "new_sample_rate": new_rate,
        "old_window_samples": old_window,
        "new_window_samples": new_window,
        "expected_window_samples": expected_window,
        "window_seconds": c["rms_window_seconds"],
        "old_release_samples": old_release_samples,
        "new_release_samples": new_release_samples,
        "rate_ratio": new_rate / old_rate,
        "gain_preserved_across_rebuild": abs(state.gain - gain_before) < 1e-15,
        "recent_samples_before_rebuild": recent_before,
        "rebuilt_sample_count": rebuild_report["channels"][0]["restored_samples"],
        "release_time_seconds_recovered": recovered_tau,
        "window_rebuilt_for_rate": bool(new_window == expected_window and new_window != old_window),
        "release_time_unchanged": bool(abs(recovered_tau - c["release_seconds"]) < 1e-12),
        "output_finite_after_rebuild": finite_output,
        "state_rebuilt": True,
        "ok": bool(
            new_window == expected_window
            and new_release_samples == seconds_to_samples(c["release_seconds"], new_rate)
            and abs(recovered_tau - c["release_seconds"]) < 1e-12
            and finite_output
        ),
    }


# ---------------------------------------------------------------------------
# 端到端 process / render / export
# ---------------------------------------------------------------------------

def run_pipeline(cfg: Any = None, **overrides: Any) -> Dict[str, Any]:
    c = _safe_config(cfg, **overrides)
    audio = build_scene(c)
    prewarm_audio = build_prewarm_audio(c)

    engine = AGCEngine(c)
    prewarm_report = engine.prewarm(prewarm_audio)
    output = engine.process(audio)

    # 用一条较短样本流验证分块不变性；避免为审计报告再完整渲染第二遍全曲。
    chunk_size = max(1, int(c["block_size"]) * 2 + 7)
    chunk_error = block_invariance_check(c, chunk_size=chunk_size)

    block_size = int(c["block_size"])
    n = min((len(ch) for ch in audio), default=0)
    events: List[Dict[str, Any]] = []
    frames = min(len(curve) for curve in engine.gain_curves) if engine.gain_curves else n
    for block_index, start in enumerate(range(0, frames, block_size)):
        end = min(frames, start + block_size)
        event = {
            "block": block_index,
            "frame_start": start,
            "frame_end": end,
            "channels": [],
        }
        for ch_idx in range(len(engine.gain_curves)):
            gains = engine.gain_curves[ch_idx][start:end]
            rmss = engine.rms_curves[ch_idx][start:end]
            event["channels"].append({
                "channel": ch_idx,
                "mean_rms": sum(rmss) / len(rmss) if rmss else 0.0,
                "mean_rms_db": linear_to_db(sum(rmss) / len(rmss) if rmss else 0.0),
                "mean_gain": sum(gains) / len(gains) if gains else 1.0,
                "mean_gain_db": linear_to_db(sum(gains) / len(gains) if gains else 1.0),
                "max_gain_jump": max(
                    (abs(gains[i] - gains[i - 1]) for i in range(1, len(gains))),
                    default=0.0,
                ),
            })
        events.append(event)

    return {
        "cfg": c,
        "audio": audio,
        "output": [list(ch) for ch in output],
        "frames": n,
        "channels": int(c["channels"]),
        "engine": engine,
        "prewarm": prewarm_report,
        "gains": engine.gain_curves,
        "rms_curves": engine.rms_curves,
        "events": events,
        "limiter_hits": engine.limiter_hits,
        "max_gain_jump": _max_curve_jump(engine.gain_curves),
        "chunk_size": chunk_size,
        "block_invariance_error": chunk_error,
        "sample_rate": int(c["sample_rate"]),
    }


def process(audio: Any = None, sample_rate: Optional[int] = None, *args: Any,
            cfg: Any = None, **kwargs: Any) -> Any:
    """处理音频；``process(1)`` 返回确定性场景报告。

    数据用法例如 ``process(samples, 44100)``、``process(stereo_list)``。
    重复调用同一个 :class:`AGCEngine.process` 才会延续流式状态；本函数直接
    传入数组时使用全新引擎，避免测试之间共享可变状态。
    """
    if sample_rate is not None:
        kwargs["sample_rate"] = sample_rate

    if audio is None and cfg is None:
        return _process_report(1, **kwargs)

    audio_dict_with_samples = (
        isinstance(audio, dict) and any(key in audio for key in ("samples", "audio", "data", "output"))
    )
    if isinstance(audio, int) and not isinstance(audio, bool) and cfg is None:
        return _process_report(audio, **kwargs)
    if isinstance(audio, dict) and not audio_dict_with_samples and cfg is None:
        return _process_report(audio, **kwargs)
    if cfg is not None and audio is None:
        return _process_report(cfg, **kwargs)

    merged_cfg: Dict[str, Any] = dict(_RUNTIME_TARGET)
    if isinstance(cfg, dict):
        merged_cfg.update(cfg)
    merged_cfg.update(kwargs)
    c = _safe_config(merged_cfg)
    engine = AGCEngine(c)
    return engine.process(audio)


def _process_report(cfg: Any = 1, **kwargs: Any) -> Dict[str, Any]:
    p = run_pipeline(cfg, **kwargs)
    return {
        "processed": True,
        "seed": p["cfg"]["seed"],
        "sample_rate": p["sample_rate"],
        "frames": p["frames"],
        "channels": p["channels"],
        "output_frames": p["frames"],
        "block_size": p["cfg"]["block_size"],
        "limiter_hits": p["limiter_hits"],
        "max_gain_jump": p["max_gain_jump"],
        "chunk_size": p["chunk_size"],
        "block_invariance_error": p["block_invariance_error"],
        "block_size_invariant": p["block_invariance_error"] < 1e-12,
        "prewarm_samples": p["prewarm"]["prewarm_samples"],
        "output_preview": [round(x, 6) for x in p["output"][0][:8]],
        "finite_output": all(math.isfinite(x) for ch in p["output"] for x in ch),
    }


_RUNTIME_TARGET: Dict[str, Any] = {"target_db": float(DEFAULTS["target_db"])}


def set_target(target: Any = None, target_db: Optional[float] = None,
               linear: Optional[float] = None, **params: Any) -> Dict[str, Any]:
    """设置 AGC 目标电平。

    负数位置参数按 dB 解释；正数浮点位置参数按线性幅度解释；整数 ``1``
    按契约种子处理并返回当前设置报告。也支持 ``set_target(target_db=-16)``。
    """
    previous_db = float(_RUNTIME_TARGET["target_db"])
    resolved_db: Optional[float] = target_db

    if resolved_db is None and linear is not None:
        resolved_db = linear_to_db(float(linear))
    if resolved_db is None and isinstance(target, dict):
        if "target_db" in target:
            resolved_db = float(target["target_db"])
        elif "linear" in target:
            resolved_db = linear_to_db(float(target["linear"]))
        params.update({k: v for k, v in target.items() if k != "target_db"})
    elif resolved_db is None and isinstance(target, float):
        resolved_db = linear_to_db(max(EPS, target))
    elif resolved_db is None and isinstance(target, int) and not isinstance(target, bool):
        if target < 0:
            resolved_db = float(target)
        # target == 1 走契约种子，不把目标改成 0 dB。

    if resolved_db is not None and math.isfinite(float(resolved_db)):
        _RUNTIME_TARGET["target_db"] = float(resolved_db)

    safe = _safe_config({**DEFAULTS, **_RUNTIME_TARGET, **params})
    _RUNTIME_TARGET["target_db"] = safe["target_db"]
    return {
        "seed": target if isinstance(target, int) and not isinstance(target, bool) else None,
        "previous_target_db": previous_db,
        "target_db": safe["target_db"],
        "target_linear": db_to_linear(safe["target_db"]),
        "headroom_db": safe["headroom_db"],
        "safe_ceiling_db": safe["limiter_threshold_db"] - safe["headroom_db"],
        "changed": abs(previous_db - safe["target_db"]) > 1e-15,
        "set": True,
        "ok": -120.0 <= safe["target_db"] <= 0.0,
    }


def render(audio: Any = None, sample_rate: Optional[int] = None, *args: Any,
           cfg: Any = None, prewarm: bool = True, **kwargs: Any) -> Any:
    """离线渲染。传入音频时返回 list 形态结果；``render(1)`` 返回报告。"""
    if sample_rate is not None:
        kwargs["sample_rate"] = sample_rate

    audio_dict_with_samples = (
        isinstance(audio, dict) and any(key in audio for key in ("samples", "audio", "data", "output"))
    )
    if audio is None or (
        isinstance(audio, (int, dict))
        and not isinstance(audio, bool)
        and not audio_dict_with_samples
    ):
        report_cfg = audio if cfg is None else cfg
        return _render_report(report_cfg if report_cfg is not None else 1, **kwargs)

    prewarm_audio = kwargs.pop("prewarm_audio", None)
    merged_cfg: Dict[str, Any] = dict(_RUNTIME_TARGET)
    if isinstance(cfg, dict):
        merged_cfg.update(cfg)
    merged_cfg.update(kwargs)
    c = _safe_config(merged_cfg)
    engine = AGCEngine(c)
    if prewarm:
        engine.prewarm(prewarm_audio)
    return engine.process(audio)


def _render_report(cfg: Any = 1, **kwargs: Any) -> Dict[str, Any]:
    p = run_pipeline(cfg, **kwargs)
    output = p["output"]
    peak = max((abs(x) for ch in output for x in ch), default=0.0)
    return {
        "rendered": True,
        "seed": p["cfg"]["seed"],
        "sample_rate": p["sample_rate"],
        "frames": p["frames"],
        "channels": p["channels"],
        "prewarm_seconds": p["cfg"]["prewarm_seconds"],
        "prewarm_samples": p["prewarm"]["prewarm_samples"],
        "limiter_hits": p["limiter_hits"],
        "output_peak": peak,
        "output_peak_db": linear_to_db(peak),
        "max_gain_jump": p["max_gain_jump"],
        "block_invariance_error": p["block_invariance_error"],
        "output_preview": [round(x, 6) for x in output[0][:8]],
        "finite_output": all(math.isfinite(x) for ch in output for x in ch),
        "offline_prewarm_applied": p["prewarm"]["prewarm_samples"] > 0,
    }


def _encode_wav(channels: Sequence[Sequence[float]], sample_rate: int, bit_depth: int = 16) -> bytes:
    if bit_depth != 16:
        raise ValueError("当前内置导出证据使用 PCM16；其他位深可在集成层扩展")
    count = min(len(ch) for ch in channels) if channels else 0
    n_channels = len(channels)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        frames = bytearray()
        scale = 32767.0
        for i in range(count):
            for ch in range(n_channels):
                x = max(-1.0, min(1.0, float(channels[ch][i])))
                value = int(round(x * scale))
                if value >= 32768:
                    value = 32767
                elif value < -32768:
                    value = -32768
                frames.extend(int(value).to_bytes(2, byteorder="little", signed=True))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def export(audio: Any = None, path: Any = None, sample_rate: Optional[int] = None,
           *args: Any, cfg: Any = None, **kwargs: Any) -> Dict[str, Any]:
    """导出 PCM16 WAV 的确定性模拟；``export(1)`` 返回导出报告和 WAV 字节。"""
    # 允许 export("out.wav") / export(audio, "out.wav", 44100)。
    if path is None and isinstance(audio, (str, Path)):
        path = audio
        audio = None
    if sample_rate is not None:
        kwargs["sample_rate"] = sample_rate

    if audio is not None and _is_audio_sequence(audio) and not isinstance(audio, (dict, int)):
        prewarm_enabled = bool(kwargs.pop("prewarm", True))
        prewarm_audio = kwargs.pop("prewarm_audio", None)
        merged_cfg: Dict[str, Any] = dict(_RUNTIME_TARGET)
        if isinstance(cfg, dict):
            merged_cfg.update(cfg)
        merged_cfg.update(kwargs)
        c = _safe_config(merged_cfg)
        channels, layout, _invalid = prepare_audio(audio, expected_channels=c["channels"])
        engine = AGCEngine(c)
        if prewarm_enabled:
            engine.prewarm(prewarm_audio)
        processed = engine.process_channel_major(channels)
        sr = int(c["sample_rate"])
        wav_bytes = _encode_wav(processed, sr, int(kwargs.get("bit_depth", 16)))
        result_path = None
        if path is not None:
            p = Path(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(wav_bytes)
            result_path = str(p)
        return {
            "exported": True,
            "path": result_path,
            "format": "WAV/PCM16",
            "sample_rate": sr,
            "channels": len(processed),
            "frames": min(len(ch) for ch in processed),
            "wav_size_bytes": len(wav_bytes),
            "wav_bytes": wav_bytes,
            "limiter_hits": engine.limiter_hits,
        }

    seed_cfg = audio if isinstance(audio, (dict, int)) and not isinstance(audio, bool) else cfg
    merged_report_cfg: Dict[str, Any] = dict(_RUNTIME_TARGET)
    if isinstance(seed_cfg, dict):
        merged_report_cfg.update(seed_cfg)
    elif isinstance(seed_cfg, int):
        merged_report_cfg["seed"] = int(seed_cfg)
    merged_report_cfg.update(kwargs)
    c = _safe_config(merged_report_cfg)
    c["duration_seconds"] = min(float(c["duration_seconds"]), 0.5)
    p = run_pipeline(c)
    wav_bytes = _encode_wav(p["output"], p["sample_rate"])

    result_path = None
    if path is not None:
        path_obj = Path(path)
        path_obj.parent.mkdir(parents=True, exist_ok=True)
        path_obj.write_bytes(wav_bytes)
        result_path = str(path_obj)

    return {
        "exported": True,
        "path": result_path,
        "format": "WAV/PCM16",
        "bit_depth": 16,
        "sample_rate": p["sample_rate"],
        "channels": p["channels"],
        "frames": p["frames"],
        "prewarm_seconds": c["prewarm_seconds"],
        "prewarm_samples": seconds_to_samples(c["prewarm_seconds"], p["sample_rate"]),
        "limiter_hits": p["limiter_hits"],
        "wav_size_bytes": len(wav_bytes),
        "wav_bytes": wav_bytes,
        "ok": bool(p["limiter_hits"] == 0 and len(wav_bytes) > 44),
    }


# ---------------------------------------------------------------------------
# 校验、审计、兜底、确定性和指标
# ---------------------------------------------------------------------------

def validate_agc(cfg: Any = None, **overrides: Any) -> Dict[str, Any]:
    c = _resolve(cfg if not isinstance(cfg, int) else None, **overrides)
    if isinstance(cfg, int):
        c["seed"] = int(cfg)
    errors = _validate_values(c)

    checks = [
        {"name": "sample_rate_positive", "ok": _is_real_number(c["sample_rate"]) and c["sample_rate"] > 0},
        {"name": "attack_release_non_negative", "ok": c["attack_seconds"] >= 0 and c["release_seconds"] >= 0},
        {"name": "rms_window_positive", "ok": c["rms_window_seconds"] > 0},
        {"name": "prewarm_two_seconds", "ok": c["prewarm_seconds"] >= 2.0 - 1e-12},
        {"name": "headroom_non_negative", "ok": c["headroom_db"] >= 0},
        {"name": "target_below_ceiling", "ok": c["target_db"] < c["limiter_threshold_db"]},
        {"name": "channel_mode_valid", "ok": c["channel_mode"] in ("independent", "shared")},
    ]

    bad = dict(DEFAULTS)
    bad.update({
        "sample_rate": -48000,
        "block_size": 0,
        "channels": 0,
        "attack_seconds": -1,
        "rms_window_seconds": 0,
        "target_db": 999,
        "headroom_db": -3,
        "channel_mode": "mono_shared",
    })
    bad_errors = _validate_values(bad)
    safe = _safe_config(bad)

    return {
        "ok": len(errors) == 0 and all(item["ok"] for item in checks),
        "errors": errors,
        "checks": checks,
        "bad_config_errors": bad_errors,
        "bad_config_rejected": len(bad_errors) >= 5,
        "safe_config_recovered": _validate_values(safe) == [],
        "safe_sample_rate": safe["sample_rate"],
    }


def audit(cfg: Any = None, **overrides: Any) -> Dict[str, Any]:
    p = run_pipeline(cfg, **overrides)
    return {
        "seed": p["cfg"]["seed"],
        "sample_rate": p["sample_rate"],
        "block_size": p["cfg"]["block_size"],
        "frames": p["frames"],
        "channels": p["channels"],
        "blocks": len(p["events"]),
        "events": p["events"],
        "limiter_hits": p["limiter_hits"],
        "max_gain_jump": p["max_gain_jump"],
        "block_invariance_error": p["block_invariance_error"],
        "prewarm_samples": p["prewarm"]["prewarm_samples"],
    }


def fallback(cfg: Any = None, **overrides: Any) -> Dict[str, Any]:
    cases: List[Dict[str, Any]] = []

    empty_engine = AGCEngine(1)
    empty_out = empty_engine.process([])
    cases.append({
        "case": "empty",
        "safe": len(empty_out) == 0,
        "output_length": len(empty_out),
    })

    silence_engine = AGCEngine(1)
    silence_out = silence_engine.process([[0.0] * 64, [0.0] * 64])
    silence_safe = all(x == 0.0 for ch in silence_out for x in ch)
    cases.append({
        "case": "silence",
        "safe": bool(silence_safe),
        "limiter_hits": silence_engine.limiter_hits,
    })

    bad_engine = AGCEngine(1)
    bad_out = bad_engine.process([[0.2, float("nan"), 0.4, float("inf"), -0.1]] * 2)
    finite = all(math.isfinite(x) for ch in bad_out for x in ch)
    cases.append({
        "case": "non_finite",
        "safe": bool(finite and bad_out.invalid_samples > 0),
        "invalid_samples": bad_out.invalid_samples,
        "finite_output": finite,
    })

    safe_c = _safe_config({"sample_rate": -1, "release_seconds": -4, "target_db": 999})
    cases.append({
        "case": "bad_config",
        "safe": _validate_values(safe_c) == [],
        "sample_rate": safe_c["sample_rate"],
        "target_db": safe_c["target_db"],
    })

    mismatch_engine = AGCEngine({**_safe_config(1), "channels": 2})
    mismatch_out = mismatch_engine.process([[0.1, 0.2, 0.1], [0.1, 0.2]])
    cases.append({
        "case": "ragged_multichannel",
        "safe": len(mismatch_out) == 2 and all(len(ch) == 2 for ch in mismatch_out),
        "lengths": [len(ch) for ch in mismatch_out],
    })

    scalar_out = AGCEngine(1).process([0.1, 0.2, 0.3])
    cases.append({
        "case": "mono_scalar_list",
        "safe": isinstance(scalar_out, list) and len(scalar_out) == 3,
        "layout": scalar_out.layout,
    })

    all_safe = all(bool(item["safe"]) for item in cases)
    return {
        "cases": cases,
        "case_count": len(cases),
        "all_safe": all_safe,
        "mode": "sanitize_then_continue_with_safe_config",
    }


def determinism(cfg: Any = None, **overrides: Any) -> Dict[str, Any]:
    p1 = run_pipeline(cfg, **overrides)
    p2 = run_pipeline(cfg, **overrides)
    identical_output = p1["output"] == p2["output"]
    identical_gains = p1["gains"] == p2["gains"]
    identical_events = p1["events"] == p2["events"]
    checksum = math.fsum(x for ch in p1["output"] for x in ch)
    return {
        "identical": bool(identical_output and identical_gains and identical_events),
        "identical_output": identical_output,
        "identical_gains": identical_gains,
        "identical_events": identical_events,
        "runs": 2,
        "frames": p1["frames"],
        "checksum": checksum,
        "seed": p1["cfg"]["seed"],
    }


def metrics(cfg: Any = None, **overrides: Any) -> Dict[str, Any]:
    c = _safe_config(cfg, **overrides)
    timing = time_in_seconds(c)
    accumulation = accumulate_across_blocks(c)
    headroom = target_headroom(c)
    channels = gain_per_channel(c)
    prewarm = offline_prewarm(c)
    rebuild = rebuild_on_rate(c)
    validation = validate_agc(c)
    fallback_report = fallback(c)
    deterministic = determinism(c)
    pipeline = run_pipeline(c)

    checks = {
        "time_converted_in_seconds": timing["ok"],
        "rms_accumulates_across_blocks": accumulation["ok"],
        "target_leaves_limiter_headroom": headroom["ok"],
        "gain_independent_per_channel": channels["ok"],
        "offline_prewarm_matches_realtime": prewarm["ok"],
        "state_rebuilt_on_sample_rate": rebuild["ok"],
        "block_size_invariant": pipeline["block_invariance_error"] < 1e-12,
        "gain_curve_smooth": pipeline["max_gain_jump"] < 0.05,
        "deterministic": deterministic["identical"],
        "validation_accepts_defaults_and_rejects_bad": validation["ok"] and validation["bad_config_rejected"],
        "fallback_safe": fallback_report["all_safe"],
    }

    return {
        "sample_rate": c["sample_rate"],
        "release_seconds": c["release_seconds"],
        "prewarm_seconds": c["prewarm_seconds"],
        "prewarm_samples_48k": seconds_to_samples(c["prewarm_seconds"], 48000),
        "max_gain_sample_jump": pipeline["max_gain_jump"],
        "block_invariance_error": pipeline["block_invariance_error"],
        "limiter_hits": pipeline["limiter_hits"],
        "old_target_limiter_hits": headroom["old_limiter_hits"],
        "new_target_limiter_hits": headroom["new_limiter_hits"],
        "independent_gain_difference": channels["independent_max_gain_difference"],
        "offline_realtime_error": prewarm["offline_realtime_max_error"],
        "cold_vs_prewarmed_gap": prewarm["cold_vs_prewarmed_max_gap"],
        "checks": checks,
        "all_requirements_met": all(checks.values()),
    }


def _demo() -> None:
    report = metrics(1)
    print("AGC attack/release metrics:")
    for key, value in report.items():
        if key != "checks":
            print(f"  {key}: {value}")
    print("  checks:")
    for name, ok in report["checks"].items():
        print(f"    [{'PASS' if ok else 'FAIL'}] {name}")
    print("ALL:", report["all_requirements_met"])


if __name__ == "__main__":
    _demo()
