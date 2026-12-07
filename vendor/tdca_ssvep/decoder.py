"""在线/回放共用的判决层：双阈值滞回 + 步进节流。

判决规则（Q16 定稿，来自与用户逐条确认的需求）：

1. 高置信：`best >= t_high` → 发该类字节，进入 DRIVING(dir)；
2. 保持：仍处于 DRIVING(dir)，且 `argmax` 还是 dir、`score[dir] >= t_low`
   → 重发同一个字节（小车每收到一个字节走一步，所以要“重发”才会继续走）；
3. 其余：退回 IDLE，**不发任何字节**（`S` 是停止字节，不在判决路径里用）。

同方向连续重发之间至少隔 `step_interval` 秒（Q17：一步 5 cm、0.6 s → 约 8 cm/s），
换向与停止立即生效、不受节流限制。

阈值来源：显式参数 > 模型 meta（训练时用 OOF 分数标定）> 0.0。
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np

BAD = float("nan")


def _model_value(model, attr: str, key: str):
    """先看模型对象上的属性，再看模型 meta（train 标定后存进去的）。"""
    value = getattr(model, attr, None)
    if value is not None:
        return value
    return (getattr(model, "meta_", None) or {}).get(key)


@dataclass
class DecodeResult:
    """单窗的原始判决结果（不含动作语义）。"""

    index: int          # 类别下标；-1 表示拒绝/STOP
    freq: float | None
    command: str
    score: float
    scores: list[float]


@dataclass
class Action:
    """一次判决**对小车**的动作：真正要不要写串口、写哪个字节。"""

    result: DecodeResult
    command: str | None          # 要发给小车的指令；None 表示这一步不动
    state: str                   # "idle" | "driving"
    reason: str                  # high / hold / bad / throttle / low
    throttled: bool = False

    @property
    def moved(self) -> bool:
        return self.command is not None


class Decoder:
    """把单窗 EEG 变成「走一步 / 不动」的动作。

    两种用法：
      - `step(window, now)`：在线动作层（双阈值滞回 + 节流），返回 `Action`；
      - `push(window)`：旧接口，只做「阈值 + 连续一致缓冲」，返回 `DecodeResult`，
        replay/evaluate 等离线代码仍可用。
    """

    def __init__(self, model, freqs, commands: dict, threshold: float | None = None,
                 buffer_size: int = 2, threshold_low: float | None = None,
                 step_interval: float = 0.0, emit_stop_byte: bool = False):
        self.model = model
        self.freqs = [float(f) for f in freqs]
        self.commands = {float(k): v for k, v in commands.items()}
        self.buffer_size = max(1, int(buffer_size))
        self.buffer = deque(maxlen=self.buffer_size)

        # 阈值：显式参数 > 模型属性 > 模型 meta（训练时标定写进去的）> 0.0
        high = threshold
        if high is None:
            high = (_model_value(model, "threshold_high_", "threshold_high")
                    or _model_value(model, "threshold_", "threshold") or 0.0)
        low = threshold_low
        if low is None:
            low = _model_value(model, "threshold_low_", "threshold_low")
        self.threshold_high = float(high)
        # 低阈值缺省时退化回高阈值，等于“不带滞回”
        self.threshold_low = float(self.threshold_high if low is None else low)
        self.step_interval = max(0.0, float(step_interval))
        self.emit_stop_byte = bool(emit_stop_byte)

        # 滞回状态
        self.state = "idle"
        self.drive_index: int | None = None
        self._streak: deque[int] = deque(maxlen=self.buffer_size)
        self._last_command: str | None = None
        self._last_step_t: float | None = None

    # ------------------------------------------------------------------ 基础
    @property
    def threshold(self) -> float:
        """兼容旧代码：`threshold` 指高置信阈值。"""
        return self.threshold_high

    def reset(self) -> None:
        self.buffer.clear()
        self._streak.clear()
        self._last_command = None
        self._last_step_t = None
        self.drive_index = None
        self.state = "idle"

    def _score(self, window) -> DecodeResult:
        arr = np.asarray(window, dtype=float)
        if arr.size == 0 or not np.all(np.isfinite(arr)):
            return DecodeResult(-1, None, "STOP", BAD, [BAD] * len(self.freqs))
        scores = self.model.predict_scores(window)
        scores = np.asarray(scores, dtype=float).reshape(-1)
        if scores.size != len(self.freqs) or not np.all(np.isfinite(scores)):
            return DecodeResult(-1, None, "STOP", BAD, [BAD] * len(self.freqs))
        idx = int(scores.argmax())
        freq = self.freqs[idx]
        return DecodeResult(idx, freq, self.commands.get(freq, "STOP"),
                            float(scores[idx]), [float(s) for s in scores])

    # -------------------------------------------------------------- 旧接口
    def score(self, window) -> DecodeResult:
        """只算分数与最佳类，不推进任何状态；结果可传给 push()/step() 复用。"""
        return self._score(window)

    def push(self, window, res: DecodeResult | None = None) -> DecodeResult:
        """阈值 + 连续一致缓冲（与原始脚本 BUFFER_SIZE 的行为一致）。

        `res` 可传入已算好的 `_score(window)`：离线回放里窗级与动作级要问同一窗两次，
        打分是最贵的一步，传进来就只算一次。
        """
        res = self._score(window) if res is None else res
        if res.index < 0:
            self.buffer.clear()
            return res
        self.buffer.append(res.index if res.score >= self.threshold_high else -1)
        if len(self.buffer) == self.buffer.maxlen and len(set(self.buffer)) == 1:
            decided = self.buffer[0]
        else:
            decided = -1
        freq = self.freqs[decided] if decided >= 0 else None
        command = self.commands.get(freq, "STOP") if freq is not None else "STOP"
        return DecodeResult(decided, freq, command, res.score, res.scores)

    # -------------------------------------------------------------- 动作层
    def step(self, window, now: float | None = None,
             res: DecodeResult | None = None) -> Action:
        """一次判决 → 一步动作（或不动）。`res` 语义同 `push()`。"""
        now = time.monotonic() if now is None else float(now)
        res = self._score(window) if res is None else res
        if res.index < 0:
            stop = self._halt()
            return Action(res, stop, "idle", "bad")
        idx, best = res.index, res.score

        # 1) 高置信：进入/继续该方向（进入与换向都要连续 buffer_size 次一致）
        if best >= self.threshold_high:
            self._streak.append(idx)
            confirmed = (len(self._streak) == self._streak.maxlen
                         and len(set(self._streak)) == 1)
            if confirmed:
                if self.state != "driving" or self.drive_index != idx:
                    self.state, self.drive_index = "driving", idx
                    self._last_command = None      # 换向不受节流限制
                return self._emit(res, now, "high")
            # 还没连续够次数：不动，但保留正在确认的方向
            return Action(res, None, "idle", "confirm")

        self._streak.clear()

        # 2) 保持：还在走这个方向，且它自己的分数仍过低置信阈值
        if self.state == "driving" and self.drive_index is not None:
            if idx == self.drive_index and res.scores[idx] >= self.threshold_low:
                return self._emit(res, now, "hold")

        # 3) 其余：停下来（默认什么都不发；--emit-stop-byte 打开才发一次停止字节）
        stop = self._halt()
        return Action(res, stop, "idle", "low")

    def _emit(self, res: DecodeResult, now: float, reason: str) -> Action:
        cmd = res.command
        if (self.step_interval > 0 and cmd == self._last_command
                and self._last_step_t is not None
                and now - self._last_step_t < self.step_interval):
            return Action(res, None, self.state, "throttle", throttled=True)
        self._last_command = cmd
        self._last_step_t = now
        return Action(res, cmd, self.state, reason)

    def _halt(self) -> str | None:
        """回到 IDLE；若刚从 DRIVING 退出且打开了 emit_stop_byte，返回 "STOP"。"""
        was_driving = self.state == "driving"
        self.state = "idle"
        self.drive_index = None
        self._streak.clear()
        self._last_command = None
        self._last_step_t = None
        if was_driving and self.emit_stop_byte:
            self._last_command = "STOP"
            return "STOP"
        return None
