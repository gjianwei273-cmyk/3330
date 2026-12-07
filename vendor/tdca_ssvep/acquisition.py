"""数据采集：按原始范式（提示 + 3 s 闪烁 + 休息）采集带标签的 SSVEP 试次。

流程：连接板卡 → 打开刺激窗口 → 逐轮提示目标（只亮目标方块，到时自动开始）→
      三方块同时闪烁 win_time 秒（与采集同一时刻开始）→
      截取窗口 → 幅度检查（超阈值就作废并自动重采这一轮）→ 休息 → 下一轮。
只有 ESC 会中止；中止时已采到的试次仍会落盘。

本模块只对接真实板卡（Ganglion），不含任何模拟/假数据分支：
需要合成数据做离线管线验证时用 tdca_ssvep.synthetic，它不经过采集流程。

刺激与采集的时间对齐：
    n0 = 闪烁开始前板卡缓冲里的采样数
    n1 = 闪烁结束后的采样数
    win = 截取窗口长度
    窗口覆盖 [n1-win, n1)，刺激起点在 n0，于是
        onset_offset = n0 - (n1 - win)
    = 0  窗口正好从刺激起点开始
    > 0  窗口起点晚于刺激起点，开头有 offset 个点被挤掉
    < 0  窗口起点早于刺激起点，开头有 |offset| 个静息点
    每试次的 offset 写进 meta["onset_offsets"] 与 meta["trials"]，
    训练/分析时可以据此把窗对齐到刺激相位 0（TDCA 的模板是时间锁相的）。

分段写盘：默认每 segment_rounds 轮切一个新文件（sub01_s1.npz → _part2 → _part3 …），
为的是单次采集不超过缓冲回绕、也不会因为中途崩溃丢掉整场。

输出 .npz 与 dataset.py 约定一致，可直接用于训练。
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import SSVEPConfig
from .dataset import save_dataset
from .signal import bandpass
from .signal import notch as signal_notch
from .stimulus import POSITION_CN


def _make_board(cfg: SSVEPConfig):
    from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams

    # 驱动方式决定 serial_port 有没有用：经典 GANGLION_BOARD 走 dongle 串口，
    # 原生 GANGLION_NATIVE_BOARD 走系统蓝牙、完全忽略串口号。混用＝插好了也连不上。
    from .check_board import resolve_board

    board_name, why = resolve_board(cfg.board_id_name)
    params = BrainFlowInputParams()
    if board_name == "GANGLION_BOARD":
        params.serial_port = cfg.bci_port
    board_id = getattr(BoardIds, board_name)
    way = f"dongle 串口 {cfg.bci_port}" if board_name == "GANGLION_BOARD" else "系统蓝牙 BLE（无需 COM 口）"
    print(f"[board] 驱动 {board_name}（{why}），{way}")
    board = BoardShim(board_id, params)
    return board, board_id


def onset_offset(n0: int, n1: int, win: int) -> int:
    """刺激起点相对「截取窗口第一个采样点」的偏移（单位：采样点）。

    n0 = 闪烁开始前的缓冲采样数，n1 = 闪烁结束后的缓冲采样数，win = 窗口长度。
    窗口覆盖 [n1-win, n1)，刺激起点在 n0 → offset = n0 - (n1 - win)。
    offset=0 表示窗口第一点就是刺激起点；正数表示窗口滞后（丢头），
    负数表示窗口里含刺激前的静息段。
    """
    return int(n0 - (n1 - win))


class Recorder:
    """薄封装：启动流、取最近 n 个采样点、读取当前缓冲采样数。"""

    def __init__(self, cfg: SSVEPConfig | None = None):
        self.cfg = cfg or SSVEPConfig()
        self.board = None
        self.eeg_channels: list[int] = []

    def start(self, settle: float = 3.0) -> None:
        from brainflow.board_shim import BoardShim, LogLevels

        self.board, self.board_id = _make_board(self.cfg)
        # 关掉 brainflow 的英文调试日志：控制台只留本项目的中文日志（出问题时用 check_board 单独看）
        BoardShim.set_log_level(LogLevels.LEVEL_OFF)
        self.board.prepare_session()
        self.board.start_stream()
        time.sleep(settle)
        self.eeg_channels = BoardShim.get_eeg_channels(self.board_id)[: len(self.cfg.eeg_channels)]

    def window(self, n_samples: int) -> np.ndarray:
        data = self.board.get_current_board_data(n_samples)
        if data.shape[1] < n_samples:
            raise RuntimeError(f"板卡缓冲不足：{data.shape[1]} < {n_samples}，请加大缓冲或降低滑步")
        return data[self.eeg_channels, -n_samples:]

    def count(self) -> int:
        """板卡缓冲里未被读走的采样点数，用于给刺激起点打样本序号。

        注意：这是 BrainFlow 的“当前缓冲长度”，不是绝对时间戳。默认缓冲 450000 点
        （@200 Hz ≈ 37 min）在这之前一直单调增长；超长采集一旦回绕，onset_offset
        就会失真，所以一次别采超过 ~30 分钟（或用 --segment-rounds 分段写入）。
        取不到时返回 -1（此时 onset_offset 无意义，meta 里会体现为 -1）。
        """
        if self.board is None:
            return -1
        try:
            return int(self.board.get_board_data_count())
        except Exception:
            return -1

    def stop(self) -> None:
        """停流并释放会话；两步各自容错，避免 stop_stream 失败导致会话泄漏。"""
        board, self.board = self.board, None
        if board is None:
            return
        try:
            board.stop_stream()
        except Exception:
            pass
        try:
            board.release_session()
        except Exception:
            pass


def wait_for_samples(rec: Recorder, n_samples: int, timeout: float = 5.0,
                     poll: float = 0.05) -> bool:
    """等板卡缓冲至少攒够 n_samples 个点再开始第一轮。

    刚 start_stream 时缓冲里可能不足一个分析窗（蓝牙起流 + 板卡内部缓冲），
    第一个试次直接取窗会抛 RuntimeError，整场采集就白跑。返回是否等到。
    """
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if rec.count() >= n_samples:
            return True
        time.sleep(poll)
    print(f"[acquire] ⚠ 等了 {timeout:g} s 缓冲仍不足 {n_samples} 点"
          f"（当前 {rec.count()}），第一轮可能取窗失败")
    return False


def onset_tolerance(fs: int) -> int:
    """刺激起点允许的抖动（采样点），按 50 ms 折算。

    蓝牙链路和板卡缓冲会带来几毫秒抖动，窗起点比刺激起点早 1–2 个点（5–10 ms）
    完全正常，不该当成“不同步”报警；超过 50 ms 才算真的错位。
    """
    return max(1, int(round(0.05 * fs)))


def trial_plan(n_classes: int, blocks: int, trials: int, rounds: int,
               rng: np.random.Generator) -> list[int]:
    """生成「第 i 轮看哪一类」的序列。

    rounds > 0：直接做 rounds 轮（一轮 = 一次闪烁 + 一次休息），类别按整周期轮转，
                保证三类数量最多差 1，不会出现某一类偏多；
    rounds <= 0：沿用原逻辑 blocks × trials 个类别排列（每排列含全部类别），
                即共 blocks × trials × n_classes 轮。
    """
    seq: list[int] = []
    if rounds and rounds > 0:
        while len(seq) < rounds:
            seq.extend(int(c) for c in rng.permutation(n_classes))
        return seq[:rounds]
    for _ in range(max(0, blocks * trials)):
        seq.extend(int(c) for c in rng.permutation(n_classes))
    return seq


def _stim_meta(cfg: SSVEPConfig, box_size: int, windowed: bool) -> dict:
    """刺激呈现参数写进 meta：以后看数据就知道当时是怎么闪的。"""
    return {
        "mode": "sine",                       # v = 0.5*(1+sin(2πft))，与原始脚本一致
        "box_size": int(box_size),
        "fullscreen": not windowed,
        "freqs": list(cfg.freqs),             # 第 i 个方块 = freqs[i]
        "positions": {cfg.command_of(f): POSITION_CN.get(cfg.command_of(f), cfg.command_of(f))
                      for f in cfg.freqs},
        "phase_at_onset": 0.0,                # 闪烁起点固定为 sin 相位 0
        "onset_offset_unit": "samples",       # meta["onset_offsets"] 的单位
        "note": "三个方块同时闪烁；onset_offset 见 acquisition.onset_offset 的说明",
    }


def reject_reason(x: np.ndarray, reject_uv: float = 100.0,
                  reject_p2p: float = 150.0) -> str | None:
    """幅度检查：返回作废原因（中文），合格返回 None。

    眨眼、咬牙、动一下都会在 4 导上留下远超 SSVEP 的幅度；这类试次留着会让 Fisher
    把它当成判别信息学进去（Fisher 只会降权，不会剔除）。默认阈值：任一采样点
    |x| > 100 µV，或某导峰峰值 > 150 µV，就算坏轮。

    注意 `x` 应当先过 `reject_prep()`：电极阻抗偏高时原始信号里 50 Hz 与宽带噪声
    能到上千 µV，直接拿原始幅度判会把所有轮都判坏。
    """
    if reject_uv <= 0 and reject_p2p <= 0:
        return None
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return "空窗"
    peak = float(np.max(np.abs(arr)))
    if reject_uv > 0 and peak > reject_uv:
        return f"峰值 {peak:.0f} µV > {reject_uv:g} µV"
    p2p = float(np.max(np.ptp(arr, axis=-1))) if arr.ndim > 1 else float(np.ptp(arr))
    if reject_p2p > 0 and p2p > reject_p2p:
        return f"峰峰值 {p2p:.0f} µV > {reject_p2p:g} µV"
    return None


def reject_prep(x: np.ndarray, fs: float, notch_hz: float | None = None,
                notch_q: float = 30.0, lo: float = 6.0, hi: float = 45.0) -> np.ndarray:
    """把窗口按解码器同一套预处理过一遍（去均值 → 陷波 → 带通），再做幅度检查。

    这样阈值量的是“解码器真正看到的那段信号”，不会因为工频抬升而被全判坏。
    """
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return arr
    arr = arr - arr.mean(axis=-1, keepdims=True)
    if notch_hz:
        arr = signal_notch(arr, float(fs), float(notch_hz), float(notch_q))
    return bandpass(arr, float(fs), lo, hi)


def segment_path(out: Path, part: int) -> Path:
    """第 1 段就用 out 本身，第 k>1 段加 _partk 后缀（便于 train --data glob）。"""
    out = Path(out)
    if part <= 1:
        return out
    return out.with_name(f"{out.stem}_part{part}{out.suffix}")


def _save_part(path: Path, xs: list, ys: list, trials: list, cfg: SSVEPConfig, *,
               box_size: int, windowed: bool, cue_time: float, rest: float,
               part: int, segment_rounds: int, reject_uv: float, reject_p2p: float,
               rejected: list) -> Path:
    """把当前累积的试次写成一段 .npz（meta 与 dataset.py 约定一致）。"""
    X = np.stack(xs)
    y = np.asarray(ys, np.int32)
    meta = {"fs": cfg.fs, "freqs": list(cfg.freqs),
            "eeg_channels": list(cfg.eeg_channels), "win_time": cfg.win_time,
            "subject": cfg.subject, "session": cfg.session,
            # 通道位置与参考/接地：写进 meta，便于以后回溯是哪种导联配置
            "electrodes": list(cfg.electrodes),
            "reference": cfg.reference_electrode, "ground": cfg.ground_electrode,
            "bci_port": cfg.bci_port,
            # 刺激呈现参数 + 每轮的刺激起点偏移（数据与刺激时段的对齐凭据）
            "stim": _stim_meta(cfg, box_size, windowed),
            "part": int(part),
            "segment_rounds": int(segment_rounds),
            "cue_time": float(cue_time),
            "rest_time": float(rest),
            "onset_tolerance": onset_tolerance(cfg.fs),
            "onset_offsets": [t["onset_offset"] for t in trials],
            "trials": trials,
            "reject_uv": float(reject_uv),
            "reject_p2p": float(reject_p2p),
            "rejected": rejected,          # 作废并被重采的轮次（原因 + 幅度）
            "source": "tdca_ssvep.acquisition"}
    return save_dataset(path, X, y, meta)


def acquire(cfg: SSVEPConfig, out: str, blocks: int = 5, trials: int = 6,
            rest: float = 1.5, seed: int | None = None,
            box_size: int = 250, windowed: bool = False, show_labels: bool = True,
            rounds: int = 0, cue_time: float = 1.0, per_class: int = 0,
            segment_rounds: int = 30, reject_uv: float = 100.0,
            reject_p2p: float = 150.0, max_retry: int = 2) -> Path | None:
    """采集主循环。

    轮次：一轮 = 提示(cue_time 秒，自动) → 闪烁(win_time 秒，同时采集) → 休息(rest 秒)。
       rounds > 0   ：只做 rounds 轮（类别均衡轮转）；
       per_class > 0：每类采 per_class 次，共 per_class × 类别数 轮；
       都为 0       ：沿用原逻辑，共 blocks × trials × 类别数 轮。
    全流程不需要按键：休息结束自动进入下一轮提示与闪烁；只有 ESC 会中止。

    坏轮：幅度超阈值（|x|>reject_uv 或峰峰值>reject_p2p）就作废并自动重采这一轮，
          单轮最多重采 max_retry 次；仍不合格就收下并记进 meta["rejected"]。
    分段：每 segment_rounds 轮写一个新文件（0 表示不切）。
    """
    rng = np.random.default_rng(cfg.random_seed if seed is None else seed)
    win = cfg.win_samples
    if rounds and rounds > 0:
        n_rounds = int(rounds)
    elif per_class and per_class > 0:
        n_rounds = int(per_class) * cfg.n_classes
    else:
        n_rounds = 0
    plan = trial_plan(cfg.n_classes, blocks, trials, n_rounds, rng)
    total = len(plan)
    out = Path(out)
    existing = ([out] if out.exists() else []) + list(out.parent.glob(out.stem + '_part*.npz'))
    if existing:
        raise FileExistsError(f"采集文件已存在，避免覆盖已有脑电数据，请更换输出文件名：{existing}")

    from .stimulus import RENDER_FPS, SSVEPWindow

    rec = Recorder(cfg)
    ui = SSVEPWindow(cfg, box_size=box_size, fullscreen=not windowed, show_labels=show_labels)

    xs: list = []
    ys: list = []
    all_ys: list = []
    trial_info: list = []
    rejected: list = []
    rejected_mark = 0
    saved_paths: list[Path] = []
    part = 1
    done = 0
    failure: Exception | None = None

    def flush() -> None:
        """把累积的试次落盘并开始新的一段（没有数据就什么都不做）。"""
        nonlocal xs, ys, trial_info, part
        if not xs:
            return
        nonlocal rejected_mark
        path = _save_part(segment_path(out, part), xs, ys, trial_info, cfg,
                          box_size=box_size, windowed=windowed, cue_time=cue_time,
                          rest=rest, part=part, segment_rounds=segment_rounds,
                          reject_uv=reject_uv, reject_p2p=reject_p2p,
                          rejected=rejected[rejected_mark:])
        rejected_mark = len(rejected)
        saved_paths.append(path)
        print(f"[acquire] 已写入 {path}  X={np.stack(xs).shape}（累计 {done}/{total} 轮）")
        xs, ys, trial_info = [], [], []
        part += 1

    try:
        # start() / open() 都放进 try：任何一步失败都要走 finally 释放板卡与窗口，
        # 否则「窗口打不开」会把 BrainFlow 会话留在后台，下次 prepare_session 直接报占用。
        rec.start()
        ui.open()
        print(f"[acquire] 共 {total} 轮（每类约 {total // cfg.n_classes} 次；一轮 = 提示 {cue_time:g} s → "
              f"闪烁 {cfg.win_time:g} s → 休息 {rest:g} s），无需按键，ESC 可随时中止")
        if segment_rounds and segment_rounds > 0:
            print(f"[acquire] 每 {segment_rounds} 轮写一个新文件："
                  f"{out.name} → {segment_path(out, 2).name} → …（训练用 --data \"{out.parent}/{out.stem}*.npz\"）")
        if reject_uv > 0 or reject_p2p > 0:
            print(f"[acquire] 坏轮自动重采：|x|>{reject_uv:g} µV 或峰峰值>{reject_p2p:g} µV，"
                  f"单轮最多重采 {max_retry} 次")
        wait_for_samples(rec, win, timeout=5.0)

        for seq_index, c in enumerate(plan, 1):
            freq = float(cfg.freqs[c])
            name = cfg.command_of(freq)
            cn = POSITION_CN.get(name, name)

            accepted = False
            reason = ""
            for attempt in range(max_retry + 1):
                tag = "" if attempt == 0 else f"（补采 {attempt}/{max_retry}）"

                # ---- 1) 提示阶段：只亮目标方块，到时自动开始（不按键） ----
                t_cue = time.perf_counter()
                while True:
                    left = cue_time - (time.perf_counter() - t_cue)
                    if left <= 0:
                        break
                    ui.draw(0.0, phase="cue", target=name,
                            status=f"第 {seq_index}/{total} 轮{tag} — 请注视{cn}方块（{freq:g} Hz）",
                            sub=f"{left:.1f} s 后自动开始闪烁 · ESC 中止（已采数据会保存）")
                    ui.clock.tick(RENDER_FPS)
                    if "ESC" in ui.poll():
                        raise KeyboardInterrupt

                # ---- 2) 闪烁 + 采集：两者同一时刻开始，并记下刺激起点的样本序号 ----
                n0 = rec.count()
                t0 = time.perf_counter()
                while True:
                    elapsed = time.perf_counter() - t0
                    if elapsed >= cfg.win_time:
                        break
                    ui.draw(elapsed, phase="flash", target=name,
                            status=f"第 {seq_index}/{total} 轮{tag} — 注视{cn}（{freq:g} Hz）",
                            sub=f"采集中 {elapsed:.1f} / {cfg.win_time:g} s")
                    ui.clock.tick(RENDER_FPS)
                    if "ESC" in ui.poll():
                        raise KeyboardInterrupt
                n1 = rec.count()

                x = rec.window(win)
                off = onset_offset(n0, n1, win)
                tol = onset_tolerance(cfg.fs)
                bad = reject_reason(
                    reject_prep(x, cfg.fs, cfg.notch_hz, cfg.notch_q),
                    reject_uv, reject_p2p)

                # ---- 3) 休息（补采时也先歇一下，避免连着眨眼） ----
                t_end = time.perf_counter() + rest
                while time.perf_counter() < t_end:
                    ui.draw(0.0, phase="rest",
                            status=f"第 {seq_index}/{total} 轮完成 — 请放松",
                            sub=f"下一轮 {max(0.0, t_end - time.perf_counter()):.1f} s 后自动开始 · ESC 中止")
                    ui.clock.tick(max(15, RENDER_FPS // 2))
                    if "ESC" in ui.poll():
                        raise KeyboardInterrupt

                if bad is not None and attempt < max_retry:
                    print(f"[{seq_index}/{total}] ✗ 作废（{bad}）→ 重采这一轮")
                    rejected.append({"round": seq_index, "command": name,
                                     "freq": freq, "attempt": attempt + 1, "reason": bad})
                    continue

                # 收下（可能是重试用完仍不合格的那次）
                xs.append(x)
                ys.append(c)
                all_ys.append(c)
                done += 1
                trial_info.append({
                    "index": done, "round": seq_index, "attempt": attempt + 1,
                    "command": name, "freq": freq,
                    "onset_offset": off,
                    # 起点落在窗内（允许 ±tol 抖动）才算“这段信号确实对应本次闪烁”
                    "onset_in_window": bool(-tol <= off < win),
                    "rejected": bad,           # 重试用完仍不合格时记下原因，否则 None
                })
                if bad is not None:
                    rejected.append({"round": seq_index, "command": name, "freq": freq,
                                     "attempt": attempt + 1, "reason": bad, "kept": True})
                    print(f"[{seq_index}/{total}] ⚠ 重采 {max_retry} 次后仍超阈值（{bad}），照收但已标记")
                flag = "" if -tol <= off < win else f"  ⚠ 刺激起点偏离窗内 {tol} 点"
                print(f"[{done}/{total}] {cn} {freq:g} Hz{tag} — 刺激起点在窗内偏移 {off:+d} 点{flag}")
                accepted = True
                break

            if not accepted:               # 理论上不会走到（循环里必 break 或抛异常）
                continue
            if segment_rounds and segment_rounds > 0 and len(xs) >= segment_rounds:
                flush()
                # 切文件时多给 5 s 休息，顺便让人知道数据已经安全落盘
                t_end = time.perf_counter() + 5.0
                while time.perf_counter() < t_end:
                    ui.draw(0.0, phase="rest",
                            status=f"已保存第 {part - 1} 段（{saved_paths[-1].name}）",
                            sub=f"继续下一段 · {max(0.0, t_end - time.perf_counter()):.1f} s 后自动开始"
                                " · ESC 中止")
                    ui.clock.tick(max(15, RENDER_FPS // 2))
                    if "ESC" in ui.poll():
                        raise KeyboardInterrupt
    except KeyboardInterrupt:
        print("[acquire] 用户中止，保存已采集部分")
    except Exception as exc:                      # 板卡/显示异常：先落盘再抛出
        failure = exc
        print(f"[acquire] 采集异常中止（{type(exc).__name__}: {exc}），先保存已采集部分")
    finally:
        ui.close()
        rec.stop()

    if done == 0:
        # 第一轮提示阶段就按了 ESC（或一开始就起流失败）：不要写一个“空数据集”，
        # 否则训练阶段会拿到 0 个试次、在交叉验证里抛一句看不懂的错。
        print("[acquire] 没有采到任何一轮，未写入文件")
        if failure is not None:
            raise failure
        return None
    flush()

    # ---------------- 收尾统计（Q19：采完当场就能判断要不要补采） ----------------
    y_all = np.asarray(all_ys, np.int32) if all_ys else np.asarray([], np.int32)
    print(f"[acquire] 完成 {done}/{total} 轮，共 {len(saved_paths)} 个文件：")
    for p in saved_paths:
        print(f"           {p}")
    if rejected:
        n_rej = sum(1 for r in rejected if not r.get("kept"))
        n_kept = sum(1 for r in rejected if r.get("kept"))
        print(f"[acquire] 坏轮：作废重采 {n_rej} 次，重采后仍不合格 {n_kept} 次"
              f"（明细见 meta['rejected']）")
    if y_all.size:
        counts = np.bincount(y_all, minlength=cfg.n_classes)
        dist = "  ".join(f"{POSITION_CN.get(cfg.command_of(float(f)), f)}={int(counts[i])}"
                         for i, f in enumerate(cfg.freqs))
        print(f"[acquire] 本次采集类别分布：{dist}")
        if n_missing := int((counts == 0).sum()):
            print(f"[acquire] ⚠ 有 {n_missing} 类一个试次都没有，训练前请补采")
    if failure is not None:                     # 数据已落盘，再把异常抛给调用方（GUI 会显示 ✘）
        raise failure
    return saved_paths[0]


def main(argv=None) -> int:
    cfg = SSVEPConfig()
    ap = argparse.ArgumentParser(description="SSVEP 数据采集")
    ap.add_argument("--out", default=str(Path("data") / f"{cfg.subject}_s1.npz"))
    ap.add_argument("--blocks", type=int, default=5, help="轮数取默认值时：block 数")
    ap.add_argument("--trials", type=int, default=6, help="每 block 每类试次数")
    ap.add_argument("--rounds", type=int, default=0,
                    help="总轮数（一轮 = 一次闪烁 + 一次休息）；0 表示按 --per-class 或 blocks×trials 自动算")
    ap.add_argument("--per-class", type=int, default=0, dest="per_class",
                    help="每类采多少次（共 每类次数×类别数 轮）；给了 --rounds 时以 --rounds 为准")
    ap.add_argument("--cue", type=float, default=1.0,
                    help="每轮闪烁前的提示时长（秒），到时自动开始闪烁，默认 1.0")
    ap.add_argument("--rest", type=float, default=1.5, help="轮间休息秒数")
    ap.add_argument("--seed", type=int, default=None, help="轮次顺序的随机种子")
    ap.add_argument("--segment-rounds", type=int, default=30, dest="segment_rounds",
                    help="每多少轮切一个新文件（0 = 不切），默认 30")
    ap.add_argument("--reject-uv", type=float, default=100.0, dest="reject_uv",
                    help="坏轮判定：任一采样点幅度超过该值（µV）就作废重采；0 = 不检查")
    ap.add_argument("--reject-p2p", type=float, default=150.0, dest="reject_p2p",
                    help="坏轮判定：某导峰峰值超过该值（µV）就作废重采；0 = 不检查")
    ap.add_argument("--max-retry", type=int, default=2, dest="max_retry",
                    help="同一轮最多自动重采几次（默认 2）")
    ap.add_argument("--bci-port", default=None,
                    help="Ganglion 串口，如 COM6；缺省用 config.py 的 bci_port")
    ap.add_argument("--board", default=None,
                    choices=["auto", "GANGLION_BOARD", "GANGLION_NATIVE_BOARD"],
                    help="驱动方式：GANGLION_BOARD=走 dongle 串口；GANGLION_NATIVE_BOARD=走系统蓝牙"
                         "（忽略串口）；默认系统蓝牙，auto 按 dongle 检测选择")
    ap.add_argument("--box-size", type=int, default=250, help="刺激方块边长（像素）")
    ap.add_argument("--windowed", action="store_true", help="刺激窗口不用全屏（便于调试）")
    ap.add_argument("--no-labels", action="store_true", help="不画方块下方的频率标签（仅调试用）")
    args = ap.parse_args(argv)
    if args.bci_port:
        # 只覆盖串口，其余参数仍来自 config.py（Ganglion 蓝牙 dongle 的 COM 号常变）
        cfg = replace(cfg, bci_port=args.bci_port)
    if args.board:
        cfg = replace(cfg, board_id_name=args.board)
    acquire(cfg, args.out, args.blocks, args.trials, args.rest, args.seed,
            box_size=args.box_size, windowed=args.windowed, show_labels=not args.no_labels,
            rounds=args.rounds, cue_time=args.cue, per_class=args.per_class,
            segment_rounds=args.segment_rounds, reject_uv=args.reject_uv,
            reject_p2p=args.reject_p2p, max_retry=args.max_retry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
