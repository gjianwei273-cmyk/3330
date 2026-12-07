"""Ganglion 连接自检：指定一个 COM 口，采几秒数据，判断到底卡在哪一步。

用途：插上 Ganglion 后 `-m tdca_ssvep.acquisition` 报错或一直没数据时，先跑这个模块定位问题：

  python -m tdca_ssvep.check_board --list              # 只看本机枚举到的串口
  python -m tdca_ssvep.check_board --port COM6         # 用 COM6 实测 4 秒
  python -m tdca_ssvep.check_board --port COM6 --seconds 8

每一步都会打印结论（串口是否存在 → 能否打开 → 能否起流 → 收到的数据是否像脑电），
并把常见的失败原因（dongle 没插、串口被占用、蓝牙没配对、电极没贴上）翻成中文提示。
退出码：0 = 连接并可读；1 = 失败。
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from .config import SSVEPConfig

# 蓝牙 dongle / USB 转串口常见的描述关键字，用来在多个串口里猜哪个是 Ganglion
_DONGLE_HINTS = ("USB SERIAL", "FTDI", "CP210", "CH340", "SILICON LABS", "BLUETOOTH", "BLE", "BCI",
                 "蓝牙", "标准串行", "STANDARD SERIAL")


def list_ports() -> list[tuple[str, str, str]]:
    """枚举本机串口，返回 [(设备名, 描述, 硬件 ID)]；没有 pyserial 时抛 RuntimeError。"""
    try:
        from serial.tools import list_ports as lp
    except Exception as exc:  # pragma: no cover - 依赖缺失时才会走到
        raise RuntimeError(
            "没有安装 pyserial，无法枚举串口。请先执行：\n"
            "  C:\\Programming\\anaconda3\\envs\\py313\\python.exe -m pip install pyserial"
        ) from exc
    return [(p.device, p.description or "", p.hwid or "") for p in lp.comports()]


def _is_spp(hwid: str) -> bool:
    """这个口是不是 Windows 蓝牙 SPP（hwid 以 `BTHENUM` 开头）——耳机/手机的虚拟串口，BrainFlow 连不上。"""
    return hwid.upper().startswith("BTHENUM")


def guess_ganglion(ports: list[tuple[str, str, str]]) -> list[str]:
    """按描述/硬件 ID 猜哪些串口像 Ganglion 的 dongle（只是提示，不自动选择）。

    蓝牙 SPP 口（`BTHENUM\\...`）一律不猜：它们通常是耳机或手机的虚拟串口，
    BrainFlow 用不了，混进来只会误导。全机串口描述都相同时也没有区分度，返回空。
    """
    hits: list[str] = []
    for device, desc, hwid in ports:
        if _is_spp(hwid):
            continue
        blob = f"{desc} {hwid}".upper()
        if any(h in blob for h in _DONGLE_HINTS):
            hits.append(device)
    if hits and len(hits) == len(ports) and len(ports) > 1:
        return []
    return hits


def find_dongle(ports: list[tuple[str, str, str]]) -> str | None:
    """按 USB VID 找 Ganglion 自带的 BLE dongle（Bluegiga BLED112，VID 2458）。

    这个 dongle 在系统里显示成“USB 串行设备 (COMx)”（usbser 驱动），
    BrainFlow 的 Ganglion 驱动走的就是它；没插 dongle 时，串口列表里只剩下
    “蓝牙链接上的标准串行”这类 SPP 口，BrainFlow 一定连不上。

    pyserial 的 hwid 在不同后端里写法不同：Windows 上是
    `USB VID:PID=2458:0001 SER=1 LOCATION=1-3`，所以这里同时认
    `VID:PID=2458:0001`、`VID_2458`/`PID_0001`（注册表风格）和“USB 串行设备”这个描述。
    """
    for device, desc, hwid in ports:
        blob = hwid.upper().replace(" ", "")
        if _is_spp(hwid):
            continue
        if ("2458" in blob and "0001" in blob) or "VID_2458" in blob:
            return device
        if "USB串行" in desc or "USB SERIAL" in desc.upper():
            return device
    return None


def dongle_tip(ports: list[tuple[str, str, str]]) -> str:
    """给出“dongle 在不在”的一句话结论，给 --list / 界面提示共用。"""
    if not ports:
        return ("没有检测到任何串口：Ganglion 附带的 BLE dongle（系统里叫“USB 串行设备”，"
                "VID 2458）没插、或没被识别。把它插到 USB 口，等几秒后点“刷新串口”。")
    dongle = find_dongle(ports)
    if dongle:
        return f"Ganglion 的 BLE dongle 在 {dongle}，优先用它。"
    names = "、".join(p[0] for p in ports)
    return (f"串口列表里没有 Ganglion 的 BLE dongle（VID 2458，系统显示“USB 串行设备”），"
            f"只有：{names}。这些多半是蓝牙 SPP 口，BrainFlow 连不上——请插上 dongle 后刷新串口。")


def resolve_board(name: str | None = None) -> tuple[str, str]:
    """决定用哪个 BrainFlow board id，返回 (名字, 理由)。

    两种驱动走的完全是两条路，混用就是“插好了也连不上”的最常见原因：

    - ``GANGLION_BOARD``（经典，ID 1）：通过 dongle 的**串口**通信，
      所以 ``params.serial_port`` 必须设成那个 “USB 串行设备 (COMx)”。
    - ``GANGLION_NATIVE_BOARD``（原生，ID 46）：通过**系统蓝牙**做 BLE 扫描，
      ``serial_port`` 被完全忽略——插着 dongle 也帮不上忙，Com5 写了也白写。

    显式给了名字就照办；否则看本机有没有 VID 2458 的 dongle 再决定——
    但“有 dongle”不等于“经典方式能用”（dongle 被别的程序占着、固件不对、
    或者插的其实是别的 USB 串口设备），所以探测一次经典方式，失败就退回原生。
    """
    if name and name.strip().upper() not in ("AUTO", ""):
        return name.strip(), "显式指定"
    try:
        ports = list_ports()
    except RuntimeError:
        ports = []
    dongle = find_dongle(ports)
    if dongle:
        ok, msg, dt = probe("GANGLION_BOARD", dongle, timeout=3.0)
        if ok:
            return "GANGLION_BOARD", f"检测到 dongle {dongle} 且经典方式可连（{dt:.1f} s）"
        return ("GANGLION_NATIVE_BOARD",
                f"有 dongle {dongle} 但经典方式连不上（{msg}）→ 改用系统蓝牙")
    return "GANGLION_NATIVE_BOARD", "没检测到 dongle → 走系统蓝牙（原生方式）"


def probe(board_name: str, port: str | None = None, timeout: float = 8.0) -> tuple[bool, str, float]:
    """不查串口列表，直接按给定 board id 试着起流，返回 (是否成功, 错误摘要, 耗时秒)。

    耗时是重要线索：经典方式几毫秒就失败＝串口打不开；
    原生方式要等 6 秒左右＝它在做蓝牙扫描，串口号对它是无关的。
    """
    from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams, LogLevels

    BoardShim.set_log_level(LogLevels.LEVEL_OFF)
    params = BrainFlowInputParams()
    if port:
        params.serial_port = port
    params.timeout = int(max(1, timeout))
    try:
        board_id = BoardIds[board_name]
    except KeyError:
        return False, f"未知板卡名 {board_name}", 0.0
    board = BoardShim(board_id, params)
    t0 = time.perf_counter()
    try:
        board.prepare_session()
    except Exception as exc:                       # BrainFlowError 等
        return False, f"{type(exc).__name__}: {exc}", time.perf_counter() - t0
    try:
        board.start_stream()
        time.sleep(0.6)
        count = board.get_board_data_count()
        if count <= 0:
            return False, "起流成功但 0.6 s 内没收到数据（Ganglion 可能没开机/电量不足）", \
                time.perf_counter() - t0
        return True, f"收到 {count} 个采样点", time.perf_counter() - t0
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", time.perf_counter() - t0
    finally:
        try:
            board.stop_stream()
        except Exception:
            pass
        try:
            board.release_session()
        except Exception:
            pass


def sweep(port: str | None = None, timeout: float = 8.0) -> int:
    """两种驱动各试一遍，直接告诉你哪条路能通。

    插着 dongle 却用 GANGLION_NATIVE_BOARD、或者反过来没 dongle 却写死串口，
    都会表现为“明明插好了却连不上”，这个命令就是用来一次排除这种可能的。
    """
    if not port:
        try:
            ports = list_ports()
        except RuntimeError:
            ports = []
        port = find_dongle(ports)
    print(f"[sweep] 目标串口：{port or '（无，原生方式不需要）'}；每种方式最多等 {timeout:g} s")
    results: list[tuple[str, bool, str, float]] = []
    for name, way in (("GANGLION_BOARD", "经典：dongle 串口"),
                      ("GANGLION_NATIVE_BOARD", "原生：系统蓝牙")):
        ok, msg, dt = probe(name, port, timeout=timeout)
        results.append((name, ok, msg, dt))
        flag = "[OK]  " if ok else "[失败]"
        print(f"{flag} {name:<22}{way:<16}{dt:5.2f} s  {msg}")

    good = [r for r in results if r[1]]
    print()
    if good:
        name = good[0][0]
        print(f"[结论] 用 {name} 能连上。")
        if name == "GANGLION_BOARD":
            print(f"       界面上把“板卡驱动”选成 GANGLION_BOARD，串口选 {port}；"
                  f"命令行加 --board GANGLION_BOARD --bci-port {port}")
        else:
            print("       界面上把“板卡驱动”选成 GANGLION_NATIVE_BOARD（不需要 dongle，"
                  "但要打开 Windows 蓝牙，并确认 Ganglion 没被手机/其它电脑占着）")
        return 0

    classic, native = results
    print("[结论] 两种方式都没连上。按下面顺序排查：")
    if not port and classic[3] < 1.0:
        print("  1) 没有串口可开（经典方式毫秒级失败）→ dongle 没插/没识别，先解决这个；")
    else:
        print("  1) 经典方式打不开串口 → 换 USB 口、确认 dongle 是“USB 串行设备 (COMx)”；")
    print(f"  2) 原生方式 {native[3]:.1f} s 才失败 → 它在做蓝牙扫描：打开 Windows 蓝牙、"
          f"确认 Ganglion 已开机（侧面开关）且没被手机 App 连着；")
    print("  3) 电极/电量：Ganglion 电量低时会开机但连不上，先充电 30 分钟；")
    print("  4) 换一台电脑或用手机 App 试，能连上说明 Ganglion 本身没问题。")
    return 1


def print_ports() -> list[tuple[str, str, str]]:
    ports = list_ports()
    if not ports:
        print("[提示] 本机一个串口都没有。")
        print(f"       {dongle_tip(ports)}")
        return ports
    print(f"[提示] 本机共 {len(ports)} 个串口：")
    for device, desc, hwid in ports:
        print(f"  {device:<8} {desc}")
    dongle = find_dongle(ports)
    if dongle:
        print(f"[提示] Ganglion 的 BLE dongle 在 {dongle}（系统名“USB 串行设备”），优先用它。")
    guessed = guess_ganglion(ports)
    if guessed:
        print(f"[提示] 看起来像 Ganglion dongle 的是：{', '.join(guessed)}（供参考，仍以实际为准）")
    elif not dongle:
        print("[提示] 认不出哪个是 Ganglion dongle（本机串口描述相同，没有区分度）。")
        print("       请逐个试：--port COM3 / --port COM4 …，能采到数据的就是它。")
    else:
        print("       也可以逐个试：--port COM3 / --port COM4 …，能采到数据的就是它。")
    if not dongle:
        print(f"[提示] {dongle_tip(ports)}")
    return ports


def check(port: str, seconds: float = 4.0, board_name: str | None = None,
          cfg: SSVEPConfig | None = None) -> int:
    """打开指定串口采 seconds 秒，逐通道给出幅度统计与结论。"""
    cfg = cfg or SSVEPConfig()
    board_name, why = resolve_board(board_name or cfg.board_id_name)
    port = port.strip().upper()
    if board_name == "GANGLION_BOARD" and not port:
        print("[错误] 没有指定串口。先在界面顶部的“Ganglion 串口”里选一个，或加 --port COM6。")
        return 1

    # 1) 串口是否存在
    if board_name == "GANGLION_BOARD":
        try:
            ports = list_ports()
        except RuntimeError as exc:
            print(f"[错误] {exc}")
            return 1
        devices = [d.upper() for d, _, _ in ports]
        if port not in devices:
            print(f"[错误] dongle 串口 {port} 不在列表里。可用：{', '.join(devices) or '无'}")
            return 1

    try:
        from brainflow.board_shim import BoardIds, BoardShim, BrainFlowInputParams, LogLevels
    except Exception as exc:
        print(f"[错误] 没有安装 brainflow，无法连接 Ganglion：{exc}")
        print("       请用 GUI 选定的解释器安装：python -m pip install brainflow")
        return 1

    try:
        # BrainFlow 默认把英文调试日志刷到 stderr，会盖住中文结论；这里只留错误级
        BoardShim.set_log_level(LogLevels.LEVEL_OFF)
    except Exception:
        pass

    try:
        board_id = BoardIds[board_name]
    except KeyError:
        print(f"[错误] 未知板卡名 {board_name}（可选：{', '.join(b.name for b in BoardIds)}）")
        return 1

    params = BrainFlowInputParams()
    if board_name == "GANGLION_BOARD":
        params.serial_port = port
    params.timeout = 8
    board = BoardShim(board_id, params)

    # 2) 能否打开串口
    endpoint = port if board_name == "GANGLION_BOARD" else "系统蓝牙 BLE（无需 COM 口）"
    print(f"[提示] 正在连接 {endpoint}（{board_name}；{why}）…")
    try:
        board.prepare_session()
    except Exception as exc:
        try:
            board.release_session()
        except Exception:
            pass
        print(f"[错误] 连接 {endpoint} 失败：{exc}")
        if board_name == "GANGLION_NATIVE_BOARD":
            print("       注意：原生方式（GANGLION_NATIVE_BOARD）走系统蓝牙，"
                  "**串口号对它没有意义**——插着 dongle 也帮不上忙。")
            print("       打开 Windows 蓝牙，确认 Ganglion 已开机，退出 OpenBCI GUI/手机等占用程序后重试。")
            return 1
        print("       常见原因，按顺序排查：")
        print("       1) 这个口被别的程序占着（BrainFlow 旧进程、OpenBCI GUI、串口助手都算）")
        print("       2) dongle 没插稳，或者刚插上、系统还没分配好（等 2 秒再刷新）")
        print("       3) 串口号选错了：设备管理器里“端口(COM 和 LPT)”看实际编号")
        print("       4) 换一个 USB 口重插 dongle，避免 USB 集线器")
        return 1
    print(f"[OK] 已连接 {endpoint}")

    # 3) 能否起流并收到数据
    try:
        board.start_stream()
        print(f"[提示] 已起流，采集 {seconds:.1f} 秒（请保持不动、正常注视屏幕）…")
        time.sleep(seconds)
        data = board.get_board_data()
    finally:
        try:
            board.stop_stream()
        except Exception:
            pass
        try:
            board.release_session()
        except Exception:
            pass

    fs = BoardShim.get_sampling_rate(board_id)
    eeg = BoardShim.get_eeg_channels(board_id)[: len(cfg.eeg_channels)]
    if data.size == 0 or data.shape[1] < int(fs * 0.5):
        print(f"[错误] 只收到 {data.shape[1] if data.size else 0} 个采样点，"
              f"不足 0.5 秒（采样率 {fs} Hz）。")
        print("       串口能打开但没数据，通常是蓝牙链路断了：")
        print("       · 电极没贴上/参考电极悬空 → Ganglion 会自动断开，重新戴好再试")
        print("       · dongle 离头环太远、电量低")
        print("       · 先关掉所有其它 BrainFlow 进程再重试")
        return 1

    labels = list(cfg.electrodes)[: len(eeg)]
    print(f"[OK] 收到 {data.shape[1]} 个采样点（{data.shape[1] / fs:.1f} 秒，{fs} Hz）")
    print(f"{'通道':<8}{'电极':<8}{'均值':>10}{'标准差':>10}{'峰峰值':>10}   (单位 µV)")
    stds: list[float] = []
    for ch, name in zip(eeg, labels + [f"ch{i}" for i in range(len(eeg) - len(labels))]):
        x = np.asarray(data[ch], dtype=float)
        std = float(np.std(x))
        stds.append(std)
        print(f"{ch:<8}{name:<8}{np.mean(x):>10.1f}{std:>10.1f}{np.ptp(x):>10.1f}")

    flat = [n for n, s in zip(labels, stds) if s < 1.0]
    huge = [n for n, s in zip(labels, stds) if s > 200.0]

    # 工频占比：所有通道都被 50 Hz 淹没，几乎一定是参考/接地没接好
    freqs = np.fft.rfftfreq(data.shape[1], d=1.0 / fs)
    band = (freqs >= 45.0) & (freqs <= 55.0)
    shares: list[float] = []
    for ch in eeg:
        row = np.asarray(data[ch], dtype=float)
        row = row - row.mean()
        power = np.abs(np.fft.rfft(row)) ** 2
        total = float(power.sum()) or 1.0
        shares.append(float(power[band].sum()) / total)
    mains = [(n, s) for n, s in zip(labels, shares) if s > 0.5]

    print("")
    if flat and len(flat) == len(labels):
        print("[错误] 所有通道都几乎是一条直线（σ<1 µV）：电极没接触上，或参考/接地没戴好。")
        print("       请把 Fpz/O1/O2/Oz 的导电膏/盐水处理一遍，参考=左耳、接地=右耳，再测一次。")
        return 1
    if flat:
        print(f"[提示] 这些通道几乎是直线（σ<1 µV）：{', '.join(flat)}，检查对应电极。")
    if mains:
        detail = "，".join(f"{n} {s * 100:.0f}%" for n, s in mains)
        print(f"[提示] 这些通道一半以上的能量都在 45–55 Hz 工频上（{detail}）："
              "多半是电极干/没贴紧，或参考电极（左耳）没接好——参考一悬空，四导会一起被工频淹没。")
        print("       先关掉附近的充电器/显示器电源试试；再给电极补导电膏，重新夹好参考与接地。")
    if huge:
        print(f"[提示] 这些通道幅度过大（σ>200 µV）：{', '.join(huge)}，多为接触不良或动了一下。")
    if not flat and not huge and not mains:
        print("[OK] 四个通道的幅度都在正常脑电范围，连接可用。可以开始采集了。")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Ganglion 连接自检")
    ap.add_argument("--port", default="", help="Ganglion 串口，如 COM6；--sweep 时可省略（自动找 dongle）")
    ap.add_argument("--seconds", type=float, default=4.0, help="采多少秒（默认 4）")
    ap.add_argument("--board", default=None,
                    help="BrainFlow 板卡名：GANGLION_BOARD（dongle 串口）或 "
                         "GANGLION_NATIVE_BOARD（系统蓝牙）；不给则按有没有 dongle 自动选")
    ap.add_argument("--sweep", action="store_true",
                    help="两种驱动各试一遍，直接给出“哪条路能通”（连不上时先跑这个）")
    ap.add_argument("--timeout", type=float, default=8.0, help="--sweep 每种方式最多等几秒")
    ap.add_argument("--list", action="store_true", help="只列出本机串口，不连接")
    args = ap.parse_args(argv)

    if args.sweep:
        return sweep(args.port or None, timeout=args.timeout)

    if args.list:
        ports = print_ports()
        return 0 if ports else 1
    return check(args.port, args.seconds, args.board)


if __name__ == "__main__":
    raise SystemExit(main())
