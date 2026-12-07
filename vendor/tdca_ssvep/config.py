"""项目全局配置（单一数据源）。

硬件/范式参数凡原始代码未给出的，均在注释里以“(待补充：…)”标出。
"""
from __future__ import annotations

from dataclasses import dataclass, field


# 原 SSVEP_CCA_CAR.py 中的串口协议：F/B/L/R/S 单字节
DEFAULT_COMMANDS = {
    7.0: "LEFT",
    8.0: "UP",
    9.0: "RIGHT",
}

# 原代码 SERIAL_MAPPING；DOWN/'B' 在本项目无对应目标，保留以兼容旧固件
DEFAULT_SERIAL_MAPPING = {
    "UP": b"F",
    "DOWN": b"B",
    "LEFT": b"L",
    "RIGHT": b"R",
    "STOP": b"S",
}


@dataclass(frozen=True)
class SSVEPConfig:
    """一次实验/一个受试者的完整配置。

    与原代码保持一致的部分：
      fs=200、4 个 EEG 通道、3 s 分析窗、0.2 s 滑步、单字节串口命令。
    新增的部分：TDCA 需要的校准参数与滤波参数。
    """

    # ---- 采集 ----
    fs: int = 200
    # 原代码用 BoardShim.get_eeg_channels(...)[:4]，即板卡 EEG 通道列表的前 4 个。
    # 用户实机：Fpz、O1、O2、Oz，参考=左耳、接地=右耳。
    # 注意 Fpz 在前额，SSVEP 幅值弱于枕区且易混入眼动/眨眼；
    # 若想只用枕区三导，把 eeg_channels 改成 (1, 2, 3) 并重新采集即可
    # （dataset 会校验 meta 中 eeg_channels 一致，混用会报错）。
    eeg_channels: tuple[int, ...] = (0, 1, 2, 3)
    electrodes: tuple[str, ...] = ("Fpz", "O1", "O2", "Oz")   # 与 eeg_channels 顺序对应
    reference_electrode: str = "left_ear"      # 参考电极：左耳
    ground_electrode: str = "right_ear"        # 接地/偏置：右耳
    bci_port: str = "COM5"          # 原代码 BCI_PORT
    # 驱动方式：原代码写死 GANGLION_NATIVE_BOARD（走系统蓝牙、忽略串口）。
    # "auto" = 有 VID 2458 的 dongle 就用 GANGLION_BOARD（走它的串口），否则用原生蓝牙。
    # 手动指定："GANGLION_BOARD"（dongle 串口）/"GANGLION_NATIVE_BOARD"（系统蓝牙）。
    board_id_name: str = "GANGLION_NATIVE_BOARD"

    # ---- 小车串口 ----
    car_port: str = "COM7"          # 原代码 CAR_BT_PORT
    car_baud: int = 9600            # 原代码 CAR_BAUD_RATE
    serial_mapping: dict = field(default_factory=lambda: dict(DEFAULT_SERIAL_MAPPING))

    # ---- 被试/会话标识（写入数据集 meta） ----
    subject: str = "sub01"          # (待补充：真实被试编号)
    session: str = "s1"

    # ---- 刺激 ----
    freqs: tuple[float, ...] = (7.0, 8.0, 9.0)
    commands: dict = field(default_factory=lambda: dict(DEFAULT_COMMANDS))

    # ---- 解码 ----
    win_time: float = 3.0           # 分析窗长（秒）
    slide_step: float = 0.2         # 滑窗步长（秒）
    buffer_size: int = 2            # 连续 N 次相同才输出（原代码 BUFFER_SIZE）

    # ---- TDCA 超参数 ----
    n_delay: int = 5                # 时-空延拓延迟点数 l
    n_fbands: int = 5               # 滤波器组子带数
    fband_lo: float = 6.0
    fband_hi: float = 45.0          # 与原代码一致的上限；可调到 90 利用更高次谐波
    n_components: int = 1           # Fisher 判别成分数
    n_harmonics: int = 3            # 参考信号谐波数（与原代码一致）
    # 相位搜索步数：0 = 论文式「窗起点=刺激起点」；在线任意相位滑窗建议 8。
    # 原因：TDCA 的模板是时间锁相的，窗起点偏移会显著掉点，详见 README。
    n_phase_shifts: int = 0

    # ---- 其他 ----
    # 工频陷波：实机需要 50 Hz（大陆电网），在各自解码器内部于带通之前施加，
    # 因此离线/在线/回放三条路径自动一致，采集到的数据仍保存为未陷波的原始数据。
    notch_hz: float | None = 50.0
    notch_q: float = 30.0           # 陷波品质因数，越大陷波越窄
    random_seed: int = 2024

    @property
    def win_samples(self) -> int:
        return int(round(self.win_time * self.fs))

    @property
    def step_samples(self) -> int:
        return max(1, int(round(self.slide_step * self.fs)))

    @property
    def n_classes(self) -> int:
        return len(self.freqs)

    @property
    def bands(self) -> tuple[tuple[float, float], ...]:
        """FBCCA 风格子带：从 lo 起每 8 Hz 一个，上限 fband_hi。"""
        out = []
        nyq = self.fs / 2.0
        hi = min(self.fband_hi, 0.95 * nyq)
        for k in range(self.n_fbands):
            lo = self.fband_lo + 8.0 * k
            if lo >= hi - 2.0:       # 带宽过窄则不再增加子带
                break
            out.append((lo, hi))
        return tuple(out)

    def command_of(self, freq: float) -> str:
        return self.commands[float(freq)]
