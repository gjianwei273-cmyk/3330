# BMEG3330 脑控小车最终版

项目最终选用 **FBCCA + TRCA 普通投票版**。操作者注视屏幕上的三个闪烁目标之一，电脑从枕区 EEG 识别方向，再通过蓝牙串口向小车发送指令。

## 设备与接线

| 设备 | 用途与配置 |
| --- | --- |
| OpenBCI Ganglion | 4 通道 EEG 板，200 Hz。在 Windows 上默认用原生蓝牙连接，BrainFlow 板卡 ID 为 `46`。 |
| EEG 电极 | 按下表保留项目实际布置。参考与地电极沿用实验室确认的接法。 |
| Windows 电脑与显示器 | Python 3.11、BrainFlow、Pygame。`--windowed` 使用窗口模式，保留桌面刷新率设置。 |
| 蓝牙串口小车 | 车端需识别 `F/L/R/S`，串口速率 `9600`。本项目启动示例使用 `COM10`。 |

| Ganglion 通道 | 电极位置 | 最终版用途 |
| --- | --- | --- |
| CH1 | O1（左枕区） | SSVEP 方向识别 |
| CH2 | Oz（正中枕区） | SSVEP 方向识别 |
| CH3 | O2（右枕区） | SSVEP 方向识别 |
| CH4 | FPz（前额正中） | 保留实验接线，用于额头拦截对照。最终启动命令关闭额头拦截，CH4 不参与方向判断或触发停车。 |

O1、Oz、O2 覆盖左右与中线枕区，用来采集对视觉闪烁的稳态视觉诱发电位（SSVEP）。程序逐路检查信号质量，根据当前健康且对齐的通道选择标定。TRCA 模型提供 CH2、CH2+CH3、CH1+CH2+CH3 三组模板。其他组合若有 FBCCA 标定，则只用 FBCCA。通道组合改变后重新确认方向。

## 刺激与控制

| 注视目标 | 频率 | 小车指令 |
| --- | --- | --- |
| 上方 `UP` | 7 Hz | `F` 前进 |
| 左侧 `LEFT` | 8 Hz | `L` 左转 |
| 右侧 `RIGHT` | 9 Hz | `R` 右转 |
| `STOP` | 无 | `S` 停车 |

1. 程序使用 1.5 秒 EEG 窗口（300 个样本），约每 0.2 秒更新。程序用 50 Hz 陷波减弱工频干扰，并检查平坦通道、幅度和时序异常。
2. FBCCA（滤波器组典型相关分析）比较 EEG 与目标频率及其谐波的匹配程度。TRCA（任务相关成分分析）将 EEG 与已有模板比较，并根据 EEG 时间戳估算刺激相位。
3. 两个模型各自检查分数与领先差。单方有合格票时可采用该票。双方同向时采用较低的证据分。双方冲突或都弃权时输出 `STOP`。启动一个方向需连续两次确认，切换方向先停车。
4. 暂停、退出或有效判定超时（约 0.5 秒）时，程序通过串口发送停车指令。`Space` 暂停或恢复，`Esc` 停车并退出。

## 从仓库根目录运行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r car\requirements-trca-vote.txt
.\.venv\Scripts\python.exe -m car.run_trca_vote_car --windowed --car-port COM10
```

若 Windows 给小车分配了其他串口，将 `COM10` 改为实际端口。使用 BLED112 接脑电板时，额外指定 `--board-id 1 --serial-port <脑电适配器端口>`。脑电与小车使用不同的连接。启动前关闭占用设备的 OpenBCI GUI 或串口监视器，首次实车试跑时先架空车轮，确认 `Esc` 能让车辆停下。

仅检查 EEG 和刺激界面时，可使用无车预览：

```powershell
.\.venv\Scripts\python.exe -m car.run_trca_vote_preview --windowed
```

## 代码与复现

频率复测、带标签采集、FBCCA 门槛标定与 TRCA 拟合的步骤见[实验复现指南](SSVEP_EXPERIMENT_WORKFLOW.md)。

| 路径 | 内容 |
| --- | --- |
| [实车入口](../car/run_trca_vote_car.py) | 要求指定小车串口，启动投票模式。 |
| [投票解码器](../car/run_trca_vote_preview.py) 与 [模型实现](../car/trca_vote_model.py) | 时间对齐、FBCCA 与 TRCA 证据、投票与方向确认。 |
| [实时控制](../car/practical_fbcca.py) | 采集、显示、串口输出及判定超时保护。 |
| [TRCA 模型](../car/calibration/trca_vote_20261129.json) 与 [FBCCA 标定](../results/three_way_d2e616a_20261129/configuration.json) | 启动时直接加载，使用现有参数即可运行。 |
| [实时入口测试](../car/tests/test_trca_vote_live.py) | 检查启动命令、解码行为与模拟串口。 |

运行后在 `results/runtime/` 查看 `trca_vote_car_*.events.jsonl`，其中记录活动通道、两套分数、判定原因与输出指令。相邻 `.json` 文件保存运行和软件显示时序摘要。

```powershell
.\.venv\Scripts\python.exe -m unittest car.tests.test_trca_vote_live -v
```

模型是项目内校准结果。换操作者、接线或显示设置后，需重新验证识别表现。软件测试使用模拟串口，实际接收效果、停车距离和现场识别准确率需用实车测量。发布包提供电脑端代码和模型，车端使用已有兼容固件。
