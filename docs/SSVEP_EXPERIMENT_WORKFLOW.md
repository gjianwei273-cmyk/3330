# 频率筛选、三目标采集与 FBCCA/TRCA 标定

下面从仓库根目录运行，使用[最终版说明](TRCA_VOTE_FINAL.md)中的 Python 环境。所有采集、模型重拟合和离线回放均在本机进行。

## 1. 复测 7、8、9、10 Hz

```powershell
.\.venv\Scripts\python.exe .\src\run_ssvep_frequency_probe.py --board-id 46 --channels 1 2 3 --frequencies 7 8 9 10
```

这条命令用 Windows 原生蓝牙连接 Ganglion。用 BLED112 时改为 `--board-id 1 --serial-port <适配器端口>`。保持 O1/Oz/O2 电极、观看距离、亮度与刷新率一致。按左右键选频，空格打开或停止单块闪烁，Esc 保存退出。频率顺序交错，每档至少做三轮有可用窗口的完整试次。

[探测器](../src/ssvep_frequency_probe.py)跳过闪烁开始的首秒，对 2.5 秒 EEG 窗做去趋势、默认 50 Hz 陷波和 FBCCA，约每 0.25 秒更新。它用基频附近的谱峰与邻带背景计算 SNR。实时预测还检查 SNR、领先差和信号质量。排名先取每次完整试次的基频 SNR 中位数，再跨试次取中位数。少于三次可用试次的频率不会得到排名分数。

看各频率的跨轮 SNR、判对和误判情况，再结合静息误触发与三目标表现决定控制频率。实时预测的频率只是解码结果，试次标签是屏幕实际闪烁的频率。保存目录 `data/frequency_probe/` 下的 `summary.json` 用于看排名，`windows.csv` 用于查看候选、接受结果与谐波得分，`samples.csv` 和 `frames.csv` 用于离线检查。可对一个或多个会话比较不同通道组合：

```powershell
.\.venv\Scripts\python.exe .\src\compare_ssvep_channels.py "data\frequency_probe\会话目录"
```

最终版固定用上方 7 Hz、左侧 8 Hz、右侧 9 Hz。10 Hz 是复测候选，也用于 FBCCA 的 10/11/12 Hz 背景对照。留存的四频复测各会话未达到工具规定的每频三轮排名要求，因此无法从这些记录证明 10 Hz 表现最差，或把最后的三频配置称为自动排名结论。

## 2. 采集有标签的三目标数据

```powershell
.\.venv\Scripts\python.exe -m car.collect_three_target --simulate --practice --windowed
.\.venv\Scripts\python.exe -m car.collect_three_target --board-id 46 --windowed --channel-labels O1 Oz O2 FPz
```

第一条用于熟悉流程。正式采集保留四路原始信号，方向建模只用 CH1=O1、CH2=Oz、CH3=O2。CH4=FPz 用于另行检查额头信号。历史采集使用与三目标控制器共用的刺激代码。如需复查原全屏设置，采集器支持 `--refresh-rate 240`，请以系统实际支持与程序读回结果为准。

确认接线，按空格开始，按提示注视。默认先看中央 15 秒，再做三个交错方向区块，每块每方向 5 次。每次先准备 0.75 秒、注视目标 4 秒、回到中央 1.5 秒。之后做连续方向切换与最终中央静息。失焦、断流、打断或漏做的段应重做。模拟、练习和未完成的记录用于排查流程。

采集程序保存 `samples.csv`、`frames.csv`、`events.json`、`labeled_samples.csv` 和 `metadata.json`。训练按试次和区块划分。中央静息用于测拒识，方向切换用于评估换向，重叠窗口跟随原试次，避免同一数据落入训练和测试。软件时间戳可用于对齐，提示标签代表指定注视方向。

## 3. 标定 FBCCA，训练和回放 TRCA

把下面的 `会话目录` 替换为一次完整正式采集的目录名。选择新的输出路径以保留现有实车模型。

```powershell
$session = "data\three_target\会话目录"
.\.venv\Scripts\python.exe -m car.fit_fbcca_thresholds $session --out "data\fbcca_refit.json"
.\.venv\Scripts\python.exe -X utf8 -m vendor.tdca_ssvep.import_three_target --source $session --out "data\gaze_3s.npz"
.\.venv\Scripts\python.exe -m car.compare_trca_vote $session "data\gaze_3s.npz" --fbcca-config "data\fbcca_refit.json" --out "data\vote_replay.json" --model-out "data\trca_refit.json"
```

- **FBCCA** 使用预设的 7/8/9 Hz 正余弦参考。历史训练主要标定每种健康通道组合的意图门槛。`fit_fbcca_thresholds` 复用[原比较程序](../car/compare_candidates.py)的拟合方法，取初始中央和前两块静息作为负例、前两块注视作为目标例。门槛应用于目标分数减去 10/11/12 Hz 中最高背景分的差值，拟合目标是尽量保留约 95% 的训练注视证据并降低静息接受率。
- **TRCA** 从有效注视段开始约 0.75 秒后按估计刺激周期对齐，每试次最多截一个 3 秒片段。前三路经过连续性、50 Hz 陷波、6–45 Hz 带通及幅度筛选。建模使用前两块通过筛选的试次，每次取前 300 个样本（1.5 秒）。原模型最终纳入各方向 5 个训练试次。每方向拟合空间滤波和相位模板。用初始静息与前两块 REST 的最高方向得分第 95 百分位拟合 TRCA 门槛，下限 0.05，每组至少 5 个静息窗。
- **回放** 使用第三块及切换段，比较方向覆盖、误方向、静息误输出和切换延迟。结果来自同一会话的留出段。跨会话重测可判断模型能否适应另一次佩戴。

若要让 TRCA 拟合沿用已发布的历史 FBCCA 门槛，可省略第三条命令中的 `--fbcca-config`。重拟合产物用于离线检查，最终实车入口继续读取随仓库发布的标定和模型。仓库中的 [vendor/tdca_ssvep](../vendor/tdca_ssvep) 按项目的 TDCA 工具箱提交 `1a59d97` 保存转换和拟合所用的 Python 源码。
