# BMEG3330 脑控小车

最终选用 **FBCCA + TRCA 普通投票版**。OpenBCI Ganglion 以 200 Hz 采集 O1、Oz、O2 的枕区脑电，识别对应 7、8、9 Hz 的三个注视目标，并通过 Windows 蓝牙串口控制小车。

[设备、通道接线与控制流程](docs/TRCA_VOTE_FINAL.md)

## 启动

先按[运行文件](docs/TRCA_VOTE_FINAL.md#运行文件)一节，将项目本地已有的模型和标定文件复制到对应路径。

在仓库根目录打开 PowerShell，使用 Python 3.11。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r car\requirements-trca-vote.txt
.\.venv\Scripts\python.exe -m car.run_trca_vote_car --windowed --car-port COM10
```

`COM10` 填小车实际串口，`Space` 暂停或恢复，`Esc` 停车退出。

## 验证

```powershell
.\.venv\Scripts\python.exe -m unittest car.tests.test_trca_vote_live -v
```

仓库包含 Windows 电脑端代码、项目说明和模拟串口测试。模型与标定文件由项目本地提供。
