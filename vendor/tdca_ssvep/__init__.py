"""tdca_ssvep：基于 TDCA 的 SSVEP 小车控制项目。

与原始 SSVEP_CCA_CAR.py 的接口保持一致：3 s 分析窗、0.2 s 滑步、
单字节串口命令 F/B/L/R/S。TDCA 与 FBCCA 的差异只体现在“打分”函数，
因此替换发生在解码器内部，采集与小车控制流程不变。
"""
from .config import SSVEPConfig
from .decoder import Decoder, DecodeResult
from .tdca import TDCA, TRCA, load_model

__all__ = ["SSVEPConfig", "Decoder", "DecodeResult", "TDCA", "TRCA", "load_model"]
__version__ = "0.1.0"
