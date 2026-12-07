"""Read-only desktop/power diagnostics and scoped Windows DPI awareness.

Never changes desktop resolution, refresh rate, scaling or power schemes.
"""
from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class DisplayEnvironment:
    pixel_size: tuple[int, int] | None = None
    refresh_hz: int | None = None
    ac_online: bool | None = None


def _dpi_api():
    api = ctypes.windll.user32.SetThreadDpiAwarenessContext
    api.argtypes = [ctypes.c_void_p]
    api.restype = ctypes.c_void_p
    return api


def enter_dpi_context() -> int | None:
    """Make only the pygame owner thread per-monitor-v2 aware until close()."""
    if sys.platform != 'win32':
        return None
    try:
        return _dpi_api()(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        return None


def restore_dpi_context(previous: int | None) -> None:
    if previous is not None and sys.platform == 'win32':
        _dpi_api()(ctypes.c_void_p(previous))


class _DisplayMode(ctypes.Structure):
    """DEVMODEW display union layout (220 bytes on Windows)."""
    _fields_ = [
        ('device', ctypes.c_wchar * 32), ('spec', ctypes.c_uint16),
        ('driver', ctypes.c_uint16), ('size', ctypes.c_uint16), ('extra', ctypes.c_uint16),
        ('fields', ctypes.c_uint32), ('x', ctypes.c_int32), ('y', ctypes.c_int32),
        ('orientation', ctypes.c_uint32), ('fixed', ctypes.c_uint32),
        ('color', ctypes.c_int16), ('duplex', ctypes.c_int16), ('yres', ctypes.c_int16),
        ('tt', ctypes.c_int16), ('collate', ctypes.c_int16), ('form', ctypes.c_wchar * 32),
        ('pixels', ctypes.c_uint16), ('bits', ctypes.c_uint32),
        ('width', ctypes.c_uint32), ('height', ctypes.c_uint32),
        ('flags', ctypes.c_uint32), ('hz', ctypes.c_uint32),
        ('icmmethod', ctypes.c_uint32), ('icmintent', ctypes.c_uint32),
        ('media', ctypes.c_uint32), ('dither', ctypes.c_uint32),
        ('reserved1', ctypes.c_uint32), ('reserved2', ctypes.c_uint32),
        ('panwidth', ctypes.c_uint32), ('panheight', ctypes.c_uint32),
    ]


class _PowerStatus(ctypes.Structure):
    _fields_ = [('ac', ctypes.c_uint8), ('flag', ctypes.c_uint8),
                ('percent', ctypes.c_uint8), ('reserved', ctypes.c_uint8),
                ('life', ctypes.c_uint32), ('full', ctypes.c_uint32)]


def read_environment() -> DisplayEnvironment:
    if sys.platform != 'win32':
        return DisplayEnvironment()
    size = hz = ac = None
    try:
        mode = _DisplayMode()
        mode.size = ctypes.sizeof(mode)
        if ctypes.windll.user32.EnumDisplaySettingsW(None, -1, ctypes.byref(mode)):
            size = (int(mode.width), int(mode.height))
            hz = int(mode.hz) if mode.hz > 1 else None
        power = _PowerStatus()
        if ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power)) and power.ac in (0, 1):
            ac = bool(power.ac)
    except (AttributeError, OSError):
        pass
    return DisplayEnvironment(size, hz, ac)
