"""Temporary primary-monitor refresh requests and software frame observations."""
import ctypes
from dataclasses import dataclass, field
import sys

import numpy as np


@dataclass
class Mode:
    width: int
    height: int
    hz: int
    bits: int
    native: object = field(default=None, repr=False)


class WindowsDisplay:
    def __init__(self):
        if sys.platform != 'win32':
            raise OSError('automatic refresh selection is available on Windows only')
        from ctypes import wintypes as w

        class DevMode(ctypes.Structure):
            _fields_ = [('dmDeviceName', w.WCHAR*32), ('dmSpecVersion', w.WORD),
                        ('dmDriverVersion', w.WORD), ('dmSize', w.WORD), ('dmDriverExtra', w.WORD),
                        ('dmFields', w.DWORD), ('dmPositionX', w.LONG), ('dmPositionY', w.LONG),
                        ('dmDisplayOrientation', w.DWORD), ('dmDisplayFixedOutput', w.DWORD),
                        ('dmColor', ctypes.c_short), ('dmDuplex', ctypes.c_short),
                        ('dmYResolution', ctypes.c_short), ('dmTTOption', ctypes.c_short),
                        ('dmCollate', ctypes.c_short), ('dmFormName', w.WCHAR*32),
                        ('dmLogPixels', w.WORD)] + [(name, w.DWORD) for name in (
                            'dmBitsPerPel', 'dmPelsWidth', 'dmPelsHeight', 'dmDisplayFlags',
                            'dmDisplayFrequency', 'dmICMMethod', 'dmICMIntent', 'dmMediaType',
                            'dmDitherType', 'dmReserved1', 'dmReserved2', 'dmPanningWidth', 'dmPanningHeight')]
        self.DevMode = DevMode
        self.user32 = ctypes.WinDLL('user32', use_last_error=True)
        self.user32.EnumDisplaySettingsW.argtypes = [w.LPCWSTR, w.DWORD, ctypes.POINTER(DevMode)]
        self.user32.EnumDisplaySettingsW.restype = w.BOOL
        self.user32.ChangeDisplaySettingsExW.argtypes = [w.LPCWSTR, ctypes.POINTER(DevMode),
                                                        w.HWND, w.DWORD, ctypes.c_void_p]
        self.user32.ChangeDisplaySettingsExW.restype = w.LONG

    def _read(self, index):
        native = self.DevMode()
        native.dmSize = ctypes.sizeof(native)
        if not self.user32.EnumDisplaySettingsW(None, index, ctypes.byref(native)):
            return None
        return Mode(native.dmPelsWidth, native.dmPelsHeight, native.dmDisplayFrequency,
                    native.dmBitsPerPel, native)

    def current(self):
        result = self._read(0xffffffff)
        if result is None:
            raise OSError('cannot query the primary display mode')
        return result

    def modes(self):
        result = []
        for index in range(10000):
            mode = self._read(index)
            if mode is None:
                break
            result.append(mode)
        return result

    def apply(self, mode):
        native = self.DevMode.from_buffer_copy(mode.native)
        native.dmFields |= 0x00400000  # DM_DISPLAYFREQUENCY
        native.dmDriverExtra = 0
        # CDS_FULLSCREEN: temporary dynamic change; no registry persistence.
        status = self.user32.ChangeDisplaySettingsExW(None, ctypes.byref(native), None, 4, None)
        if status != 0:
            raise OSError(f'display mode request failed: Windows status {status}')


class RefreshRequest:
    def __init__(self, hz=120, backend=None):
        self.requested_hz = hz
        self.backend = backend
        self.actual_hz = None
        self.applied = False
        self.message = ''
        self.original = None

    def __enter__(self):
        if self.backend is None:
            try:
                self.backend = WindowsDisplay()
            except OSError as error:
                self.message = str(error)
                return self
        self.original = self.backend.current()
        self.actual_hz = self.original.hz
        self.message = f'Primary display: {self.actual_hz} Hz (OS readback)'
        if not self.requested_hz or self.actual_hz == self.requested_hz:
            return self
        candidate = next((m for m in self.backend.modes()
                          if (m.width, m.height, m.bits, m.hz) ==
                          (self.original.width, self.original.height, self.original.bits, self.requested_hz)), None)
        if candidate is None:
            self.message += f'; {self.requested_hz} Hz unavailable at current resolution; unchanged'
            return self
        self.applied = True
        try:
            self.backend.apply(candidate)
            self.actual_hz = self.backend.current().hz
            self.message = f'Requested {self.requested_hz} Hz; primary display OS readback {self.actual_hz} Hz'
            if self.actual_hz != self.requested_hz:
                self.message += '; request not achieved'
            return self
        except BaseException:
            self.backend.apply(self.original)
            self.applied = False
            raise

    def __exit__(self, *_):
        if self.applied:
            self.backend.apply(self.original)
            self.applied = False


class FrameStats:
    def __init__(self, hz):
        self.hz = hz or 120
        self.last = None
        self.intervals = []

    def add(self, flip):
        interval = flip - self.last if self.last is not None else 0.
        self.last = flip
        if interval > 0:
            self.intervals.append(interval)
        return interval

    def summary(self):
        intervals = np.asarray(self.intervals)
        return dict(intervals=len(intervals),
                    software_flip_rate_hz=float(1/intervals.mean()) if len(intervals) else None,
                    p95_interval_ms=float(1000*np.percentile(intervals, 95)) if len(intervals) else None,
                    late_intervals=int(np.sum(intervals > 1.5/self.hz)),
                    estimated_missed_frames=int(np.maximum(0, np.rint(intervals*self.hz)-1).sum()),
                    note='Flip-return timing estimates, not measured optical refresh or photon onset.')


def open_screen(pygame, windowed=False,vsync=False):
    # A single deadline clock is the default. On this machine SDL vsync blocks
    # about 30 ms even in a 240 Hz mode; explicit vsync remains available.
    flags = pygame.SCALED | (0 if windowed else pygame.FULLSCREEN)
    try:
        return pygame.display.set_mode((1024, 768), flags, vsync=int(vsync)), bool(vsync)
    except pygame.error:
        return pygame.display.set_mode((1024, 768), 0 if windowed else pygame.FULLSCREEN), False
