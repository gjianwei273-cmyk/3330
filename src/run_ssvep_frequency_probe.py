"""Keyboard-controlled SSVEP frequency test for OpenBCI Ganglion."""

import argparse
from contextlib import ExitStack
import ctypes
import math
from pathlib import Path
import time

import numpy as np

from maze_hybrid_stream import GanglionSampleClock
from ssvep_frequency_probe import (
    Decoder, FREQUENCIES, IDLE_LEVEL, LiveWindow, MODULATION, MODULATION_CENTER, Probe, Recording,
    SETTLING, SyntheticEEG, UPDATE, WINDOW, stimulus_level,
)

MAX_STIMULUS_SIZE = 230
SPECTRUM_LIMIT_HZ = 60


def max_stimulus_frequency(refresh_hz, fps):
    return min(FREQUENCIES[-1], math.ceil(min(refresh_hz or 60, fps) / 2) - 1)


def display_refresh_rate(pygame):
    """Read the active display mode from the Windows SDL library used by pygame."""
    class DisplayMode(ctypes.Structure):
        _fields_ = [('format', ctypes.c_uint32), ('width', ctypes.c_int),
                    ('height', ctypes.c_int), ('refresh_rate', ctypes.c_int),
                    ('driver_data', ctypes.c_void_p)]

    try:
        sdl = ctypes.CDLL(str(Path(pygame.__file__).with_name('SDL2.dll')))
        sdl.SDL_GetKeyboardFocus.argtypes = []
        sdl.SDL_GetKeyboardFocus.restype = ctypes.c_void_p
        sdl.SDL_GetWindowDisplayIndex.argtypes = [ctypes.c_void_p]
        sdl.SDL_GetCurrentDisplayMode.argtypes = [ctypes.c_int, ctypes.POINTER(DisplayMode)]
        # Read the borrowed SDL pointer directly. A pygame._sdl2 Window wrapper
        # around the display-module window can invalidate it when released.
        window = sdl.SDL_GetKeyboardFocus()
        index = sdl.SDL_GetWindowDisplayIndex(window) if window else 0
        mode = DisplayMode()
        if index >= 0 and sdl.SDL_GetCurrentDisplayMode(index, ctypes.byref(mode)) == 0:
            return mode.refresh_rate if mode.refresh_rate > 1 else None
    except (OSError, AttributeError):
        pass
    return None


class GanglionEEG:
    def __init__(self, board_id, port, mac, channels):
        from brainflow.board_shim import BoardShim, BrainFlowInputParams

        params = BrainFlowInputParams()
        params.serial_port, params.mac_address = port, mac
        self.board = BoardShim(board_id, params)
        self.fs = BoardShim.get_sampling_rate(board_id)
        self.timestamp_row = BoardShim.get_timestamp_channel(board_id)
        self.channels = channels
        eeg_rows = BoardShim.get_eeg_channels(board_id)
        self.rows = [eeg_rows[channel - 1] for channel in channels]
        self.clock = GanglionSampleClock(self.fs)

    def connect(self, stack):
        self.board.prepare_session()
        stack.callback(self.board.release_session)
        self.board.start_stream()
        stack.callback(self.board.stop_stream)

    def read(self, epoch):
        data = self.board.get_board_data()
        raw = data[self.timestamp_row]
        receipt = raw - epoch
        times = np.full(raw.size, np.nan)
        # Reconstruct every packet segment and preserve all original receipt times.
        splits = np.flatnonzero(np.diff(receipt) > .25) + 1
        for indices in np.split(np.arange(raw.size), splits):
            if not indices.size:
                continue
            try:
                estimated, start, _ = self.clock.reconstruct(receipt[indices])
                times[indices[start:]] = estimated
            except ValueError:
                self.clock.reset()
        return times, raw, data[self.rows]


class Display:
    def __init__(self, pygame):
        self.pg = pygame
        self.screen = pygame.display.set_mode((900, 650))
        pygame.display.set_caption('SSVEP')
        cjk_font = pygame.font.match_font(('microsoftyahei', 'simhei', 'notosanscjk'))
        self.chinese = cjk_font is not None
        self.prediction_font = pygame.font.Font(cjk_font, 31)
        self.font = pygame.font.Font(cjk_font, 23)
        self.small = pygame.font.Font(cjk_font, 16)
        self.refresh_hz = display_refresh_rate(pygame)

    def text(self, text, x, y, color=(222, 230, 236), font=None, centered=False):
        rendered = (font or self.font).render(text, True, color)
        self.screen.blit(rendered, (x - rendered.get_width() // 2 if centered else x, y))

    def spectrum(self, result, estimated, selected):
        pg = self.pg
        left, top, width, height = 80, 424, 750, 164
        pg.draw.rect(self.screen, (20, 27, 36), (left, top, width, height))
        self.text('滤波后频谱（dB re 1 µV²/Hz）' if self.chinese else 'Filtered spectrum (dB re 1 µV²/Hz)',
                  left, top - 29, font=self.small)
        for hz in range(0, SPECTRUM_LIMIT_HZ + 1, 10):
            x = left + round(hz * width / SPECTRUM_LIMIT_HZ)
            pg.draw.line(self.screen, (45, 57, 70), (x, top), (x, top + height))
            self.text(str(hz), x - 6, top + height + 5, font=self.small)
        self.text('Hz', 852, top + height + 5, font=self.small)
        for hz, color in ((selected, (213, 159, 89)), (estimated, (101, 214, 197))):
            if hz is not None:
                x = left + round(hz * width / SPECTRUM_LIMIT_HZ)
                pg.draw.line(self.screen, color, (x, top), (x, top + height), 2)
        if result is None or not result.psd.size:
            return
        visible = result.bins <= SPECTRUM_LIMIT_HZ
        power = 10 * np.log10(np.maximum(result.psd[visible], 1e-15))
        ceiling = max(-10, 10 * np.ceil(power.max() / 10))
        for step in range(0, 51, 10):
            y = top + round(step * height / 50)
            pg.draw.line(self.screen, (45, 57, 70), (left, y), (left + width, y))
            self.text(str(int(ceiling - step)), 39, y - 9, font=self.small)
        points = list(zip(left + result.bins[visible] * width / SPECTRUM_LIMIT_HZ,
                          top + np.clip(ceiling - power, 0, 50) * height / 50))
        pg.draw.lines(self.screen, (125, 193, 239), False, points, 2)

    def draw(self, probe, result, now, frequency_limit):
        self.screen.fill((30, 39, 50))
        center = self.screen.get_width() // 2
        gray = IDLE_LEVEL
        stimulus = f'刺激频率 {probe.frequency} Hz' if self.chinese else f'Stimulus {probe.frequency} Hz'
        if probe.active:
            gray = stimulus_level(now - probe.active.start, probe.frequency)
        elif probe.frequency > frequency_limit:
            stimulus += (f'（屏幕上限 {frequency_limit} Hz）' if self.chinese else
                         f' (display limit {frequency_limit} Hz)')
        square = self.pg.Rect(0, 0, MAX_STIMULUS_SIZE, MAX_STIMULUS_SIZE)
        square.midtop = (center, 52)
        self.pg.draw.rect(self.screen, (gray,) * 3, square)
        self.text(stimulus, center, 301, (196, 205, 215), centered=True)

        candidate = result.candidate_frequency if result else None
        color = (222, 230, 236)
        if candidate is not None:
            value = f'{candidate} Hz'
            if result.frequency is None:
                value += '（低置信）' if self.chinese else ' (low confidence)'
                color = (241, 182, 103)
            else:
                color = (101, 214, 197)
        elif result:
            value = '无可用信号' if self.chinese else 'no usable signal'
        elif probe.active:
            value = '等待可用脑电' if self.chinese else 'waiting for EEG'
        else:
            value = '待开始' if self.chinese else 'idle'
        label = 'EEG 预测' if self.chinese else 'EEG estimate'
        self.text(f'{label} {value}', center, 339, color, self.prediction_font, centered=True)
        self.spectrum(result, candidate, probe.frequency)
        return gray


def session(pygame, display, source, synthetic, archive, decoder, fps, decode_channels):
    probe = Probe(decoder.frequencies)
    indices = [source.channels.index(ch) for ch in decode_channels]
    buffer = LiveWindow(source.fs, len(indices), decoder.samples)
    started, epoch = time.perf_counter(), time.time()

    def elapsed():
        return time.perf_counter() - started

    clock = pygame.time.Clock()
    result = None
    next_update = next_save = 0
    last_window = last_flip = -np.inf
    focused = True
    frequency_limit = max_stimulus_frequency(display.refresh_hz, fps)
    try:
        while True:
            events = pygame.event.get()
            now = elapsed()
            previous = probe.active
            for event in events:
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    return
                if event.type in (pygame.WINDOWFOCUSLOST, pygame.WINDOWMINIMIZED):
                    focused = False
                    probe.stop(now, 'focus_lost')
                if event.type == pygame.WINDOWFOCUSGAINED:
                    focused = True
                if event.type in (pygame.WINDOWMOVED, pygame.WINDOWFOCUSGAINED):
                    display.refresh_hz = display_refresh_rate(pygame)
                    frequency_limit = max_stimulus_frequency(display.refresh_hz, fps)
                    if probe.active and probe.frequency > frequency_limit:
                        probe.stop(now, 'display_changed')
                if event.type == pygame.KEYDOWN and focused:
                    if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                        probe.adjust(1 if event.key == pygame.K_RIGHT else -1, now, frequency_limit)
                    elif event.key == pygame.K_SPACE:
                        if probe.active:
                            probe.stop(now, 'complete')
                        elif probe.frequency <= frequency_limit:
                            probe.start(now)
            if previous and probe.active is previous and now - last_flip > .08:
                probe.stop(now, 'display_stall')
            if previous is not probe.active:
                result = None

            times, raw, eeg = source.read(now, probe.trials) if synthetic else source.read(epoch)
            archive.samples(times, raw, eeg, probe.trials)
            buffer.append(times, eeg[indices])
            window = buffer.fresh(now)
            if window is None:
                result = None
            if probe.active and now >= next_update and window is not None:
                next_update = now + UPDATE
                timestamps, values = window
                if timestamps[-1] > last_window and probe.active.accepts(timestamps[0], timestamps[-1]):
                    last_window = timestamps[-1]
                    result = decoder.analyze(values)
                    archive.window(probe.active, timestamps[0], timestamps[-1], result, decode_channels)
                    probe.active.record_response(result)

            requested = elapsed()
            gray = display.draw(probe, result, requested, frequency_limit)
            pygame.display.flip()
            last_flip = elapsed()
            if probe.active:
                archive.frame_rows.writerow((requested, last_flip, probe.active.number, probe.frequency, gray))
            if now >= next_save or previous is not probe.active:
                archive.checkpoint(probe)
                next_save = now + 1
            clock.tick_busy_loop(fps)
    finally:
        probe.stop(elapsed(), 'stopped')
        # Remove the stimulus before final disk I/O or hardware cleanup.
        display.screen.fill((30, 39, 50))
        pygame.display.flip()
        archive.checkpoint(probe)


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic', action='store_true', help='simulate a 13 Hz preference without hardware')
    parser.add_argument('--board-id', type=int, choices=(1, 46), default=1, help='1: BLED112, 46: native Bluetooth')
    parser.add_argument('--serial-port', default='COM6')
    parser.add_argument('--mac-address', default='')
    parser.add_argument('--channels', type=int, nargs='+', choices=range(1, 5), default=[1, 2, 3],
                        help='1-based Ganglion EEG channels (default: 1 2 3)')
    parser.add_argument('--mains', type=int, choices=(0, 50, 60), default=50, help='0 disables the notch')
    parser.add_argument('--frequencies', metavar='HZ', type=int, nargs='+', default=(7, 8, 9),
                        help='stimulus and prediction frequencies (default: 7 8 9)')
    parser.add_argument('--fps', type=int, choices=(60, 90, 120, 144, 165, 240), default=120,
                        help='requested software frame rate')
    parser.add_argument('--output', type=Path, default=Path('data/frequency_probe'))
    args = parser.parse_args(argv)
    if len(set(args.channels)) != len(args.channels):
        parser.error('--channels must be distinct')
    frequencies = tuple(sorted(set(args.frequencies)))
    if len(frequencies) < 2 or len(frequencies) != len(args.frequencies) or any(hz not in FREQUENCIES for hz in frequencies):
        parser.error('--frequencies requires at least two distinct integers from 5 to 45')

    import pygame

    with ExitStack() as stack:
        if args.synthetic:
            source = SyntheticEEG()
        else:
            source = GanglionEEG(args.board_id, args.serial_port, args.mac_address, (1, 2, 3, 4))
            source.connect(stack)
        decoder = Decoder(source.fs, frequencies, mains=args.mains)
        pygame.display.init()
        stack.callback(pygame.quit)
        pygame.font.init()
        display = Display(pygame)
        metadata = {
            'schema_version': 4, 'source': 'synthetic' if args.synthetic else 'ganglion',
            'sampling_rate_hz': source.fs, 'eeg_channels': source.channels,
            'decode_channels': args.channels,
            'board_id': None if args.synthetic else args.board_id, 'frequencies_hz': frequencies,
            'configured_frame_rate_hz': args.fps, 'initial_display_refresh_hz': display.refresh_hz,
            'stimulus': {'size_px': MAX_STIMULUS_SIZE, 'gray_idle': IDLE_LEVEL,
                         'gray_center': MODULATION_CENTER, 'gray_amplitude': MODULATION},
            'window_s': WINDOW, 'update_s': UPDATE,
            'settling_s': SETTLING, 'trial_s': None, 'rest_s': 0, 'mains_notch_hz': args.mains or None,
            'decoder': 'FBCCA v2, up to 3 harmonics, weighted fundamental, score >= .13, margin >= .04, SNR >= 3 dB',
            'ranking': 'Median of per-trial median fundamental SNR, at least three completed usable trials',
            'label_basis': 'Stimulus presented by software; gaze is unverified',
            'sample_timing': 'Nominal sample grid' if args.synthetic else
                'Nominal-rate estimates aligned to raw BrainFlow host receipt timestamps',
            'frame_timing': 'Software flip return times; physical display timing unmeasured',
            'software_clock': 'perf_counter',
        }
        archive = stack.enter_context(Recording(args.output, metadata, source.channels))
        print(f'Recording: {archive.path.resolve()}', flush=True)
        session(pygame, display, source, args.synthetic, archive, decoder, args.fps, args.channels)
        return archive.path


if __name__ == '__main__':
    from brainflow.exit_codes import BrainFlowError

    try:
        run()
    except (BrainFlowError, OSError, RuntimeError) as error:
        raise SystemExit(f'Frequency probe: {error}') from error
