"""Collect prompted three-target EEG without connecting to the car.

Run: python -m car.collect_three_target --help
"""
import argparse
from contextlib import ExitStack
import math
from pathlib import Path
import sys
import threading
import time

if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from car.benchmark_display import FrameStats, RefreshRequest, WindowsDisplay, open_screen
from car.practical_fbcca import stimulus_rects
from car.stimulus_display import TargetRenderer,TextCache,DeadlinePacer
from car.three_target_protocol import (Archive, Controller, DIRECTIONS, FREQUENCIES,
                                       PacketClock, Segment, build_protocol, manual_label)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--board-id', type=int, choices=(1, 46), default=46)
    parser.add_argument('--serial-port', default='COM6')
    parser.add_argument('--mac-address', default='')
    parser.add_argument('--channel-labels', nargs=4, default=['O1', 'Oz', 'O2', 'FPz'],
                        metavar=('CH1', 'CH2', 'CH3', 'CH4'), help='Actual wiring order; saved literally, not verified')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'data/three_target')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--rounds', type=int, default=5, help='Balanced repeats per direction in each block')
    parser.add_argument('--blocks', type=int, default=3)
    parser.add_argument('--refresh-rate', type=int, choices=(0, 60, 120, 144, 165, 240), default=240,
                        help='Primary monitor request; 0 retains the current desktop mode')
    parser.add_argument('--display-info', action='store_true', help='Read modes and exit; no EEG or mode changes')
    parser.add_argument('--windowed', action='store_true', help='Keep desktop refresh; default is fullscreen')
    parser.add_argument('--vsync',action='store_true',help='Explicit driver vsync; default uses one deadline clock')
    parser.add_argument('--manual', action='store_true', help='Hold 1=LEFT, 2=UP, 3=RIGHT, 0=REST; release=UNKNOWN')
    parser.add_argument('--manual-seconds', type=float, default=180.)
    parser.add_argument('--simulate', action='store_true', help='Explicit synthetic rehearsal; not real EEG')
    parser.add_argument('--practice', action='store_true', help='Short rehearsal; not calibration data')
    parser.add_argument('--auto-start', action='store_true', help='Start prompts without the initial Space key')
    parser.add_argument('--max-seconds', type=float, default=0., help='Optional wall-time cap; partial run marked interrupted')
    args = parser.parse_args(argv)
    if args.rounds < 1 or args.blocks < 1:
        parser.error('--rounds and --blocks must be positive')
    if not math.isfinite(args.manual_seconds) or args.manual_seconds <= 0:
        parser.error('--manual-seconds must be finite and positive')
    if not math.isfinite(args.max_seconds) or args.max_seconds < 0:
        parser.error('--max-seconds must be finite and nonnegative')
    if any(not label.strip() for label in args.channel_labels):
        parser.error('channel labels must be nonempty')
    return args


class Acquisition:
    """One board owner; acquisition and sample writes cannot block stimulus draws."""
    def __init__(self, args, archive, origin, epoch, board=None, observer=None):
        self.args, self.archive = args, archive
        self.origin, self.epoch = origin, epoch
        self.board = board
        self.observer = observer
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.last_receipt = None
        self.count = 0
        self.thread = None
        if args.simulate:
            self.fs = 200
        else:
            from brainflow.board_shim import BoardShim, BrainFlowInputParams
            params = BrainFlowInputParams()
            params.serial_port, params.mac_address = args.serial_port, args.mac_address
            params.timeout = 15
            self.board = board or BoardShim(args.board_id, params)
            self.fs = BoardShim.get_sampling_rate(args.board_id)
            self.rows = BoardShim.get_eeg_channels(args.board_id)[:4]
            self.timestamp_row = BoardShim.get_timestamp_channel(args.board_id)
        self.clock = PacketClock(self.fs)

    def start(self):
        self.thread = threading.Thread(target=self._run, name='three-target-eeg', daemon=True)
        self.thread.start()

    def _read_board(self, now):
        block = self.board.get_board_data()
        raw = block[self.timestamp_row]
        values = block[self.rows]
        if not raw.size:
            return
        try:
            stamps = self.clock.reconstruct(raw-self.epoch)
        except ValueError:
            self.archive.samples(np.full(len(raw), np.nan), raw, values, now)
            raise
        self.archive.samples(stamps, raw, values, now)
        if self.observer is not None:
            self.observer(stamps, values)
        self.count += len(stamps)
        self.last_receipt = now
        self.ready.set()

    def _run(self):
        prepared = streaming = False
        try:
            if not self.args.simulate:
                self.board.prepare_session()
                prepared = True
                self.board.start_stream()
                streaming = True
            next_sample = 0
            rng = np.random.default_rng(16)
            while not self.stop.is_set():
                now = time.perf_counter()-self.origin
                if self.args.simulate:
                    end = int(now*self.fs)
                    stamps = np.arange(next_sample, end)/self.fs
                    next_sample = end
                    # Fixed mixed tones independent of prompt labels; pipeline test only.
                    values = np.asarray([12*np.sin(2*np.pi*hz*stamps + p)
                                         for hz, p in ((7., 0.), (8., .4), (9., .8), (7., 1.2))])
                    values += rng.normal(0, 1, values.shape)
                    raw = stamps+self.epoch
                else:
                    self._read_board(now)
                if self.args.simulate and len(stamps):
                    self.archive.samples(stamps, raw, values, now)
                    if self.observer is not None:
                        self.observer(stamps, values)
                    self.count += len(stamps)
                    self.last_receipt = now
                    self.ready.set()
                self.stop.wait(.02)
        except BaseException as error:
            self.error = f'{type(error).__name__}: {error}'
        finally:
            self.ready.set()
            if streaming:
                try:
                    self.board.stop_stream()
                except Exception as error:
                    self.error = self.error or f'board stop: {error}'
                try:
                    self._read_board(time.perf_counter()-self.origin)
                except Exception as error:
                    self.error = self.error or f'final buffer drain: {error}'
            if prepared:
                try:
                    self.board.release_session()
                except Exception as error:
                    self.error = self.error or f'board release: {error}'

    def close(self):
        self.stop.set()
        if self.thread is not None:
            # Wait for the owner before closing its sample file or releasing resources.
            self.thread.join()


class View:
    def __init__(self, pg, screen, channel_labels=('O1', 'Oz', 'O2', 'FPz')):
        self.pg, self.screen = pg, screen
        self.channel_labels = channel_labels
        self.font_path = pg.font.match_font('microsoftyahei,simhei,notosanscjk')
        self.zh = self.font_path is not None
        w, h = screen.get_size()
        unit = min(w, h)
        self.title = pg.font.Font(self.font_path, round(unit*.042))
        self.font = pg.font.Font(self.font_path, round(unit*.030))
        self.small = pg.font.Font(self.font_path, round(unit*.023))
        self.rects = stimulus_rects(pg, w, h)
        self.target_renderer=TargetRenderer(pg,screen,self.rects,border_width=3,inactive_color=(90,100,110))
        self.text_cache=TextCache()
        self._protocol=None

    def text(self, value, y, font=None, color=(225, 230, 235)):
        font = font or self.font
        image = self.text_cache.render(font,value,color)
        available = self.screen.get_width()-24
        if image.get_width() > available:
            image = self.pg.transform.smoothscale(image, (available, max(1, round(image.get_height()*available/image.get_width()))))
        self.screen.blit(image, image.get_rect(midtop=(self.screen.get_width()//2, y)))

    def draw(self, controller, now, eeg_status, refresh_status):
        pg, screen = self.pg, self.screen
        screen.fill((16, 21, 28))
        w, h = screen.get_size()
        segment = controller.segment
        names = {'UP': '上 ↑', 'LEFT': '左 ←', 'RIGHT': '右 →', 'REST': '中央 +', 'UNKNOWN': '未标注'} if self.zh else {}
        name = names.get(segment.target, segment.target)
        remaining = controller.remaining(now)
        if self.zh:
            prompt = {'WAIT': '先确认通道与电池供电，按空格开始', 'PAUSE': '已暂停：按空格重做当前段',
                      'DONE': '采集完成，正在保存', 'BREAK': '休息：可以正常眨眼',
                      'CUE': f'准备看 {name}，先保持看中央', 'REST': '请看中央 +，三个目标继续闪烁',
                      'BASELINE': '请看中央 +，暂时不要注视方块',
                      'BLINK_CUE': '准备：看中央，下一段自然眨眼一次',
                      'BLINK': '请自然眨眼一次，然后看中央；漏做按 R 重录',
                      'MANUAL': f'手动标签：{name}（松键即未标注）'}.get(segment.phase, f'现在请看 {name}')
        else:
            prompt = {'WAIT': 'Check wiring / battery power. SPACE to start', 'PAUSE': 'PAUSED: SPACE repeats this segment',
                      'DONE': 'Complete. Saving...', 'BREAK': 'Rest / blink normally',
                      'CUE': f'Prepare {name}; keep looking at center', 'REST': 'Look at center +',
                      'BASELINE': 'Look at center +', 'MANUAL': f'HELD KEY: {name}'}.get(segment.phase, f'LOOK {name}')
            if segment.phase in ('BLINK_CUE', 'BLINK'):
                prompt = ('Prepare one natural blink' if segment.phase == 'BLINK_CUE'
                          else 'Blink ONCE, then center. R repeats a missed action')
        self.text(prompt, h*.395, self.title, (255, 205, 80))
        detail = f'{remaining:.1f}s'
        if controller.started and not controller.manual and not controller.done:
            if self._protocol is not controller.protocol:
                self._protocol=controller.protocol
                self._total_gaze=sum(s.phase=='GAZE' for s in controller.protocol)
            total_gaze=self._total_gaze
            detail = f'B{segment.block} | {min(segment.trial, total_gaze)}/{total_gaze} | {remaining:.1f}s'
        if segment.phase == 'WAIT':
            eeg_status = '  '.join(f'CH{i}={label}' for i, label in enumerate(self.channel_labels, 1))
        self.text(detail, h*.45, self.small)
        flicker = segment.phase not in ('WAIT', 'PAUSE', 'BREAK', 'DONE')
        active=segment.target if segment.phase in ('GAZE','SWITCH','MANUAL') else 'STOP'
        grays=self.target_renderer.draw(now,flicker,active=active,active_color=(255,205,80),
                label_font=self.font,labels=tuple(f'{names.get(d,d)}  {FREQUENCIES[d]:g} Hz' for d in DIRECTIONS))
        center = (w//2, h//2)
        pg.draw.line(screen, (255, 205, 80), (center[0]-9, center[1]), (center[0]+9, center[1]), 2)
        pg.draw.line(screen, (255, 205, 80), (center[0], center[1]-9), (center[0], center[1]+9), 2)
        self.text(eeg_status, h*.835, self.small)
        self.text(refresh_status, h*.875, self.small)
        self.text('1=左  2=上  3=右  0=中央（按住标注；自动模式无需按）' if self.zh else
                  'Hold: 1=LEFT 2=UP 3=RIGHT 0=REST; no key needed in AUTO', h*.915, self.small)
        self.text('空格：开始/暂停/恢复 | Esc：结束保存 | 金框是提示，不是识别结果' if self.zh else
                  'SPACE: start/pause | ESC: save/exit | Gold border = cue, NOT prediction', h*.955, self.small)
        return grays

    def text_at_target(self, text, rect):
        image = self.text_cache.render(self.font,text,(225,230,235))
        self.screen.blit(image, image.get_rect(midbottom=(rect.centerx, rect.top-8)))


def run(args, *, protocol=None, controller_factory=Controller, observer=None, metadata_extra=None):
    import pygame as pg
    if args.display_info:
        display = WindowsDisplay()
        mode = display.current()
        print(f'Primary: {mode.width}x{mode.height} {mode.hz} Hz')
        print('Same-resolution supported Hz:', sorted({m.hz for m in display.modes()
            if (m.width, m.height, m.bits) == (mode.width, mode.height, mode.bits)}))
        return None
    protocol = protocol if protocol is not None else build_protocol(args.seed, args.rounds, args.blocks)
    if args.practice:
        protocol = [Segment('BASELINE', 3., 'REST')]
        for trial, target in enumerate(DIRECTIONS, 1):
            protocol.extend([Segment('GAZE', 2., target, 1, trial), Segment('REST', 1., 'REST', 1, trial)])
    if args.manual:
        protocol = [Segment('MANUAL', args.manual_seconds)]
    controller = controller_factory(protocol, manual=args.manual)
    origin, epoch = time.perf_counter(), time.time()
    archive = Archive(args.output, dict(simulated=args.simulate, practice=args.practice,
        hardware_verified=False, mode='manual' if args.manual else 'automatic',
        channel_labels=args.channel_labels, channel_order_verified=False,
        board_id=args.board_id, serial_port=args.serial_port,
        seed=args.seed, requested_refresh_hz=args.refresh_rate,
        planned_seconds=sum(s.duration for s in protocol),
        protocol=[vars(s) for s in protocol], host_epoch_at_origin=epoch,
        directions_hz=FREQUENCIES, power_instruction='Collect on battery power, as verified by the user.',
        note='No car output. No classifier feedback. Stable labels are temporal eligibility, not an EEG quality verdict.'))
    if metadata_extra:
        archive.metadata.update(metadata_extra)
        archive._metadata()
    print(f'Recording: {archive.directory}', flush=True)
    print('Check actual wiring: ' + ', '.join(f'CH{i}={label}' for i, label in enumerate(args.channel_labels, 1)), flush=True)
    source = None
    reason = 'error'
    stats = FrameStats(120)
    try:
        source = Acquisition(args, archive, origin, epoch, observer=observer)
        archive.metadata['sampling_rate_hz'] = source.fs
        source.start()
        print('Connecting to EEG...' if not args.simulate else 'SYNTHETIC REHEARSAL - not real EEG', flush=True)
        if not source.ready.wait(30):
            raise RuntimeError('EEG connection timed out')
        if source.error:
            raise RuntimeError(source.error)
        with ExitStack() as stack:
            refresh = stack.enter_context(RefreshRequest(0 if args.windowed else args.refresh_rate))
            print(refresh.message, flush=True)
            pg.init()
            stack.callback(pg.quit)
            screen, vsync = open_screen(pg, args.windowed,vsync=args.vsync)
            pg.display.set_caption('Three-target EEG benchmark' + (' - SYNTHETIC' if args.simulate else ''))
            archive.metadata.update(display_os_hz=refresh.actual_hz, display_message=refresh.message,
                                    vsync_requested=vsync, windowed=args.windowed)
            archive._metadata()
            stats = FrameStats(refresh.actual_hz)
            view = View(pg, screen, args.channel_labels)
            pacer=DeadlinePacer(refresh.actual_hz or args.refresh_rate or 120)
            held = set()
            keymap = {pg.K_0:'0', pg.K_1:'1', pg.K_2:'2', pg.K_3:'3',
                      pg.K_KP0:'0', pg.K_KP1:'1', pg.K_KP2:'2', pg.K_KP3:'3'}
            focused = True
            pause_reason = ''
            if args.auto_start:
                controller.start()
            while True:
                now = time.perf_counter()-origin
                if source.error:
                    raise RuntimeError(source.error)
                if args.max_seconds and now >= args.max_seconds:
                    reason = 'duration_limit'
                    break
                if args.manual and controller.session_start is not None and controller.remaining(now) <= 0:
                    reason = 'complete'
                    break
                for event in pg.event.get():
                    if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                        reason = 'user_exit'
                        return archive.directory
                    if event.type in (pg.WINDOWFOCUSLOST, pg.WINDOWMINIMIZED):
                        focused = False
                        held.clear()
                        controller.timeline.annotate(now, 'UNKNOWN')
                        controller.pause()
                        pause_reason = 'Window unfocused'
                    elif event.type == pg.WINDOWFOCUSGAINED:
                        focused = True
                    elif event.type == pg.KEYDOWN and event.key == pg.K_SPACE and focused:
                        fresh = source.last_receipt is not None and now-source.last_receipt < 1.
                        if not controller.started and fresh:
                            controller.start()
                        elif controller.paused and fresh:
                            controller.resume()
                            held.clear()
                            pause_reason = ''
                        elif controller.started and not controller.paused:
                            controller.pause()
                            held.clear()
                            controller.timeline.annotate(now, 'UNKNOWN')
                            pause_reason = 'User pause'
                    elif (event.type == pg.KEYDOWN and event.key == pg.K_r and focused
                          and hasattr(controller, 'repeat') and controller.started
                          and not controller.paused and not controller.done
                          and controller.segment.phase in ('GAZE','BASELINE','BLINK')):
                        controller.repeat('user requested repeat / missed prompt')
                    elif event.type == pg.KEYDOWN and event.key in keymap and focused:
                        held.add(event.key)
                    elif event.type == pg.KEYUP and event.key in keymap:
                        held.discard(event.key)
                label = manual_label({keymap[k] for k in held}) if not controller.paused else 'UNKNOWN'
                controller.timeline.annotate(now, label)
                controller.set_manual(label)
                stale = source.last_receipt is None or now-source.last_receipt >= 1.
                stalled = stats.last is not None and now-stats.last > .1
                if controller.started and (stale or stalled):
                    controller.pause()
                    held.clear()
                    pause_reason = 'EEG timeout' if stale else 'Display stall > 100 ms'
                controller.advance(now)
                status = f'EEG: {source.count} samples | {source.fs} Hz | ' + ('STALE' if stale else 'receiving')
                if args.simulate:
                    status = 'SYNTHETIC / NOT REAL EEG | ' + status
                if pause_reason:
                    status += ' | ' + pause_reason
                if getattr(controller, 'status', ''):
                    status += ' | ' + controller.status
                requested = time.perf_counter()-origin
                drawn_segment = controller.segment
                grays = view.draw(controller, requested, status,
                    f'OS display: {refresh.actual_hz or "unknown"} Hz | target request: {args.refresh_rate} Hz | software timing only')
                pg.display.flip()
                flip = time.perf_counter()-origin
                if controller.observe_flip(flip):
                    held.clear()
                    pause_reason = 'Display stall > 100 ms (flip interval)'
                changed = controller.present(flip)
                interval = stats.add(flip)
                archive.frame(requested, flip, interval, drawn_segment, grays)
                if changed:
                    print(f'{flip:.3f}s {controller.segment.phase} {controller.segment.target} '
                          f'block={controller.segment.block} trial={controller.segment.trial}', flush=True)
                if controller.done:
                    reason = 'quality_failed' if getattr(controller, 'failed', False) else 'complete'
                    break
                pacer.wait()
    except KeyboardInterrupt:
        reason = 'keyboard_interrupt'
    finally:
        stopped_at = time.perf_counter()-origin
        controller.timeline.finish(stopped_at, interrupted=reason != 'complete')
        if source is not None:
            source.close()
            archive.metadata['acquisition_error'] = source.error
            if source.error:
                reason = 'acquisition_error'
        archive.metadata['frame_timing'] = stats.summary()
        if hasattr(controller, 'failures'):
            archive.metadata['quality_failures'] = controller.failures
        archive.close(controller.timeline, reason)
        print(f'Saved ({reason}): {archive.directory}', flush=True)
        print(f'Completed gaze trials: {archive.metadata["completed_gaze_trials"]}', flush=True)
        if source is not None and source.error:
            raise RuntimeError(source.error)
    return archive.directory


def main(argv=None):
    args = parse_args(argv)
    try:
        run(args)
    except Exception as error:
        raise SystemExit(f'Collection stopped: {error}') from error


if __name__ == '__main__':
    main()
