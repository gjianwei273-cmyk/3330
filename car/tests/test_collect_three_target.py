import csv
from contextlib import redirect_stderr
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


class CollectorTests(unittest.TestCase):
    def api(self):
        self.assertIsNotNone(importlib.util.find_spec('car.collect_three_target'), 'prompted EEG collector is missing')
        from car import collect_three_target
        return collect_three_target

    def test_invalid_duration_and_channel_labels_are_rejected(self):
        api = self.api()
        for args in (['--manual-seconds', 'nan'], ['--max-seconds', '-1'],
                     ['--rounds', '0'], ['--channel-labels', 'O1', 'O2']):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                api.parse_args(args)

    def test_headless_rehearsal_exports_raw_samples_frames_and_abort_status(self):
        self.api()
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, SDL_VIDEODRIVER='dummy', SDL_AUDIODRIVER='dummy',
                       PYGAME_HIDE_SUPPORT_PROMPT='1')
            process = subprocess.run([sys.executable, '-m', 'car.collect_three_target',
                '--simulate', '--windowed', '--refresh-rate', '0', '--auto-start',
                '--practice', '--max-seconds', '4', '--output', folder],
                cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', timeout=25)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            directory, = Path(folder).iterdir()
            metadata = json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
            self.assertTrue(metadata['simulated'])
            self.assertTrue(metadata['practice'])
            self.assertTrue(metadata['closed'])
            self.assertEqual(metadata['stop_reason'], 'duration_limit')
            self.assertGreater(metadata['samples'], 100)
            self.assertFalse(metadata['hardware_verified'])
            with (directory/'labeled_samples.csv').open(encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), metadata['samples'])
            with (directory/'frames.csv').open(encoding='utf-8') as f:
                frames = list(csv.DictReader(f))
            self.assertGreater(len(frames), 10)
            self.assertIn('GAZE', {r['phase'] for r in frames})
            self.assertNotIn('PAUSE', {r['phase'] for r in frames})
            self.assertTrue(all(0 <= int(f['up_gray']) <= 255 for f in frames))
            self.assertTrue((directory/'events.json').exists())

    def test_complete_rehearsal_finishes_each_direction_and_records_stable_samples(self):
        self.api()
        with tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, SDL_VIDEODRIVER='dummy', SDL_AUDIODRIVER='dummy',
                       PYGAME_HIDE_SUPPORT_PROMPT='1')
            p = subprocess.run([sys.executable, '-m', 'car.collect_three_target',
                '--simulate', '--windowed', '--refresh-rate', '0', '--auto-start',
                '--practice', '--output', folder], cwd=ROOT, env=env,
                capture_output=True, text=True, encoding='utf-8', timeout=30)
            self.assertEqual(p.returncode, 0, p.stdout+p.stderr)
            directory, = Path(folder).iterdir()
            meta = json.loads((directory/'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['stop_reason'], 'complete')
            self.assertEqual(meta['completed_gaze_trials'], {'UP': 1, 'LEFT': 1, 'RIGHT': 1})
            for label in ('UP', 'LEFT', 'RIGHT'):
                self.assertGreater(meta['stable_label_samples'][label], 200)

    def test_render_has_distinct_prompt_and_flickering_three_targets(self):
        api = self.api()
        os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
        import pygame
        from car.three_target_protocol import Controller, Segment
        pygame.font.init()
        screen = pygame.Surface((1024, 768))
        controller = Controller([Segment('GAZE', 4., 'LEFT', 1, 1)])
        controller.start()
        controller.present(0.)
        view = api.View(pygame, screen)
        grays = view.draw(controller, 1., 'EEG: 200 samples/s', 'OS: 240 Hz')
        self.assertEqual(len(grays), 3)
        self.assertGreater(len(set(view.draw(controller, .123, 'EEG', '240 Hz'))), 1)
        # The instructed target border is different from non-target borders.
        left = view.rects[1].inflate(12, 12)
        self.assertEqual(tuple(screen.get_at((left.left, left.centery)))[:3], (255, 205, 80))

    def test_real_source_drains_buffer_after_stop_before_releasing_board(self):
        api = self.api()
        from brainflow.board_shim import BoardShim
        from car.three_target_protocol import Archive, Timeline
        rows = BoardShim.get_eeg_channels(46)[:4]
        ts = BoardShim.get_timestamp_channel(46)
        epoch = time.time()
        class Board:
            stopped = False
            reads = 0
            def prepare_session(self): pass
            def start_stream(self): pass
            def get_board_data(self):
                self.reads += 1
                data = np.zeros((max(*rows, ts)+1, 2))
                data[ts] = epoch + np.array([.005, .01]) + (self.reads-1)*.01
                data[rows] = 10 if self.reads == 1 else 42
                if self.reads == 1:
                    source.stop.set()
                elif not self.stopped:
                    raise AssertionError('final drain must follow stop_stream')
                return data
            def stop_stream(self): self.stopped = True
            def release_session(self): pass
        with tempfile.TemporaryDirectory() as folder:
            archive = Archive(folder, {})
            source = api.Acquisition(api.parse_args([]), archive, time.perf_counter(), epoch, board=Board())
            source._run()
            archive.close(Timeline(), 'complete')
            with (archive.directory/'samples.csv').open(encoding='utf-8') as f:
                samples = list(csv.DictReader(f))
            self.assertEqual(len(samples), 4)
            self.assertEqual(float(samples[-1]['ch1_uv']), 42.)
            self.assertIsNone(source.error)

    def test_collector_stimuli_match_car_geometry(self):
        api = self.api()
        import pygame
        from car.practical_fbcca import stimulus_rects
        pygame.font.init()
        for size in ((1024, 768), (1280, 800)):
            self.assertEqual(api.View(pygame, pygame.Surface(size)).rects,
                             stimulus_rects(pygame, *size))


if __name__ == '__main__':
    unittest.main()
