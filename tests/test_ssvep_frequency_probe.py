import csv
import json
import os
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ssvep_frequency_probe import (
    Decoder, FREQUENCIES, LiveWindow, Probe, Recording, SyntheticEEG, stimulus_level, trial_at,
)
from run_ssvep_frequency_probe import Display, GanglionEEG, MAX_STIMULUS_SIZE, max_stimulus_frequency, run
from maze_hybrid_stream import GanglionSampleClock


class FrequencyProbeTests(unittest.TestCase):
    def test_compare_four_channels_on_identical_recorded_windows(self):
        from compare_ssvep_channels import compare
        channels = (1, 2, 3, 4)
        decoder = Decoder(200, (7, 8, 9))
        times = 1 + np.arange(decoder.samples) / 200
        signal = 8 * np.sin(2 * np.pi * 8 * times)
        eeg = np.stack([signal, signal, signal, np.zeros_like(signal)])
        probe = Probe((7, 8, 9))
        probe.frequency = 8
        probe.start(0)
        with tempfile.TemporaryDirectory() as root:
            with Recording(Path(root), {'sampling_rate_hz': 200, 'mains_notch_hz': 50,
                                        'eeg_channels': channels}, channels) as archive:
                archive.samples(times, times, eeg, probe.trials)
                archive.window(probe.active, times[0], times[-1], decoder.analyze(eeg), channels)
            counts = compare(archive.path)
        self.assertEqual(len(counts), 15)
        self.assertEqual(counts[channels]['hit'], 1)
        self.assertEqual(counts[(4,)]['windows'], 1)
        self.assertEqual(counts[(4,)]['hit'], 0)

    def test_minimal_display_shows_a_low_confidence_estimate(self):
        with patch.dict(os.environ, {'SDL_VIDEODRIVER': 'dummy'}):
            import pygame
            pygame.display.init()
            pygame.font.init()
            try:
                display = Display(pygame)
                display.chinese = False
                with patch.object(display, 'text') as text:
                    probe = Probe()
                    probe.start(0)
                    decoder = Decoder(200)
                    noise = np.random.default_rng(9).normal(0, 3, (4, decoder.samples))
                    result = decoder.analyze(noise)
                    self.assertIsNone(result.frequency)
                    self.assertIn(result.candidate_frequency, FREQUENCIES)
                    display.draw(probe, result, 4, 45)
                labels = [call.args[0] for call in text.call_args_list]
                self.assertIn('Stimulus 5 Hz', labels)
                self.assertIn(f'EEG estimate {result.candidate_frequency} Hz (low confidence)', labels)
                self.assertFalse(any('ranking' in label.lower() or 'space' in label.lower() for label in labels))
            finally:
                pygame.quit()

    def test_window_startup_survives_real_pygame_event_pump(self):
        # A child process turns native SDL crashes into ordinary test failures.
        script = """
import pygame
from pathlib import Path
import sys
from unittest.mock import patch
from run_ssvep_frequency_probe import Display, run

def display_with_stop(pygame_module):
    display = Display(pygame_module)
    pygame_module.time.set_timer(pygame_module.QUIT, 100, loops=1)
    return display

with patch('run_ssvep_frequency_probe.Display', side_effect=display_with_stop):
    session_path = run(['--synthetic', '--output', sys.argv[1]])
assert (Path(session_path) / 'summary.json').is_file()
import json
metadata = json.loads((Path(session_path) / 'metadata.json').read_text())
assert metadata['frequencies_hz'] == [7, 8, 9]
assert metadata['eeg_channels'] == [1, 2, 3, 4]
assert metadata['decode_channels'] == [1, 2, 3]
assert 'eeg_ch4_uv' in (session_path / 'samples.csv').read_text().splitlines()[0]
assert metadata['software_clock'] == 'perf_counter'
"""
        with tempfile.TemporaryDirectory() as root:
            result = subprocess.run(
                [sys.executable, '-X', 'faulthandler', '-c', script, root],
                cwd=Path(__file__).resolve().parents[1] / 'src',
                env={**os.environ, 'SDL_VIDEODRIVER': 'dummy'},
                capture_output=True, text=True, timeout=15,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_decoder_resolves_frequency_independently_of_stimulus_label(self):
        fs = 200
        decoder = Decoder(fs, FREQUENCIES)
        rng = np.random.default_rng(9)
        t = np.arange(decoder.samples) / fs
        noise = rng.normal(0, 3, (4, t.size))
        for hz in FREQUENCIES:
            with self.subTest(hz=hz):
                eeg = noise + 7 * np.sin(2 * np.pi * hz * t)
                eeg += 18 * np.sin(2 * np.pi * 50 * t)
                result = decoder.analyze(eeg)
                self.assertEqual(result.frequency, hz)
                self.assertAlmostEqual(result.bins[np.argmax(result.psd)], hz, delta=.3)
                self.assertGreater(result.snr_db[hz], 7)
        self.assertIsNone(decoder.analyze(noise).frequency)
        self.assertIsNone(decoder.analyze(noise + 8 * np.sin(2 * np.pi * 10.5 * t)).frequency)

    def test_channel_artifacts_and_short_windows(self):
        decoder = Decoder(200, FREQUENCIES)
        t = np.arange(decoder.samples) / 200
        wave = 6 * np.sin(2 * np.pi * 11 * t)
        eeg = np.stack([wave, wave, np.zeros_like(wave), np.full_like(wave, np.nan)])
        result = decoder.analyze(eeg)
        self.assertEqual(result.channels, (0, 1))
        self.assertEqual(result.frequency, 11)
        eeg[:2, 0] = 20_000
        self.assertEqual(decoder.analyze(eeg).reason, 'No usable EEG channels')
        self.assertIsNone(decoder.analyze(eeg[:, :-1]))

    def test_retest_shortlist_and_harmonic_evidence_are_distinct(self):
        frequencies = (7, 8, 9, 10)
        probe = Probe(frequencies)
        self.assertEqual(probe.frequency, 7)
        for hz in (8, 9, 10, 10):
            probe.adjust(1, 0)
            self.assertEqual(probe.frequency, hz)
        self.assertEqual(tuple(probe.summary()), frequencies)
        decoder = Decoder(200, frequencies)
        t = np.arange(decoder.samples) / 200
        noise = np.random.default_rng(2).normal(0, 2, (3, t.size))
        result = decoder.analyze(noise + 3*np.sin(2*np.pi*8*t) + 8*np.sin(2*np.pi*16*t))
        self.assertEqual(result.frequency, 8)
        self.assertEqual(tuple(result.scores), frequencies)
        self.assertGreater(result.harmonics_snr_db[8][16], result.harmonics_snr_db[8][8])

    def test_trial_lifecycle_and_sample_labels(self):
        probe = Probe()
        self.assertTrue(probe.start(1))
        first = probe.active
        self.assertIsNone(trial_at(probe.trials, .99))
        self.assertFalse(first.accepts(1.9, 4.4))
        self.assertTrue(first.accepts(2, 4.5))
        probe.adjust(1, 4)
        self.assertEqual(probe.frequency, 6)
        second = probe.active
        self.assertIsNot(second, first)
        self.assertEqual(first.outcome, 'complete')
        self.assertFalse(probe.start(4))
        probe.adjust(1, 9, limit=6)
        self.assertIs(probe.active, second)
        probe.stop(14, 'complete')
        self.assertEqual(second.outcome, 'complete')
        self.assertIs(trial_at(probe.trials, 3.99), first)
        self.assertIs(trial_at(probe.trials, 4), second)
        self.assertIsNone(trial_at(probe.trials, 14))
        self.assertTrue(probe.start(14))
        self.assertIs(trial_at(probe.trials, 14), probe.active)

    def test_ranking_compares_trial_medians_and_excludes_aborted(self):
        probe = Probe()
        for i, values in enumerate(([1, 2, 60], [4], [5])):
            self.assertTrue(probe.start(i * 8))
            probe.active.snr.extend(values)
            probe.stop(i * 8 + 5, 'complete')
        self.assertEqual(probe.summary()[5]['median_snr_db'], 4)
        probe.start(24)
        probe.active.snr.append(99)
        probe.stop(25, 'paused')
        self.assertEqual(probe.summary()[5]['valid_trials'], 3)
        self.assertIsNone(probe.summary()[11]['median_snr_db'])

    def test_archive_uses_sample_time_and_keeps_raw_timestamp(self):
        probe = Probe()
        probe.start(1)
        probe.stop(4, 'paused')
        with tempfile.TemporaryDirectory() as root:
            with Recording(Path(root), {'source': 'synthetic'}, (1, 3)) as archive:
                archive.samples(np.array([.9, 1.1, 2.1, 4.1]), np.array([8, 9, 9, 10]),
                                np.ones((2, 4)), probe.trials)
                path = archive.path
            with (path / 'samples.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['label'] for row in rows], ['rest', 'settling', 'stimulus', 'rest'])
            self.assertEqual([row['board_epoch_s'] for row in rows], ['8', '9', '9', '10'])
            self.assertEqual(rows[2]['stimulus_hz'], '5')
            self.assertEqual(rows[2]['eeg_ch3_uv'], '1.0')

    def test_synthetic_source_emits_uniform_samples_and_preferred_response(self):
        probe = Probe()
        probe.frequency = 13
        probe.start(0)
        source = SyntheticEEG()
        t, raw, eeg = source.read(4, probe.trials)
        np.testing.assert_allclose(np.diff(t), 1 / source.fs)
        self.assertTrue(np.isnan(raw).all())
        decoder = Decoder(source.fs, FREQUENCIES)
        self.assertEqual(decoder.analyze(eeg[:, -decoder.samples:]).frequency, 13)
        self.assertEqual(stimulus_level(0, 8), stimulus_level(1 / 8, 8))
        self.assertGreater(stimulus_level(0, 8), stimulus_level(1 / 16, 8))

    def test_frequency_steps_refresh_limit_and_larger_stimulus(self):
        probe = Probe()
        self.assertEqual(FREQUENCIES, tuple(range(5, 46)))
        self.assertEqual(probe.frequency, 5)
        for hz in range(6, 46):
            probe.adjust(1, 0)
            self.assertEqual(probe.frequency, hz)
        probe.adjust(1, 0)
        self.assertEqual(probe.frequency, 45)
        self.assertEqual(max_stimulus_frequency(60, 120), 29)
        self.assertEqual(max_stimulus_frequency(120, 60), 29)
        self.assertEqual(max_stimulus_frequency(120, 120), 45)
        self.assertGreaterEqual(MAX_STIMULUS_SIZE, 220)
        for hz in (5, 23, 45):
            levels = np.array([stimulus_level(frame / 120, hz) for frame in range(120)])
            self.assertEqual((levels.min(), levels.max()), (4, 252))
            self.assertEqual(np.argmax(np.abs(np.fft.rfft(levels - levels.mean()))), hz)

    def test_window_cannot_cross_dropped_samples_or_use_stale_data(self):
        window = LiveWindow(200, 1, 500)
        times = np.arange(501) / 200
        gap = times != 1
        window.append(times[gap], np.ones((1, 500)))
        self.assertIsNone(window.fresh(2.5))
        following = np.arange(501, 701) / 200
        window.append(following, np.ones((1, len(following))))
        self.assertIsNotNone(window.fresh(3.5))
        self.assertIsNone(window.fresh(4.25))

    def test_ganglion_preserves_duplicate_packet_timestamps_and_time_gaps(self):
        source = GanglionEEG.__new__(GanglionEEG)
        source.timestamp_row, source.rows = 1, [0]
        source.clock = GanglionSampleClock(200)
        data = np.array([[1, 2, 3, 4, 5, 6], [101, 101, 101.01, 101.01, 102, 102]])
        source.board = SimpleNamespace(get_board_data=lambda: data)
        times, raw, eeg = source.read(100)
        np.testing.assert_array_equal(raw, data[1])
        np.testing.assert_array_equal(eeg, data[[0]])
        np.testing.assert_allclose(np.diff(times)[:3], [.005, .005, .005])
        self.assertGreater(times[4] - times[3], .25)

    def test_headless_session_records_keys_frames_and_decisions(self):
        with patch.dict(os.environ, {'SDL_VIDEODRIVER': 'dummy', 'SDL_AUDIODRIVER': 'dummy'}):
            import pygame
            with tempfile.TemporaryDirectory() as root:
                step = 0
                events = {2: [pygame.K_RIGHT] * 8 + [pygame.K_SPACE],
                          962: [pygame.K_SPACE],
                          978: [pygame.K_SPACE],
                          980: [pygame.K_RIGHT],
                          990: [pygame.K_ESCAPE]}

                def get_events():
                    nonlocal step
                    step += 1
                    return [pygame.event.Event(pygame.KEYDOWN, key=key) for key in events.get(step, [])]

                with patch.object(pygame.event, 'get', side_effect=get_events), \
                     patch.object(pygame.time, 'Clock'), \
                     patch('run_ssvep_frequency_probe.time.perf_counter', side_effect=lambda: step / 120):
                    path = run(['--synthetic', '--frequencies', *map(str, FREQUENCIES), '--output', root])
                with (path / 'windows.csv').open(newline='') as stream:
                    windows = list(csv.DictReader(stream))
                self.assertGreater(len(windows), 12)
                self.assertTrue(all(row['estimated_hz'] == row['stimulus_hz'] == '13' for row in windows))
                self.assertTrue(all(row['candidate_hz'] == '13' for row in windows))
                self.assertEqual(set(json.loads(windows[0]['target_harmonics_snr_db_json'])), {'13', '26', '39'})
                with (path / 'frames.csv').open(newline='') as stream:
                    frames = list(csv.DictReader(stream))
                self.assertGreater(len({row['gray_level'] for row in frames}), 10)
                self.assertFalse(any(962 / 120 <= float(row['requested_s']) < 978 / 120 for row in frames))
                self.assertTrue(any(row['stimulus_hz'] == '14' for row in frames))
                summary = json.loads((path / 'summary.json').read_text())
                stimulus = json.loads((path / 'metadata.json').read_text())['stimulus']
                self.assertEqual(stimulus['gray_idle'], 205)
                self.assertEqual(stimulus['gray_center'] - stimulus['gray_amplitude'], 4)
                self.assertEqual(stimulus['gray_center'] + stimulus['gray_amplitude'], 252)
                first, restarted, switched = summary['trials']
                self.assertEqual(set(first['median_harmonics_snr_db']), {'13', '26', '39'})
                self.assertEqual(first['outcome'], 'complete')
                self.assertAlmostEqual(first['end_s'] - first['start_s'], 8)
                self.assertAlmostEqual(restarted['start_s'] - first['end_s'], 16 / 120)
                self.assertEqual(restarted['end_s'], switched['start_s'])
                self.assertEqual(switched['stimulus_hz'], 14)
                self.assertEqual(switched['outcome'], 'stopped')

    def test_synthetic_comparison_picks_strongest_after_repeats(self):
        probe, source = Probe(), SyntheticEEG()
        decoder = Decoder(source.fs, FREQUENCIES)
        for i, hz in enumerate(FREQUENCIES * 3):
            now = i * 8
            probe.frequency = hz
            self.assertTrue(probe.start(now))
            _, _, eeg = source.read(now + 4, probe.trials)
            result = decoder.analyze(eeg[:, -decoder.samples:])
            probe.active.snr.append(result.snr_db[hz])
            probe.stop(now + 5, 'complete')
        summary = probe.summary()
        self.assertTrue(all(row['valid_trials'] == 3 for row in summary.values()))
        self.assertEqual(max(summary, key=lambda hz: summary[hz]['median_snr_db']), 13)


if __name__ == '__main__':
    unittest.main()
