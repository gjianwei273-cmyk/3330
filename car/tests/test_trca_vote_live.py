import contextlib
import io
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from car import run_trca_vote_car, run_trca_vote_preview
from car.practical_fbcca import SafeOutput
from car.run_adaptive_preview import load_thresholds


class VoteLiveTests(unittest.TestCase):
    def decoder(self):
        thresholds = load_thresholds()
        return run_trca_vote_preview.AgreementDecoder(
            200, thresholds, run_trca_vote_preview.load_profiles(thresholds))

    def test_documented_final_command_selects_standard_car_mode(self):
        guide = Path(__file__).resolve().parents[2] / 'docs' / 'TRCA_VOTE_FINAL.md'
        command = next(line for line in guide.read_text(encoding='utf-8').splitlines()
                       if ' -m car.run_trca_vote_car ' in line)
        _, _, _, *args = command.split()
        self.assertEqual(args, ['--windowed', '--car-port', 'COM10'])

        with patch.object(run_trca_vote_preview, 'run_adaptive') as run:
            run_trca_vote_car.main(args)
        self.assertTrue(run.call_args.kwargs['car'])
        self.assertEqual(run.call_args.kwargs['log_prefix'], 'trca_vote_car')
        decoder = run.call_args.kwargs['decoder_builder'](load_thresholds())(200)
        self.assertIsNone(decoder.frontal)
        self.assertEqual(set(decoder.profiles), {(1,), (1, 2), (0, 1, 2)})

    def test_epoch_timestamp_is_converted_to_stimulus_relative_time(self):
        decoder = self.decoder()
        decoder.set_stimulus_clock(100., 1_790_000_000.)
        stamps = decoder.epoch + np.arange(40) / 200
        with patch.object(decoder, 'ingest_relative') as ingest:
            decoder.ingest(np.zeros((4,40)), stamps, 100.2)
        np.testing.assert_allclose(ingest.call_args.args[1], np.arange(40) / 200, atol=1e-6)
        self.assertEqual(decoder.ingest(np.zeros((4,40)), stamps, 102.)['command'], 'STOP')
        self.assertIsNone(decoder.clock.last_raw)

    def test_disagreement_and_channel_fault_stop_confirmed_up(self):
        decoder = self.decoder()
        scorer, _ = decoder.profiles[(0,1,2)]
        def stream(spike=False):
            nonlocal index
            t = index * .2 + np.arange(40) / 200
            signal = 20 * np.array([np.sin(2*np.pi*7*t+p) for p in (0.,.4,.8,1.2)])
            if spike:
                signal[:3,-1] += 900
            index += 1
            return decoder.ingest_relative(signal, t, index*.2)

        index = 0
        with patch.object(scorer, 'score', return_value=np.array([[.7,.1,.1]])) as scores:
            for _ in range(12):
                row = stream()
            self.assertEqual(row['command'], 'UP')
            self.assertEqual(row['vote_mode'], 'abstention')
            scores.return_value = np.array([[.1,.7,.1]])
            self.assertEqual(stream()['command'], 'STOP')
            scores.return_value = np.array([[.7,.1,.1]])
            self.assertEqual(stream()['command'], 'STOP')
            self.assertEqual(stream()['command'], 'UP')
            self.assertEqual(stream(spike=True)['command'], 'STOP')

    def test_both_entrypoints_reuse_ui_and_only_car_opens_port(self):
        from brainflow.board_shim import BoardShim
        import pygame

        class Link:
            def __init__(self):
                self.written = []
                self.closed = False

            def write(self, data):
                self.written.append(data)
                return len(data)

            def close(self):
                self.closed = True

        for car, guard in product((False, True), repeat=2):
            with self.subTest(car=car, guard=guard), tempfile.TemporaryDirectory() as tmp:
                link = Link()
                with contextlib.ExitStack() as stack:
                    stack.enter_context(patch.dict('os.environ', {'SDL_VIDEODRIVER':'dummy', 'SDL_AUDIODRIVER':'dummy'}))
                    for method in ('prepare_session','start_stream','stop_stream','release_session'):
                        stack.enter_context(patch.object(BoardShim, method))
                    stack.enter_context(patch.object(BoardShim, 'get_board_data', return_value=np.empty((25,0))))
                    stack.enter_context(patch.object(pygame.event, 'get', return_value=[pygame.event.Event(pygame.QUIT)]))
                    caption = stack.enter_context(patch.object(pygame.display, 'set_caption'))
                    opened = stack.enter_context(patch('serial.Serial', return_value=link))
                    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    args = ['--windowed', '--frame-log', str(Path(tmp) / 'frames.json')]
                    if guard:
                        args.append('--frontal-guard')
                    if car:
                        run_trca_vote_car.main([*args, '--car-port', 'COM10'])
                    else:
                        run_trca_vote_preview.main(args)
                self.assertEqual('CH4 Guard' in caption.call_args.args[0], guard)
                if car:
                    opened.assert_called_once_with('COM10', 9600, write_timeout=.2)
                    self.assertEqual((link.written[0],link.written[-1]), (b'S',b'S'))
                    self.assertTrue(link.closed)
                else:
                    opened.assert_not_called()

    def test_car_requires_an_explicit_port(self):
        for flags in ([], ['--frontal-guard']):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as raised:
                    run_trca_vote_car.main(['--windowed', *flags])
                self.assertEqual(raised.exception.code, 2)
                self.assertIn('--car-port', stderr.getvalue())

    def test_monitor_logs_disagreement_without_vetoing_fbcca(self):
        decoder = self.decoder()
        decoder.monitor = True
        scorer, _ = decoder.profiles[(0,1,2)]
        with patch.object(scorer, 'score', return_value=np.array([[.1,.7,.1]])):
            for i in range(12):
                t = i*.2 + np.arange(40)/200
                eeg = 20*np.array([np.sin(2*np.pi*7*t+p) for p in (0.,.4,.8,1.2)])
                row = decoder.ingest_relative(eeg, t, (i+1)*.2)
        self.assertEqual((row['command'], row['fbcca_command'], row['vote_command']), ('UP','UP','STOP'))
        self.assertEqual(row['vote_source'], 'different qualified directions')
        self.assertEqual(row['scores'], row['fbcca_scores'])
        with self.assertRaisesRegex(SystemExit, 'no-car preview'):
            run_trca_vote_car.main(['--car-port','COM10','--monitor-trca'])

    def test_unusable_trca_leaves_healthy_fbcca_eligible(self):
        decoder = self.decoder()
        scorer, _ = decoder.profiles[(0,1,2)]
        with patch.object(scorer, 'score', return_value=np.array([[np.nan,.1,.1]])):
            for i in range(12):
                t = i*.2 + np.arange(40)/200
                eeg = 20*np.array([np.sin(2*np.pi*7*t+p) for p in (0.,.4,.8,1.2)])
                row = decoder.ingest_relative(eeg, t, (i+1)*.2)
        self.assertEqual(row['command'], 'UP')
        self.assertEqual(row['vote_source'], 'FBCCA only')
        self.assertIsNone(row['trca_scores'])

    def test_frontal_guard_stops_before_scoring_and_requires_fresh_eeg(self):
        with patch.object(run_trca_vote_preview, 'run_adaptive') as run:
            run_trca_vote_car.main(['--car-port', 'COM10', '--frontal-guard'])
        self.assertTrue(run.call_args.kwargs['car'])
        self.assertEqual(run.call_args.kwargs['log_prefix'], 'trca_vote_car_frontal')
        decoder = run.call_args.kwargs['decoder_builder'](load_thresholds())(200)
        link = Mock()
        link.write.return_value = 1
        output = SafeOutput(link)
        scorer, _ = decoder.profiles[(0,1,2)]
        def frame(index, *, pulse=False, invalid=False):
            t = index*.2 + np.arange(40)/200
            eeg = 20*np.array([np.sin(2*np.pi*7*t+p) for p in (0., .4, .8, 1.2)])
            eeg[3] = 500*np.sin(np.linspace(0, np.pi, 40)) if pulse else 0.
            if invalid:
                eeg[3, 10] = np.nan
            now = (index+1)*.2
            row = decoder.ingest_relative(eeg, t, now)
            if row is not None:
                output.publish(row, now)
            return row

        with patch.object(scorer, 'score', return_value=np.array([[.7,.1,.1]])) as scored:
            for index in range(12):
                row = frame(index)
            self.assertEqual(row['command'], 'UP')
            link.write.assert_called_with(b'F')
            calls = scored.call_count
            row = frame(12, pulse=True)
            self.assertEqual(row['command'], 'STOP')
            link.write.assert_called_with(b'S')
            self.assertTrue(row['frontal_stopped'])
            self.assertEqual(row['eye_stop']['channel'], 4)
            self.assertTrue(all(not channel.values for channel in decoder.channels))
            self.assertEqual(scored.call_count, calls)
            self.assertEqual(frame(13, invalid=True)['command'], 'STOP')
            self.assertTrue(decoder.frontal.active)
            link.reset_mock()
            for index in range(14, 32):
                row = frame(index)
                if row['command'] == 'UP':
                    link.write.assert_called_with(b'F')
                    self.assertGreaterEqual(index, 23)
                    break
                self.assertTrue(all(call.args == (b'S',) for call in link.write.call_args_list))
            else:
                self.fail('Movement did not resume after fresh EEG confirmed UP')

    def test_car_help_lists_frontal_guard(self):
        with contextlib.redirect_stdout(io.StringIO()) as stdout, self.assertRaises(SystemExit) as raised:
            run_trca_vote_car.main(['--help'])
        self.assertEqual(raised.exception.code, 0)
        self.assertIn('--frontal-guard', stdout.getvalue())
