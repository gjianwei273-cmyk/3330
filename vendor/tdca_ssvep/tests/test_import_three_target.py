import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tdca_ssvep.dataset import load_dataset
from tdca_ssvep.import_three_target import convert_recording


class ImportTests(unittest.TestCase):
    def archive(self, path, corrupt=None):
        metadata = dict(sampling_rate_hz=200, simulated=False, practice=False,
                        closed=True, directions_hz={'UP': 7., 'LEFT': 8., 'RIGHT': 9.})
        (path / 'metadata.json').write_text(json.dumps(metadata))
        exposures = []
        rows = []
        for i, target in enumerate(('UP', 'LEFT', 'RIGHT')):
            start = 10.03 + 5 * i
            exposures.append(dict(start_s=start, end_s=start+4, valid=True,
                                  phase='GAZE', target=target, block=1, trial=i+1))
            for j in range(800):
                t = start + j/200
                v = 5*np.sin(2*np.pi*metadata['directions_hz'][target]*t)
                row = dict(sample_s=t, ch1_uv=v, ch2_uv=v, ch3_uv=v,
                           ch4_uv=10000*np.sin(2*np.pi*12*t), label=target,
                           stable=j >= 150, valid=True, phase='GAZE',
                           exposure=i, block=1, trial=i+1)
                if corrupt:
                    corrupt(i, j, row, exposures[i])
                rows.append(row)
        (path / 'events.json').write_text(json.dumps(dict(exposures=exposures)))
        with (path / 'labeled_samples.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    def test_frequency_labels_independent_trials_phase_and_four_raw_channels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.archive(root)
            out = root / 'converted.npz'
            report = convert_recording(root, out)
            d = load_dataset(out)
            self.assertEqual(d['X'].shape, (3, 4, 600))
            self.assertEqual(d['y'].tolist(), [0, 1, 2])  # UP is 7 Hz, not toolkit UP=8 Hz
            self.assertEqual(report['kept_per_frequency'], [1, 1, 1])
            self.assertGreater(float(abs(d['X'][:, 3]).max()), 1000)  # raw CH4 retained
            for trial in d['meta']['trials']:
                phase = trial['sample_start_s'] * trial['freq']
                self.assertLess(abs(phase-round(phase)), .03)
            with self.assertRaises(FileExistsError):
                convert_recording(root, out)

    def test_invalid_gap_and_nonfinite_never_become_training_trials(self):
        def corrupt(i, j, row, exposure):
            if i == 0:
                exposure['valid'] = False
            elif i == 1 and j >= 400:
                row['sample_s'] += .08
            elif i == 2 and j == 400:
                row['ch2_uv'] = float('nan')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.archive(root, corrupt)
            with self.assertRaisesRegex(ValueError, '没有可用'):
                convert_recording(root, root / 'bad.npz')
            self.assertFalse((root / 'bad.npz').exists())

    def test_channel_three_artifact_excluded_but_no_label_reassignment(self):
        def corrupt(i, j, row, exposure):
            if i == 0:
                row['ch3_uv'] *= 100
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.archive(root, corrupt)
            report = convert_recording(root, root / 'clean.npz')
            self.assertEqual(report['kept_per_frequency'], [0, 1, 1])
            self.assertEqual(len(report['excluded']), 1)
            self.assertEqual(load_dataset(root / 'clean.npz')['y'].tolist(), [1, 2])

    def test_simulated_unclosed_or_wrong_frequency_archive_rejected(self):
        for change in ({'simulated': True}, {'closed': False}, {'directions_hz': {'UP': 10}}):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.archive(root)
                p = root / 'metadata.json'
                m = json.loads(p.read_text())
                m.update(change)
                p.write_text(json.dumps(m))
                with self.assertRaises(ValueError):
                    convert_recording(root, root / 'bad.npz')
