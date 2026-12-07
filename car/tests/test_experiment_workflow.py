import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from car import fit_fbcca_thresholds
from car.run_adaptive_preview import load_thresholds
from vendor.tdca_ssvep.import_three_target import convert_recording


class ExperimentWorkflowTests(unittest.TestCase):
    def test_exported_fbcca_thresholds_load_for_trca_replay(self):
        samples = { (0, 1, 2): [('target', 1, .3), ('target', 2, .4),
                                 ('center', 0, .01), ('center', 0, .02)] }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'fit.json'
            with patch.object(fit_fbcca_thresholds, 'load', return_value=({'sampling_rate_hz': 200},)):
                with patch.object(fit_fbcca_thresholds, 'run', return_value=([], samples)):
                    fit_fbcca_thresholds.main(['session', '--out', str(output)])
            thresholds = load_thresholds(output)
            self.assertIn((0, 1, 2), thresholds)
            self.assertGreaterEqual(thresholds[(0, 1, 2)], 0.)

    def test_packaged_converter_is_available(self):
        self.assertTrue(callable(convert_recording))
