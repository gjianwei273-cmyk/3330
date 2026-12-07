import unittest

import numpy as np

from car.compare_trca_vote import combine, direction_evidence, replay_votes, summarize_all_directions
from car.trca_vote_model import VoteGate


class TrcaVoteTests(unittest.TestCase):
    def test_independent_votes_abstain_and_can_pass_confirmation_between_models(self):
        gate = VoteGate('abstention')
        mask = (0, 1, 2)
        up = np.array([1.4, .2, .1])
        left = np.array([.2, 1.4, .1])
        weak_left = np.array([.1, .8, .1])
        first = gate.decide({}, mask, up, weak_left)
        self.assertEqual((first['command'], first['vote_source']), ('STOP', 'FBCCA only'))
        second = gate.decide({}, mask, None, up)
        self.assertEqual((second['command'], second['vote_source']), ('UP', 'TRCA only'))
        both = gate.decide({}, mask, up, up)
        self.assertEqual((both['command'], both['vote_source']), ('UP', 'both agree'))
        conflict = gate.decide({}, mask, up, left)
        self.assertEqual((conflict['command'], conflict['vote_source']), ('STOP', 'different qualified directions'))
        self.assertEqual(gate.decide({}, mask, None, None)['vote_source'], 'both abstain')
        self.assertEqual(gate.decide({}, (1, 2), up, up)['command'], 'STOP')

    def test_fbcca_evidence_requires_absolute_margin_and_intent_checks(self):
        scores = [.25, .1, .08]
        accepted = direction_evidence(scores, .13, background=.17, intent=.06)
        rejected = direction_evidence(scores, .13, background=.21, intent=.06)
        self.assertGreater(accepted[0], 1.)
        self.assertLess(rejected[0], 1.)
        self.assertTrue(np.all(accepted[1:] < 1.))

    def test_weighted_vote_can_resolve_borderline_evidence_but_agreement_cannot(self):
        fbcca = np.array([.9, .1, .1])
        trca = np.array([1.4, .1, .1])
        self.assertGreater(combine(fbcca, trca, 'weighted')[0], 1.)
        self.assertLess(combine(fbcca, trca, 'agreement')[0], 1.)
        self.assertLess(combine(fbcca, trca[[1,0,2]], 'weighted')[0], 1.)

    def test_replay_requires_confirmation_and_stops_on_bad_quality(self):
        mask = (0,1,2)
        entry = (mask, None, 0., 1., [.32,.1,.1], .15)
        baseline = [dict(now=t, command='STOP', scores=None, reason='quality') for t in (1.,1.2,1.4,1.6)]
        windows = {1.:entry, 1.2:entry, 1.4:None, 1.6:entry}
        votes = {t:np.array([1.5,.1,.1]) for t in (1.,1.2,1.6)}
        rows = replay_votes(baseline, windows, votes, {mask:.06}, 'weighted')
        self.assertEqual([r['command'] for r in rows], ['STOP','UP','STOP','STOP'])
        self.assertGreater(rows[1]['vote_scores'][0], 1.)

    def test_summary_counts_stop_against_gaze_and_any_motion_during_rest(self):
        def cue(start, end, phase, target):
            return dict(start_s=start, end_s=end, phase=phase, target=target,
                        valid=True, block=3, trial=1)

        exposures = [cue(0, 2, 'GAZE', 'LEFT'), cue(2, 3, 'REST', 'REST'),
                     cue(3, 4, 'SWITCH', 'RIGHT'), cue(4, 5, 'SWITCH', 'UP')]
        timings = [(0, 'STOP'), (.5, 'STOP'), (1, 'LEFT'), (1.5, 'RIGHT'),
                   (2, 'LEFT'), (2.5, 'STOP'), (3, 'RIGHT'), (3.5, 'RIGHT'),
                   (4, 'RIGHT'), (4.5, 'UP')]
        rows = [dict(now=t, command=c, reason='test') for t,c in timings]
        summary = summarize_all_directions(rows, exposures, 5.)
        self.assertEqual(summary['gaze_confusion_seconds']['LEFT'],
                         {'UP':0., 'LEFT':.5, 'RIGHT':.5, 'STOP':.25, 'unknown':0.})
        self.assertAlmostEqual(summary['macro_correct_fraction'], .4)
        self.assertAlmostEqual(summary['direction_output_accuracy'], .5)
        self.assertAlmostEqual(summary['direction_output_coverage'], .8)
        self.assertAlmostEqual(summary['rest_after_any_direction']['wrong_s'], .5)
        self.assertEqual(summary['switch_by_pair']['RIGHT->UP']['acquired'], 1)
        self.assertAlmostEqual(summary['switch_by_pair']['RIGHT->UP']['median_confirmed_s'], .9)
