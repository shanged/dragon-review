import copy
import unittest

from dragon_control.annotation import Rules
from dragon_control.features import extract_features
from dragon_control.fixtures import match_fixture
from dragon_control.io import read_json


class SetupApproachTests(unittest.TestCase):
    def setUp(self):
        self.match,self.timeline=match_fixture()
        self.rules=Rules(**read_json('configs/pilot.json')['rules'])
        self.match['info']['participants'][1]['summoner1Id']=11
        self.match['info']['participants'][6]['summoner1Id']=11
        for f in self.timeline['info']['frames']:
            for p in f['participantFrames'].values():
                p['championStats'].update(health=500,healthMax=1000)
                p['position']={'x':self.rules.pit_x+5000,'y':self.rules.pit_y}
        self.timeline['info']['frames'][5]['participantFrames']['2']['position']['x']-=2000

    def extract(self,spawn=300000):
        return extract_features(self.match,self.timeline,spawn_ms=spawn,spawn_index=1,
             rules=self.rules,groups=['jungle_setup','approach'])['features']

    def test_measures_health_distance_and_positive_radial_reduction(self):
        r=self.extract()
        self.assertEqual(r['blue_jungler_health_fraction'],.5)
        self.assertEqual(r['blue_jungler_pit_distance'],3000)
        self.assertEqual(r['blue_jungler_pit_distance_reduction_per_minute'],2000)
        self.assertEqual(r['blue_mean_pit_distance_reduction_per_minute'],400)
        self.assertEqual(r['approach_interval_seconds'],60)

    def test_post_spawn_frames_and_events_never_change_features(self):
        expected=self.extract()
        for f in self.timeline['info']['frames']:
            if f['timestamp']>300000:
                f['participantFrames']['2']['position']['x']=0
                f['participantFrames']['2']['championStats']['health']=0
                f['events'].append({'type':'CHAMPION_KILL','victimId':2,'timestamp':f['timestamp']})
        self.assertEqual(expected,self.extract())

    def test_no_previous_frame_and_large_gap_have_explicit_missing_masks(self):
        r=self.extract(spawn=0)
        self.assertEqual(r['approach_history_available'],0)
        self.assertEqual(r['blue_jungler_approach_known'],0)
        self.timeline['info']['frames']=[f for f in self.timeline['info']['frames'] if f['timestamp']!=240000]
        self.assertEqual(self.extract()['approach_history_available'],0)

    def test_death_between_endpoints_excludes_false_return_movement(self):
        self.timeline['info']['frames'][5]['events'].append({'type':'CHAMPION_KILL','victimId':2,'timestamp':270000})
        r=self.extract()
        self.assertEqual(r['blue_approach_player_count'],4)
        self.assertEqual(r['blue_jungler_approach_known'],0)
        self.assertEqual(r['blue_jungler_pit_distance_reduction_per_minute'],0)

    def test_dead_endpoint_and_ambiguous_smite_are_not_guessed(self):
        self.timeline['info']['frames'][4]['participantFrames']['2']['championStats']['health']=0
        self.assertEqual(self.extract()['blue_jungler_approach_known'],0)
        self.match['info']['participants'][0]['summoner2Id']=11
        r=self.extract()
        self.assertEqual(r['blue_jungle_setup_known'],0)
        self.assertEqual(r['blue_jungler_pit_distance'],0)


if __name__=='__main__':unittest.main()
