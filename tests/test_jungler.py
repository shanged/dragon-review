import copy
import unittest

from dragon_control.annotation import Rules, DataQualityError
from dragon_control.features import extract_features
from dragon_control.fixtures import match_fixture
from dragon_control.io import read_json


class JunglerTests(unittest.TestCase):
    def setUp(self):
        self.match,self.timeline=match_fixture()
        self.rules=Rules(**read_json('configs/pilot.json')['rules'])
        self.match['info']['participants'][1]['summoner1Id']=11
        self.match['info']['participants'][6]['summoner2Id']=11
        for f in self.timeline['info']['frames']:
            f['participantFrames']['2'].update(level=6,xp=2400)
            f['participantFrames']['7'].update(level=5,xp=1800)

    def extract(self):
        return extract_features(self.match,self.timeline,spawn_ms=300000,
            spawn_index=1,rules=self.rules,groups=['jungler'])['features']

    def test_identifies_smite_users_and_uses_snapshot_values(self):
        self.match['info']['participants'][1].update(teamPosition='TOP',champLevel=18)
        r=self.extract()
        self.assertEqual(r['jungler_xp_diff'],600)
        self.assertEqual(r['jungler_level_diff'],1)
        self.assertEqual(r['both_junglers_identified'],1)

    def test_future_frames_and_final_role_stats_do_not_change_features(self):
        expected=self.extract()
        for f in self.timeline['info']['frames']:
            if f['timestamp']>300000:
                f['participantFrames']['2'].update(level=18,xp=99999)
        for p in self.match['info']['participants']:
            p.update(champLevel=18,teamPosition='JUNGLE',individualPosition='JUNGLE',totalMinionsKilled=9999)
        self.assertEqual(self.extract(),expected)

    def test_double_or_missing_smite_is_masked_without_guessing(self):
        self.match['info']['participants'][0]['summoner1Id']=11
        r=self.extract()
        self.assertEqual(r['blue_jungler_identified'],0)
        self.assertEqual(r['blue_jungler_xp'],0)
        self.assertEqual(r['jungler_xp_diff'],0)
        self.match['info']['participants'][6].pop('summoner2Id')
        self.assertEqual(self.extract()['red_jungler_identified'],0)

    def test_missing_snapshot_level_is_rejected_not_taken_from_final_stats(self):
        self.timeline['info']['frames'][5]['participantFrames']['2'].pop('level')
        with self.assertRaises(DataQualityError): self.extract()


if __name__=='__main__': unittest.main()
