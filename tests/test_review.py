import copy
from pathlib import Path
import tempfile
import unittest

from dragon_control.review import metric_series,clock_time,ReviewStore
from dragon_control.io import fingerprint,write_json
from dragon_control.ranks import rank_score,rank_label,summarize_ranks,fetch_current_ranks


class ReviewTests(unittest.TestCase):
    def test_unknown_distance_trend_is_not_drawn_as_zero_motion(self):
        row={'features':{'blue_jungler_identified':1,'red_jungler_identified':1,
             'both_junglers_identified':1,'blue_jungler_approach_known':0,
             'red_jungler_approach_known':0,'blue_jungler_pit_distance_reduction_per_minute':0,
             'red_jungler_pit_distance_reduction_per_minute':0,'jungler_pit_distance_reduction_diff':0}}
        self.assertNotIn('Jungler distance reduction',metric_series(row,set(row['features'])))

    def test_unknown_jungler_placeholders_are_not_drawn_as_measured_zero(self):
        row={'features':{'blue_jungler_xp':0,'red_jungler_xp':2000,
                        'blue_jungler_identified':0,'red_jungler_identified':1,
                        'jungler_xp_diff':0,'both_junglers_identified':0}}
        result=metric_series(row,set(row['features']))
        self.assertEqual(result['Jungler experience']['values'],[('Red',2000)])
        self.assertEqual(metric_series(row,{'jungler_xp_diff'}),{})

    def test_active_run_selection_omits_games_without_prediction_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[{'match_id':'NA1_1','spawn_index':1,'game_start_ms':1000,
                   'feature_groups':{'gold_diff':'economy'},'features':{'gold_diff':1}}]
            d={'config':{},'synthetic':False,'rows':rows,'opportunity_audit':[
                {'match_id':'NA1_1','spawn_index':1},
                {'match_id':'NA1_2','spawn_index':1,'eligible':False}]}
            d['dataset_sha256']=fingerprint({k:d[k] for k in ('config','synthetic','rows')})
            p={'synthetic':False,'dataset_sha256':d['dataset_sha256'],
               'split_sha256':'test','models':[{'id':'model_00'}]}
            p['protocol_sha256']=fingerprint(p)
            write_json(root/'dataset.json',d);write_json(root/'run/protocol.json',p)
            write_json(root/'configs/active-review.json',{'dataset':'dataset.json','run':'run'})
            store=ReviewStore(root)
            self.assertEqual(store.matches,['NA1_1'])
            self.assertIn('NA1_1',store.match_label('NA1_1'))

    def test_feature_selection_changes_graph_series_without_zeroing_hidden_values(self):
        row={"features":{"blue_gold":12000,"red_gold":11000,"gold_diff":1000}}
        original=copy.deepcopy(row)
        self.assertEqual(metric_series(row,{"gold_diff"})['Team gold']['values'],[("Blue minus red",1000)])
        self.assertEqual(metric_series(row,{"red_gold"})['Team gold']['values'],[("Red",11000)])
        self.assertEqual(metric_series(row,set()),{})
        self.assertEqual(row,original)
        self.assertEqual(clock_time(305999),"5:05")

    def roster(self):
        return {"info":{"participants":[{"puuid":f"fake-{i}","participantId":i,"teamId":100 if i<=5 else 200,"championName":f"Champion{i}"} for i in range(1,11)]}}

    def test_rank_averages_require_every_player_and_are_explicitly_current(self):
        match=self.roster()
        snapshots={p['puuid']:{"fetched_at":"2026-11-17T00:00:00+00:00","rank":{"score":rank_score('GOLD','II')}} for p in match['info']['participants']}
        summary=summarize_ranks(match,snapshots)
        self.assertEqual(summary['average_rank'],'Gold II')
        self.assertIn('Not historical',summary['basis'])
        snapshots['fake-10']['rank']=None
        self.assertIsNone(summarize_ranks(match,snapshots)['average_rank'])
        self.assertEqual(summarize_ranks(match,snapshots)['ranked_count'],9)
        self.assertEqual(rank_label(rank_score('CHALLENGER','I')),'Challenger')
        with self.assertRaises(ValueError):rank_score('UNKNOWN','I')

    def test_rank_lookup_ignores_flex_and_reuses_cached_results(self):
        class Fake:
            def __init__(self):self.calls=0
            def get(self,path,*,host):
                self.calls+=1
                assert host=='na1'
                return [{"queueType":"RANKED_FLEX_SR","tier":"DIAMOND","rank":"I"},
                        {"queueType":"RANKED_SOLO_5x5","tier":"SILVER","rank":"III"}]
        root=Path(__file__).resolve().parents[1]/'data/_test_tmp';root.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            client=Fake();first=fetch_current_ranks(self.roster(),directory,client=client)
            second=fetch_current_ranks(self.roster(),directory,client=client)
            self.assertEqual(client.calls,10)
            self.assertEqual(first,second)
            self.assertEqual(first['average_rank'],'Silver III')
