import copy
import unittest
import numpy as np

from dragon_control.explanations import forest_path_effects,replacement_sensitivity
from dragon_control.mapview import prior_objective_events
from dragon_control.ranks import summarize_ranks


class ExplanationTests(unittest.TestCase):
    def test_roster_keeps_both_teams_visible_in_red_then_blue_order(self):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from dragon_control.fixtures import match_fixture
        from dragon_control.mapview import draw_roster
        class Assets:
            def champion(self,cid):return None
        match,timeline=match_fixture();before=copy.deepcopy((match,timeline))
        fig=Figure(figsize=(3,6));ax=fig.add_subplot()
        order=draw_roster(ax,match,timeline,{'snapshot_ms':240000},Assets())
        teams={p['participantId']:p['teamId'] for p in match['info']['participants']}
        self.assertEqual(len(order),10)
        self.assertTrue(all(teams[pid]==200 for pid in order[:5]))
        self.assertTrue(all(teams[pid]==100 for pid in order[5:]))
        FigureCanvasAgg(fig).draw()
        self.assertEqual((match,timeline),before)

    def test_champion_icon_markers_render_with_supported_patch_properties(self):
        from pathlib import Path
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from dragon_control.fixtures import match_fixture
        from dragon_control.mapview import draw_map
        from dragon_control.io import read_json
        class Assets:
            def image(self,name):return None
            def champion(self,cid):return np.ones((4,4,4))
        match,timeline=match_fixture()
        before=copy.deepcopy(timeline)
        rules=read_json(Path(__file__).resolve().parents[1]/'configs/pilot.json')['rules']
        fig=Figure(figsize=(6,6));ax=fig.add_subplot()
        draw_map(ax,match,timeline,{'snapshot_ms':240000,'spawn_ms':300000},rules,Assets(),objectives=True,towers=True)
        FigureCanvasAgg(fig).draw()
        self.assertEqual(timeline,before)

    def test_forest_contributions_reconstruct_each_class_probability(self):
        from sklearn.ensemble import RandomForestClassifier
        rng=np.random.default_rng(441)
        x=rng.normal(size=(90,4));y=np.array(['blue','red','neither']*30)
        model=RandomForestClassifier(n_estimators=15,max_depth=5,class_weight='balanced',random_state=441).fit(x,y)
        original=copy.deepcopy(x)
        for row in x[:5]:
            for target in model.classes_:
                result=forest_path_effects(model,row,['a','b','c','d'],target)
                self.assertAlmostEqual(result['baseline']+sum(result['effects'].values()),result['probability'],places=9)
                self.assertTrue(result['additive'])
        np.testing.assert_array_equal(x,original)

    def test_replacement_is_one_feature_at_a_time_and_not_additive(self):
        class Model:
            classes_=['blue','red']
            def predict_proba(self,x):
                p=np.asarray(x).sum(axis=1)/10
                return np.column_stack([p,1-p])
        result=replacement_sensitivity(Model(),[2,3],['a','b'],'blue',[1,1])
        self.assertAlmostEqual(result['effects']['a'],.1)
        self.assertAlmostEqual(result['effects']['b'],.2)
        self.assertFalse(result['additive'])

    def test_objective_overlays_never_use_future_or_exact_cutoff_events(self):
        timeline={'info':{'frames':[{'events':[
            {'timestamp':99,'type':'BUILDING_KILL','buildingType':'TOWER_BUILDING'},
            {'timestamp':100,'type':'ELITE_MONSTER_KILL','monsterType':'DRAGON'},
            {'timestamp':101,'type':'BUILDING_KILL','buildingType':'TOWER_BUILDING'},
            {'timestamp':50,'type':'CHAMPION_KILL'}]}]}}
        before=copy.deepcopy(timeline)
        events=prior_objective_events(timeline,100)
        self.assertEqual([e['timestamp'] for e in events],[99])
        self.assertEqual(timeline,before)

    def test_rank_unknown_and_unranked_have_different_reasons(self):
        match={'info':{'participants':[{'participantId':1,'puuid':'a','teamId':100},{'participantId':2,'puuid':'b','teamId':200}]}}
        result=summarize_ranks(match,{'a':{'rank':None,'fetched_at':'2026-11-17T00:00:00+00:00'}})
        self.assertEqual(result['unranked_count'],1)
        self.assertEqual(result['not_looked_up_count'],1)
        self.assertNotEqual(result['players'][0]['reason'],result['players'][1]['reason'])
