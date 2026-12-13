import copy
from pathlib import Path
import unittest

from dragon_control.annotation import Rules
from dragon_control.explorer import FeatureExplorer,selection_experiment
from dragon_control.features import extract_features
from dragon_control.fixtures import match_fixture
from dragon_control.io import read_json

ROOT=Path(__file__).resolve().parents[1]


class ExplorerTests(unittest.TestCase):
    def setUp(self):
        config=read_json(ROOT/'configs/pilot.json')
        match,timeline=match_fixture()
        features=extract_features(match,timeline,spawn_ms=300000,spawn_index=1,rules=Rules(**config['rules']),groups=config['feature_groups'])
        self.row={**features,'spawn_ms':300000,'spawn_index':1,'label':'red'}
        self.pred={'prediction':'blue','probabilities':{'blue':.6,'red':.3,'neither':.1}}
        self.template=read_json(ROOT/'configs/pilot-experiments.json')

    def make(self,**kwargs):
        return FeatureExplorer([self.row],[self.pred],['gold_diff'],self.template,**kwargs)

    def test_group_and_individual_checkboxes_filter_values_without_altering_predictions(self):
        saved=copy.deepcopy(self.pred)
        e=self.make()
        e.group_boxes['economy'].value=False
        self.assertTrue(all(e.ownership[n]!='economy' for n in e.selected))
        self.assertNotIn('gold diff</td>',e.values.value)
        e.feature_boxes['gold_diff'].value=True
        self.assertIn('gold diff</td>',e.values.value)
        self.assertEqual(e.predictions,[saved])
        self.assertNotIn('Actual: red',e.summary.value)
        e.select([])
        self.assertIn('No features selected',e.values.value)
        self.assertIn('Saved prediction: blue',e.summary.value)
        e._prepare_export(None)
        self.assertIn('Select at least one',e.export_status.value)

    def test_export_exactly_preserves_selected_columns_and_does_not_mutate_template(self):
        before=copy.deepcopy(self.template)
        chosen=['gold_diff','blue_near_pit_count']
        exported=selection_experiment(self.row['feature_groups'],chosen,self.template)
        spec=exported['feature_sets']['custom_selection']
        recovered={n for n,g in self.row['feature_groups'].items() if g in spec['groups'] and n not in spec['exclude_columns']}
        self.assertEqual(recovered,set(chosen))
        self.assertEqual(self.template,before)
        with self.assertRaises(ValueError):selection_experiment(self.row['feature_groups'],['unknown'],self.template)

    def test_reveal_is_explicit(self):
        self.assertNotIn('Actual: red',self.make().summary.value)
        self.assertIn('Actual: red',self.make(reveal_outcomes=True).summary.value)

    def test_position_view_follows_opportunity_and_is_hidden_with_position_features(self):
        calls=[]
        def provider(i):calls.append(i);return b'test-image-bytes'
        second={**self.row,'spawn_index':2,'spawn_ms':660000}
        e=FeatureExplorer([self.row,second],[self.pred,self.pred],['gold_diff'],self.template,position_provider=provider)
        self.assertEqual(calls,[0])
        e.opportunity.value=1
        self.assertEqual(calls,[0,1])
        e.group_boxes['positioning'].value=False
        self.assertEqual(e.position_panel.children,())
        e.group_boxes['positioning'].value=True
        self.assertEqual(len(e.position_panel.children),1)
        self.assertEqual(calls,[0,1])
