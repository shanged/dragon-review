from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dragon_control.io import write_json,fingerprint
from dragon_control.review import ReviewStore


class FinalGameBrowsingTests(unittest.TestCase):
    def fixture(self,root):
        store=ReviewStore.__new__(ReviewStore)
        store.project=root;store.run=root/'run'
        dev={'match_id':'development','spawn_index':1,'game_start_ms':1,'features':{'gold_diff':1}}
        store.data={'config':{'rules':{}},'rows':[dev]}
        store.rows={('development',1):dev};store.matches=['development'];store.starts={'development':1}
        store.models={'model_04':{'features':['gold_diff']}}
        store.audits={'development':[]};store.cohorts={'development':'train'};store.seed_tiers={}
        store._raw={};store._predictions={};store._final_predictions={};store.final_match_ids=set();store.final_games_error=''
        match,timeline={'name':'test raw match'},{'name':'test raw timeline'}
        row={'match_id':'test','spawn_index':1,'game_start_ms':2,'features':{'gold_diff':2},
             'source_sha256':fingerprint({'match':match,'timeline':timeline})}
        data={'config':{'rules':{}},'synthetic':False,'rows':[row],
              'opportunity_audit':[{'match_id':'test','spawn_index':1}]}
        data['dataset_sha256']=fingerprint({k:data[k] for k in ('config','synthetic','rows')})
        write_json(root/'holdout/processed-v1.json',data)
        write_json(root/'holdout/raw/test/match.json',match);write_json(root/'holdout/raw/test/timeline.json',timeline)
        prediction={'model':'model_04','match_id':'test','spawn_index':1,'prediction':'blue',
                    'probabilities':{'blue':.6,'neither':.1,'red':.3}}
        store.final_results={'test_root':str(root/'holdout'),'dataset_sha256':data['dataset_sha256'],
                             'opportunities':1,'predictions':[prediction]}
        return store,data,prediction

    def test_final_games_use_original_predictions_and_separate_raw_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            store,data,prediction=self.fixture(Path(directory));store._attach_final_games()
            with patch('dragon_control.review.predict_features',side_effect=AssertionError('Must use saved test predictions')):
                self.assertEqual(store.prediction('test',1,'model_04'),prediction)
            self.assertEqual(store.cohorts,{'development':'train','test':'test'})
            self.assertEqual(store.raw('test')[0],{'name':'test raw match'})
            self.assertEqual(len(store.data['rows']),1)
            with patch('dragon_control.review.predict_features',return_value=[{'prediction':'red'}]) as predict:
                self.assertEqual(store.prediction('development',1,'model_04'),{'prediction':'red'})
                self.assertEqual(predict.call_args.args[1],[{'gold_diff':1}])

    def test_changed_data_or_missing_saved_predictions_cannot_be_attached(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);store,data,prediction=self.fixture(root)
            data['rows'][0]['features']['gold_diff']=999;write_json(root/'holdout/processed-v1.json',data)
            with self.assertRaisesRegex(ValueError,'does not match'):store._attach_final_games()
            store,data,prediction=self.fixture(root);store.final_results['predictions']=[]
            with self.assertRaisesRegex(ValueError,'do not cover'):store._attach_final_games()
            self.assertEqual(store.final_match_ids,set())
