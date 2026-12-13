from pathlib import Path
import tempfile
import unittest

from dragon_control.boosting_challenger import temporal_folds,fit_challenger
from dragon_control.dataset import build,freeze_development_splits
from dragon_control.fixtures import write_smoke_fixtures
from dragon_control.io import read_json
from dragon_control.modeling import predict_features


class ChallengerTests(unittest.TestCase):
    def test_temporal_folds_keep_equal_start_matches_together_and_no_future_training(self):
        rows=[{'match_id':str(i),'game_start_ms':i//2,'label':label} for i in range(30) for label in ('blue','red','neither')]
        folds=temporal_folds(rows)
        self.assertEqual(len(folds),3)
        for a,b in folds:
            self.assertLess(max(r['game_start_ms'] for r in a),min(r['game_start_ms'] for r in b))
            self.assertFalse({r['match_id'] for r in a}&{r['match_id'] for r in b})

    def test_saved_challenger_uses_training_only_folds_and_supports_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write_smoke_fixtures(root,count=24)
            build(read_json('configs/pilot.json'),root,root/'dataset.json',synthetic=True)
            d=read_json(root/'dataset.json');s=freeze_development_splits(d,root/'splits.json')
            e={'seed':441,'baseline_logistic':{'C':1.0,'class_weight':'balanced'},
               'grid':{'max_iter':[5],'max_leaf_nodes':[3],'min_samples_leaf':[2]}}
            fit_challenger(d,s,d['feature_names'],e,root/'run',synthetic=True)
            design=read_json(root/'run/design-before-fit.json')
            outer=set(s['cohorts']['validation'])
            for f in design['folds']:
                self.assertFalse(outer&set(f['train_matches']+f['inner_validation_matches']))
            p=predict_features(root/'run',[d['rows'][0]['features']])[0]
            self.assertAlmostEqual(sum(p['probabilities'].values()),1.0)
            self.assertTrue(p['synthetic_model'])
