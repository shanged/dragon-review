import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from dragon_control.io import write_json,read_json,append_jsonl
from dragon_control.modeling import metrics
from dragon_control.prospective_report import report


class ProspectiveReportTests(unittest.TestCase):
    def test_reports_released_predictions_without_double_counting_confidence_boundaries(self):
        # Minimal fabricated report inputs, kept in a temporary test directory.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            plan={'test_root':'test','selected_id':'chosen','plan_sha256':'test-only',
                  'active_at_freeze':{'run':'run','dataset':'development.json'}}
            rows=[{'match_id':'NA1_2','spawn_index':i+1,'game_start_ms':10000,
                   'snapshot_age_ms':1000,'label':label} for i,label in enumerate(['blue','red','neither'])]
            probs=[{'blue':1.,'red':0.,'neither':0.},{'blue':.1,'red':.1,'neither':.8},{'blue':.3,'red':.3,'neither':.4}]
            labels=['blue','neither','neither']
            predictions=[{'match_id':'NA1_2','spawn_index':i+1,'model':'chosen',
                          'prediction':labels[i],'actual':rows[i]['label'],'probabilities':probs[i]} for i in range(3)]
            score=metrics([r['label'] for r in rows],labels)
            write_json(root/'run/protocol.json',{'models':[{'id':'chosen','family':'logistic','feature_set':'fixture'}]})
            write_json(root/'development.json',{'rows':[{'match_id':'NA1_1'}]})
            write_json(root/'data/raw/NA1_1/match.json',{'info':{'participants':[{'puuid':'fake-a'},{'puuid':'fake-b'}]}})
            write_json(root/'test/raw/NA1_2/match.json',{'info':{'participants':[{'puuid':'fake-a'},{'puuid':'fake-c'}]}})
            write_json(root/'test/processed-v1.json',{'dataset_sha256':'fake','rows':rows,'summary':{'usable_matches':1,'examples':3}})
            write_json(root/'test/test-results-v1.json',{'plan_sha256':'test-only','dataset_sha256':'fake',
                       'metrics':{'chosen':score},'predictions':predictions,'primary_comparison':{}})
            append_jsonl(root/'test/manifests/collection.jsonl',{'match_id':'NA1_2','status':'downloaded','source_seed_current_tiers':['GOLD']})
            with patch('dragon_control.prospective_report.verify',return_value=plan):
                result=report(root,'unused')
                self.assertEqual(result['test_opportunities'],3)
                out=root/'results/prospective-final-v1'
                bins=read_json(out/'confidence-bins.json')['bins']
                self.assertEqual(sum(b['n'] for b in bins),3)
                self.assertEqual(read_json(out/'player-overlap.json')['shared_players'],1)
                self.assertTrue((out/'model-comparison.png').exists())
                with self.assertRaises(ValueError):report(root,'unused')
