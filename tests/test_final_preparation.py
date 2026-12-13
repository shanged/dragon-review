import copy
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dragon_control.io import fingerprint, read_json, write_json, file_sha256
from dragon_control.human_review import prepare, check, FIELDS
from dragon_control.final_protocol import freeze, verify, collect_holdout, SOURCE, SEEDS, REVIEW, revise_validation
from dragon_control.fixtures import match_fixture
from dragon_control.dataset import build
from dragon_control.prospective import claim_release, process, validate_processed, release


class ReviewPreparationTests(unittest.TestCase):
    def test_blank_review_is_not_human_approval_and_duplicates_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            match,timeline=match_fixture()
            write_json(root/'raw/NA1_1/match.json',match);write_json(root/'raw/NA1_1/timeline.json',timeline)
            d={'synthetic':False,'dataset_sha256':'fixture-not-project-evidence',
               'config':{'rules':read_json('configs/pilot.json')['rules']},'rows':[],
               'opportunity_audit':[{'match_id':'NA1_1','spawn_index':1,'spawn_ms':300000,
                  'horizon_end_ms':420000,'eligible':True,'label':'blue','acquisition_ms':360000}]}
            out=root/'packet';prepare(d,root,out,size=1)
            self.assertFalse(check(out/'packet.json',out/'blank-responses.csv')['human_review_completed'])
            with (out/'responses.csv').open('w',newline='') as stream:
                w=csv.DictWriter(stream,fieldnames=FIELDS);w.writeheader()
                w.writerow({'case_id':'case-01','expected_label':'red','snapshot_valid':'yes',
                            'timing_rule_valid':'yes','reviewer':'test human'})
            result=check(out/'packet.json',out/'responses.csv')
            self.assertTrue(result['human_review_completed'])
            self.assertFalse(result['ready_for_final_evaluation'])
            with (out/'responses.csv').open('a') as stream:stream.write('case-01,blue,yes,yes,test human,\n')
            with self.assertRaisesRegex(ValueError,'duplicate'):check(out/'packet.json',out/'responses.csv')

    def test_strict_credit_policy_quarantines_non_roster_killer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c=read_json('configs/pilot.json');c['require_roster_dragon_credit']=True
            for number in (1,2):
                m,t=match_fixture(number)
                if number==1:
                    next(e for f in t['info']['frames'] for e in f['events'] if e.get('type')=='ELITE_MONSTER_KILL')['killerId']=0
                write_json(root/f'raw/NA1_{number}/match.json',m);write_json(root/f'raw/NA1_{number}/timeline.json',t)
            build(c,root,root/'dataset.json',synthetic=True)
            d=read_json(root/'dataset.json')
            self.assertEqual({r['match_id'] for r in d['rows']},{'NA1_2'})
            self.assertIn('roster',d['excluded_matches'][0]['reason'])


class FrozenPlanTests(unittest.TestCase):
    def test_validation_revision_is_explicit_and_preserves_models_and_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.project(root);v1=root/'v1.json';v2=root/'v2.json'
            freeze(root,v1,'2030-01-01T00:00:00Z','2030-01-03T00:00:00Z',now=0)
            before=file_sha256(v1);original=read_json(v1)
            write_json(root/'audit.json',{'test_only':True})
            (root/'dragon_control/automated_validation.py').write_text('test checker')
            with patch('dragon_control.automated_validation.verify_evidence',return_value={'limitations':['Test evidence.']}):
                revise_validation(root,v1,'audit.json',v2,now=0)
                with self.assertRaisesRegex(ValueError,'future'):
                    revise_validation(root,v1,'audit.json',root/'late.json',now=2000000000)
            updated=verify(root,v2)
            self.assertEqual(file_sha256(v1),before)
            self.assertEqual(original['test_collection'],updated['test_collection'])
            self.assertEqual(original['active_at_freeze'],updated['active_at_freeze'])
            self.assertFalse(updated['annotation_validation']['human_review_required'])

    def test_prospective_scoring_integration_on_explicit_synthetic_smoke_models(self):
        # Only the prior validation gate is mocked. Actual saved-model inference,
        # probability metrics, paired bootstrap, reporting, and release claim run.
        # Everything stays in a temporary directory, never project evidence.
        from dragon_control.__main__ import run_smoke
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run_smoke(root/'smoke',ml=True)
            d=read_json(root/'smoke/dataset.json');s=read_json(root/'smoke/splits.json')
            p=read_json(root/'smoke/run/protocol.json')
            rows=[r for r in d['rows'] if r['match_id'] in s['cohorts']['test']]
            out=root/'holdout';out.mkdir()
            plan={'active_at_freeze':{'run':'smoke/run'},'selected_id':p['selected_id'],
                  'model_ids':[m['id'] for m in p['models']],'plan_sha256':'SYNTHETIC_TEST_ONLY',
                  'evaluation':{'bootstrap_replicates':100,'seed':441}}
            before={m['id']:file_sha256(root/'smoke/run'/(m['id']+'.joblib')) for m in p['models']}
            with patch('dragon_control.prospective.validate_processed',return_value=(plan,out,
                    {'rows':rows,'dataset_sha256':d['dataset_sha256']})):
                result=release(root,'unused')
                self.assertTrue(result['test_results_released'])
                self.assertEqual(result['selected_metrics']['n'],len(rows))
                self.assertTrue((out/'comparison.csv').exists())
                with self.assertRaises(FileExistsError):release(root,'unused')
            self.assertEqual(before,{m['id']:file_sha256(root/'smoke/run'/(m['id']+'.joblib')) for m in p['models']})

    def test_missing_human_review_blocks_processing_before_raw_data_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            with patch('dragon_control.prospective.verify',return_value={
                    'responses_path':'missing.csv','review_packet':'missing.json'}):
                with self.assertRaisesRegex(ValueError,'review responses are missing'):
                    process(root,root/'plan.json')

    def test_release_claim_cannot_be_repeated_for_the_same_cohort(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan={'plan_sha256':'test-only'}
            claim_release(root,plan)
            with self.assertRaises(FileExistsError):claim_release(root,plan)

    def test_changed_processing_receipt_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'holdout';out.mkdir()
            write_json(out/'processed-v1.json',{'changed':True})
            write_json(out/'processing-receipt.json',{'plan_sha256':'test',
              'dataset_file_sha256':'incorrect','validation_evidence_sha256':'test','raw_files':{}})
            with patch('dragon_control.prospective.reviewed_plan',return_value=(
                    {'test_root':'holdout','plan_sha256':'test'},{'evidence_sha256':'test'})):
                with self.assertRaisesRegex(ValueError,'changed'):validate_processed(root,'unused')

    def project(self,root):
        for name in SOURCE:
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('fixed source')
        (root/'data/raw/NA1_1').mkdir(parents=True)
        d={'config':read_json('configs/pilot.json'),'synthetic':False,'rows':[]}
        d['dataset_sha256']=fingerprint(d)
        write_json(root/'dataset.json',d)
        write_json(root/REVIEW,{'dataset_sha256':d['dataset_sha256']})
        write_json(root/SEEDS,[{'puuid':'test'}])
        artifact=root/'run/model_00.joblib';artifact.parent.mkdir();artifact.write_bytes(b'fixture')
        p={'synthetic':False,'selected_id':'model_00','dataset_sha256':d['dataset_sha256'],
           'split_sha256':'test-split','models':[{'id':'model_00','artifact_sha256':file_sha256(artifact)}]}
        p['protocol_sha256']=fingerprint(p)
        write_json(root/'run/protocol.json',p)
        write_json(root/'data/manifests/split.json',{'split_sha256':'test-split'})
        write_json(root/'configs/active-review.json',{'dataset':'dataset.json','run':'run'})

    def test_plan_rejects_changed_artifacts_and_collection_before_window_closes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.project(root);plan=root/'plan.json'
            freeze(root,plan,'2030-01-01T00:00:00Z','2030-01-03T00:00:00Z',now=0)
            with self.assertRaisesRegex(ValueError,'not closed'):collect_holdout(root,plan,now=0)
            self.assertFalse((root/'data/holdout-december-v1').exists())
            (root/SOURCE[0]).write_text('changed source')
            with self.assertRaisesRegex(ValueError,'Frozen input changed'):verify(root,plan)

    def test_protocol_cannot_be_frozen_retroactively_or_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.project(root);plan=root/'plan.json'
            with self.assertRaisesRegex(ValueError,'future'):freeze(root,plan,'2000-01-01T00:00:00Z','2000-01-03T00:00:00Z')
            freeze(root,plan,'2030-01-01T00:00:00Z','2030-01-03T00:00:00Z',now=0)
            with self.assertRaisesRegex(ValueError,'exists'):freeze(root,plan,'2030-01-01T00:00:00Z','2030-01-03T00:00:00Z',now=0)


if __name__=='__main__':unittest.main()
