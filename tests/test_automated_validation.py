import copy
import tempfile
from pathlib import Path
import unittest

from dragon_control.annotation import Rules, annotate
from dragon_control.features import extract_features
from dragon_control.fixtures import match_fixture
from dragon_control.io import fingerprint, file_sha256, read_json, write_json
from dragon_control.automated_validation import check_match, verify_evidence
import dragon_control.automated_validation as validator


class AutomatedValidationTests(unittest.TestCase):
    def setUp(self):
        self.match,self.timeline=match_fixture()
        self.rules=read_json('configs/pilot.json')['rules']
        self.audits=annotate(self.match,self.timeline,Rules(**self.rules),synthetic=True)
        self.rows=[]
        for a in self.audits:
            if a['eligible']:
                self.rows.append({**a,'source_sha256':fingerprint({'match':self.match,'timeline':self.timeline}),
                    **extract_features(self.match,self.timeline,spawn_ms=a['spawn_ms'],spawn_index=a['spawn_index'],
                       rules=Rules(**self.rules),groups=['economy','context','positioning','availability','jungler'])})

    def test_independent_checker_accepts_consistent_fixture_and_rejects_wrong_label(self):
        self.assertEqual(check_match(self.match,self.timeline,self.audits,self.rows,self.rules),[])
        self.rows[0]['label']='neither'
        errors=check_match(self.match,self.timeline,self.audits,self.rows,self.rules)
        self.assertTrue(any(e['reason']=='model label mismatch' for e in errors))

    def test_checker_detects_post_spawn_snapshot_and_wrong_gold(self):
        self.rows[0]['snapshot_ms']+=60000
        self.rows[0]['features']['blue_gold']+=1000
        reasons={e['reason'] for e in check_match(self.match,self.timeline,self.audits,self.rows,self.rules)}
        self.assertIn('snapshot timing mismatch',reasons)
        self.assertIn('team gold mismatch',reasons)

    def test_evidence_never_claims_human_review_and_failure_cannot_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);write_json(root/'dataset.json',{'test_only':True})
            report={'passed':True,'errors':[],'dataset_sha256':'test-dataset',
                    'dataset_path':'dataset.json','dataset_file_sha256':file_sha256(root/'dataset.json'),
                    'audit_source_sha256':file_sha256(Path(validator.__file__)),
                    'validation_mode':'automated_raw_event_crosscheck','limitations':['Not replay verification.']}
            report['evidence_sha256']=fingerprint(report);write_json(root/'audit.json',report)
            result=verify_evidence(root,'audit.json','test-dataset')
            self.assertTrue(result['ready_for_final_evaluation'])
            self.assertFalse(result['human_review_completed'])
            report.pop('evidence_sha256');report['errors']=['unresolved'];report['evidence_sha256']=fingerprint(report)
            write_json(root/'audit.json',report)
            with self.assertRaisesRegex(ValueError,'unresolved'):verify_evidence(root,'audit.json','test-dataset')
