from pathlib import Path
import tempfile
import unittest

from dragon_control.io import write_json,file_sha256,fingerprint
from dragon_control.review import saved_final_results


class ViewerResultsTests(unittest.TestCase):
    def fixture(self,root):
        protocol={'selected_id':'model_04'}
        write_json(root/'run/protocol.json',protocol)
        plan={'active_at_freeze':{'run':'run'},'selected_id':'model_04',
              'bindings':{'run/protocol.json':file_sha256(root/'run/protocol.json')},'test_root':'holdout'}
        plan['plan_sha256']=fingerprint(plan)
        write_json(root/'configs/final-evaluation-v2.json',plan)
        result={'plan_sha256':plan['plan_sha256'],'scope':'prospective_final_test','models_refitted':False,
                'selected_id':'model_04','metrics':{'model_04':{'n':1,'balanced_accuracy':.7}},
                'predictions':[{'model':'model_04','match_id':'NA1_fixture'}]}
        write_json(root/'holdout/test-results-v1.json',result)
        write_json(root/'holdout/TEST_RELEASED.json',{'plan_sha256':plan['plan_sha256']})
        return protocol,result

    def test_only_links_released_scores_to_the_bound_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);protocol,result=self.fixture(root)
            linked=saved_final_results(root,root/'run',protocol)
            self.assertEqual(linked['matches'],1)
            self.assertEqual(linked['metrics']['model_04']['balanced_accuracy'],.7)
            self.assertEqual(saved_final_results(root,root/'different-run',protocol),{})
            write_json(root/'run/protocol.json',{'selected_id':'model_04','changed':True})
            self.assertEqual(saved_final_results(root,root/'run',protocol),{})

    def test_refuses_wrong_release_or_incomplete_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);protocol,result=self.fixture(root)
            result['metrics']['model_04']['n']=2
            write_json(root/'holdout/test-results-v1.json',result)
            self.assertEqual(saved_final_results(root,root/'run',protocol),{})
            result['metrics']['model_04']['n']=1;result['plan_sha256']='different'
            write_json(root/'holdout/test-results-v1.json',result)
            self.assertEqual(saved_final_results(root,root/'run',protocol),{})
