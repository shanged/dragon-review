import unittest
import numpy as np
from dragon_control.lab_analysis import score_confusions,bootstrap_confusions,components


class LabAnalysisTests(unittest.TestCase):
    def test_scores_distinguish_balanced_accuracy_and_ordinary_accuracy(self):
        cm=np.array([[9,1,0],[1,1,0],[0,0,1]])
        score=score_confusions(cm)
        self.assertAlmostEqual(score['balanced_accuracy'],(.9+.5+1)/3)
        self.assertAlmostEqual(score['accuracy'],11/13)

    def test_paired_cluster_draws_preserve_identical_model_differences(self):
        groups=np.array([[np.eye(3),np.eye(3)],[np.ones((3,3)),np.ones((3,3))]])
        result,invalid=bootstrap_confusions(groups,replicates=200)
        self.assertEqual(invalid,0)
        self.assertTrue(np.all(result['balanced_accuracy'][:,0]-result['balanced_accuracy'][:,1]==0))
        repeated,_=bootstrap_confusions(groups,replicates=200)
        self.assertTrue(np.array_equal(result['balanced_accuracy'],repeated['balanced_accuracy']))

    def test_player_components_include_transitive_dependence(self):
        result=components(['a','b','c','d'],{'a':{'x'},'b':{'x','y'},'c':{'y'},'d':{'z'}})
        self.assertEqual(sorted(sorted(g) for g in result),[['a','b','c'],['d']])
