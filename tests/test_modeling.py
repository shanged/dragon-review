import copy
import contextlib
import io
import importlib.util
from pathlib import Path
import tempfile
import unittest

from dragon_control.annotation import DataQualityError
from dragon_control.dataset import build, freeze_splits
from dragon_control.fixtures import write_smoke_fixtures
from dragon_control.io import read_json
from dragon_control.riot import sample_seeds, RiotError


ROOT=Path(__file__).resolve().parents[1]


class SamplerTests(unittest.TestCase):
    def test_rank_sampling_is_frozen_distinct_and_uses_platform_routing(self):
        class Fake:
            def get(self,path,params,*,host):
                assert host=="na1"
                tier=path.split("/")[-2]
                return [{"puuid":f"{tier}_{i}","queueType":"RANKED_SOLO_5x5"} for i in range(5)]
        base=ROOT/"data/_test_tmp"
        base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            output=Path(directory)/"seeds.json"
            result=sample_seeds(read_json(ROOT/"configs/pilot.json"),output,client=Fake())
            self.assertEqual(result["sampled_accounts"],18)
            records=read_json(output)
            self.assertEqual(len({r["puuid"] for r in records}),18)
            self.assertEqual(len({r["seed_current_tier"] for r in records}),6)
            with self.assertRaisesRegex(ValueError,"already exists"):
                sample_seeds(read_json(ROOT/"configs/pilot.json"),output,client=Fake())

    def test_missing_puuid_schema_fails_explicitly(self):
        class Fake:
            def get(self,*args,**kwargs): return [{"summonerId":"obsolete"}]
        with self.assertRaisesRegex(RiotError,"PUUID"):
            sample_seeds(read_json(ROOT/"configs/pilot.json"),ROOT/"data/nonexistent-seeds-test.json",client=Fake())


@unittest.skipUnless(importlib.util.find_spec("sklearn"),"ML dependencies not installed; run under project .venv")
class ModelingTests(unittest.TestCase):
    def test_full_workflow_custom_feature_removal_and_test_release(self):
        from dragon_control.modeling import train,evaluate,predict_features
        from dragon_control.reporting import report
        base=ROOT/"data/_test_tmp"
        base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            root=Path(directory)
            write_smoke_fixtures(root,count=15)
            build(read_json(ROOT/"configs/pilot.json"),root,root/"data.json",synthetic=True)
            dataset=read_json(root/"data.json")
            splits=freeze_splits(dataset,root/"split.json")
            experiment={"seed":441,"feature_sets":{"economy_only":{"groups":["economy"],"exclude_columns":["relative_gold_diff"]}},
                        "knn":{"n_neighbors":[3],"weights":["uniform"]},
                        "logistic":{"C":[1.0],"class_weight":[None]},
                        "forest":{"n_estimators":[5],"max_depth":[3],"min_samples_leaf":[2],"class_weight":[None]}}
            train(dataset,splits,experiment,root/"run",synthetic=True)
            protocol=read_json(root/"run/protocol.json")
            self.assertTrue(all("relative_gold_diff" not in m["features"] for m in protocol["models"]))
            self.assertFalse((root/"run/test_results.json").exists())
            with self.assertRaisesRegex(DataQualityError,"provenance"):
                evaluate(dataset,splits,root/"run",synthetic=False,replicates=100)
            self.assertFalse((root/"run/TEST_RELEASED.json").exists())
            evaluate(dataset,splits,root/"run",synthetic=True,replicates=100)
            with self.assertRaises(FileExistsError):
                evaluate(dataset,splits,root/"run",synthetic=True,replicates=100)
            report(dataset,splits,root/"run")
            self.assertIn("SYNTHETIC SOFTWARE CHECK",(root/"run/analysis.md").read_text())
            result=predict_features(root/"run",[dataset["rows"][0]["features"]])[0]
            with self.assertRaisesRegex(DataQualityError,"not in the saved run"):
                predict_features(root/"run",[dataset["rows"][0]["features"]],model_id="unknown")
            self.assertAlmostEqual(sum(result["probabilities"].values()),1)
            self.assertEqual(list(result["probabilities"]),["blue","red","neither"])
            notebook=read_json(ROOT/"tests/fixtures/review_notebook.ipynb")
            scope={}
            captured=io.StringIO()
            with contextlib.redirect_stdout(captured):
                for cell in notebook["cells"]:
                    if cell["cell_type"] != "code":
                        continue
                    exec(compile("".join(cell["source"]),f"notebook:{cell['id']}","exec"),scope)
                    if cell["id"] == "parameters":
                        scope.update(DATASET_PATH=root/"data.json",RUN_PATH=root/"run",RAW_DATA_ROOT=root,ALLOW_SYNTHETIC=True)
            self.assertIn("Actual outcome hidden",captured.getvalue())
            self.assertNotIn("Actual within 120 seconds:",captured.getvalue())
            scope["REVEAL_OUTCOMES"]=True
            reveal=next(c for c in notebook["cells"] if c["id"]=="predict")
            with contextlib.redirect_stdout(captured):
                exec("".join(reveal["source"]),scope)
            self.assertIn("Actual within 120 seconds:",captured.getvalue())
            with self.assertRaises(ValueError):
                train(dataset,splits,experiment,root/"run",synthetic=True)

    def test_probability_metrics_respect_explicit_blue_red_neither_order(self):
        import numpy as np
        from dragon_control.modeling import metrics,paired_bootstrap
        score=metrics(["blue","red","neither"],["blue","red","neither"],np.array([[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]]))
        self.assertAlmostEqual(score["log_loss"],-np.log(.8))
        self.assertEqual(score["balanced_accuracy"],1)
        rows=[{"match_id":str(i),"label":c} for i,c in enumerate(["blue","red","neither"])]
        bootstrap=paired_bootstrap(rows,["blue","red","neither"],["blue","blue","blue"],replicates=100)
        self.assertGreater(bootstrap["missing_class_replicates"],0)
        self.assertEqual(bootstrap["interpretation"],"exploratory/inconclusive")


if __name__=="__main__":
    unittest.main()
