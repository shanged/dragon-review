import copy
from pathlib import Path
import tempfile
import unittest

from dragon_control.annotation import Rules,DataQualityError,annotate
from dragon_control.dataset import build,freeze_development_splits,freeze_splits
from dragon_control.fixtures import match_fixture,write_smoke_fixtures
from dragon_control.io import read_json,write_json
from dragon_control.audit import prepare_review
from dragon_control.modeling import verify_inputs,evaluate
from dragon_control.riot import sample_seeds,collect

ROOT=Path(__file__).resolve().parents[1]
CONFIG=read_json(ROOT/"configs/pilot.json")


def temporary():
    root=ROOT/"data/_test_tmp"
    root.mkdir(parents=True,exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


class DevelopmentTests(unittest.TestCase):
    def test_quarantined_match_never_leaves_training_rows(self):
        with temporary() as directory:
            root=Path(directory)
            write_smoke_fixtures(root,count=2)
            config=copy.deepcopy(CONFIG)
            config['quarantined_matches']={'NA1_1':'unresolved audit evidence'}
            build(config,root,root/'dataset.json',synthetic=True)
            dataset=read_json(root/'dataset.json')
            self.assertTrue(all(r['match_id']=='NA1_2' for r in dataset['rows']))
            self.assertEqual(dataset['excluded_matches'][0]['reason'],'Quarantined: unresolved audit evidence')

    def test_expansion_cannot_be_released_as_final_test(self):
        dataset={'synthetic':False,'config':{'data_role':'development_expansion'}}
        with self.assertRaisesRegex(DataQualityError,'development-only'):
            freeze_splits(dataset,'unused-expansion-split.json')
        with self.assertRaisesRegex(DataQualityError,'untouched final'):
            evaluate(dataset,{},'unused-expansion-run')

    def test_annotation_review_honors_declared_date_window(self):
        config=copy.deepcopy(CONFIG)
        config['rules']['allowed_patch_prefixes']=['16.22']
        match,timeline=match_fixture()
        match['_synthetic']=False
        start=match['info']['gameStartTimestamp']/1000
        config.update(start_time=start,end_time=start+1)
        with temporary() as directory:
            root=Path(directory)
            write_json(root/'raw/NA1_1/match.json',match)
            write_json(root/'raw/NA1_1/timeline.json',timeline)
            # Out-of-window record intentionally lacks a timeline: never inspect it.
            old=copy.deepcopy(match);old['metadata']['matchId']='NA1_2'
            old['info']['gameStartTimestamp']-=1000
            write_json(root/'raw/NA1_2/match.json',old)
            result=prepare_review(config,root,root/'review')
            self.assertEqual(result['matches_in_scope'],1)
            self.assertEqual(result['rejected_matches'],0)
            self.assertEqual(result['outside_patch_or_date_scope'],1)

    def test_review_mode_cannot_silently_approve_rules(self):
        config=copy.deepcopy(CONFIG["rules"])
        config["allowed_patch_prefixes"]=["16.22"]
        rules=Rules(**config)
        match,timeline=match_fixture()
        rows=annotate(match,timeline,rules,review_only=True)
        self.assertTrue(all(r["review_only"] for r in rows))
        self.assertFalse(rules.verified)
        with self.assertRaises(DataQualityError): annotate(match,timeline,rules)

    def test_development_cohorts_have_no_final_test_and_cannot_be_released(self):
        with temporary() as directory:
            root=Path(directory)
            write_smoke_fixtures(root,count=12)
            build(CONFIG,root,root/"dataset.json",synthetic=True)
            dataset=read_json(root/"dataset.json")
            split=freeze_development_splits(dataset,root/"split.json")
            rows=verify_inputs(dataset,split,synthetic=True)
            self.assertEqual(set(rows),{"train","validation"})
            with self.assertRaisesRegex(DataQualityError,"no final test"):
                evaluate(dataset,split,root/"no-run",synthetic=True)
            self.assertFalse((root/"no-run").exists())
            dataset["synthetic"]=False
            dataset["config"]["data_role"]="pilot_development"
            with self.assertRaisesRegex(DataQualityError,"development-only"):
                freeze_splits(dataset,root/"not-final.json")

    def test_date_window_enforced_when_building_cached_data(self):
        with temporary() as directory:
            root=Path(directory)
            write_smoke_fixtures(root,count=2)
            config=copy.deepcopy(CONFIG); config["start_time"]=2000000000
            with self.assertRaisesRegex(DataQualityError,"No usable rows"):
                build(config,root,root/"audit.json",synthetic=True)
            self.assertEqual(read_json(root/"audit.json")["summary"]["outside_collection_window"],2)

    def test_activity_screening_records_window_and_skips_inactive_accounts(self):
        class Fake:
            def get(self,path,*args,**kwargs):
                tier=path.split("/")[-2]
                return [{"puuid":f"{tier}_{i}","queueType":"RANKED_SOLO_5x5"} for i in range(5)]
            def history(self,puuid,**kwargs):
                self.asserted_window=kwargs["start_time"]
                return [] if puuid.endswith("_0") else ["NA1_1","NA1_2","NA1_3"]
        config=copy.deepcopy(CONFIG)
        config["seed_sampling"].update(activity_start_time=1793740000,max_activity_checks_per_tier=5)
        with temporary() as directory:
            path=Path(directory)/"seeds.json"
            sample_seeds(config,path,client=Fake())
            seeds=read_json(path)
            self.assertEqual(len(seeds),18)
            self.assertTrue(all(not s["puuid"].endswith("_0") for s in seeds))
            self.assertTrue(all(s["activity_start_time"]==1793740000 for s in seeds))

    def test_collection_rejects_old_match_even_if_history_filter_is_ignored(self):
        class Fake:
            def resolve(self,*args): return "fake"
            def history(self,*args,**kwargs): return ["NA1_1"]
            def get(self,path):
                if path.endswith("timeline"): raise AssertionError("Do not download excluded timeline")
                return match_fixture()[0]
        config=copy.deepcopy(CONFIG); config["start_time"]=2000000000
        with temporary() as directory:
            result=collect(config,[{"puuid":"fake"}],directory,client=Fake())
            self.assertEqual(result["completed"],0)
            self.assertEqual(result["excluded"],1)
