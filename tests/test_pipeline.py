import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from urllib.error import HTTPError, URLError

from dragon_control.annotation import DataQualityError, Rules, annotate, credited_team
from dragon_control.dataset import build, freeze_splits
from dragon_control.features import extract_features
from dragon_control.fixtures import match_fixture, write_smoke_fixtures
from dragon_control.io import fingerprint, read_json, write_json
from dragon_control.riot import AuthenticationError, RiotClient, RiotError, collect, match_id_checked


CONFIG = read_json(Path(__file__).resolve().parents[1]/"configs/pilot.json")
RULES = Rules(**CONFIG["rules"])


def temporary_directory():
    # Keep test creation/cleanup inside the verified workspace on sandboxed Windows.
    root = Path(__file__).resolve().parents[1]/"data"/"_test_tmp"
    root.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(dir=root)


def feature_row(match, timeline, spawn=300000, groups=None):
    return extract_features(match, timeline, spawn_ms=spawn, spawn_index=1, rules=RULES,
                            groups=groups or CONFIG["feature_groups"])


class AnnotationTests(unittest.TestCase):
    def test_fixture_expected_outcomes(self):
        match, timeline = match_fixture()
        rows = annotate(match, timeline, RULES, synthetic=True)
        self.assertEqual([r["label"] for r in rows], ["blue", "red", "neither", "neither"])
        self.assertEqual([r["spawn_ms"] for r in rows], [300000, 660000, 1020000, 1500000])

    def test_inclusive_horizon_and_just_outside(self):
        for delta, expected in ((0, "blue"), (1, "neither")):
            match, timeline = match_fixture(kills=[(420000+delta, 100)])
            rows = annotate(match, timeline, RULES, synthetic=True)
            self.assertEqual(rows[0]["label"], expected)

    def test_untaken_dragon_is_one_opportunity(self):
        match, timeline = match_fixture(kills=[])
        rows = annotate(match, timeline, RULES, synthetic=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label"], "neither")

    def test_full_horizon_even_if_kill_seen(self):
        match, timeline = match_fixture(kills=[(310000, 100)], duration_ms=400000)
        rows = annotate(match, timeline, RULES, synthetic=True)
        self.assertFalse(rows[0]["eligible"])
        self.assertIsNone(rows[0]["label"])

    def test_truncated_timeline_is_not_negative_label(self):
        match, timeline = match_fixture(kills=[])
        timeline["info"]["frames"] = timeline["info"]["frames"][:7]
        self.assertIsNone(annotate(match, timeline, RULES, synthetic=True)[0]["label"])

    def test_stop_after_soul(self):
        match, timeline = match_fixture(kills=[(350000,100),(700000,100),(1050000,100),(1400000,100)])
        rows = annotate(match, timeline, RULES, synthetic=True)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[-1]["label"], "blue")

    def test_early_elder_rejected(self):
        match, timeline = match_fixture()
        next(e for f in timeline["info"]["frames"] for e in f["events"])["monsterSubType"] = "ELDER_DRAGON"
        with self.assertRaisesRegex(DataQualityError, "Elder"):
            annotate(match, timeline, RULES, synthetic=True)

    def test_valid_elder_after_soul_not_an_example(self):
        match, timeline = match_fixture(kills=[(350000,100),(700000,100),(1050000,100),(1400000,100)], duration_ms=2100000)
        timeline["info"]["frames"][-1]["events"].append({"timestamp": 2000000, "type": "ELITE_MONSTER_KILL", "monsterType": "DRAGON", "monsterSubType": "ELDER_DRAGON", "killerTeamId": 200, "killerId": 6})
        self.assertEqual(len(annotate(match, timeline, RULES, synthetic=True)), 4)

    def test_unknown_team_and_disagreement_fail(self):
        for event in ({"killerId":0}, {"killerTeamId":200,"killerId":1}):
            with self.assertRaises(DataQualityError):
                credited_team(event, {1:100})

    def test_impossible_respawn_and_duplicate_kills_rejected(self):
        for kills in ([(350000,100),(400000,200)], [(350000,100),(350000,100)]):
            match, timeline = match_fixture(kills=kills)
            with self.assertRaises(DataQualityError):
                annotate(match, timeline, RULES, synthetic=True)

    def test_real_build_requires_verified_patch(self):
        match, timeline = match_fixture()
        with self.assertRaisesRegex(DataQualityError, "verification"):
            annotate(match, timeline, RULES)
        config = copy.deepcopy(CONFIG["rules"])
        config.update(verified=True, allowed_patch_prefixes=["16.22"], verification_note="test only")
        self.assertTrue(annotate(match, timeline, Rules(**config)))
        match["info"]["gameVersion"] = "16.23.1.1"
        with self.assertRaises(DataQualityError):
            annotate(match, timeline, Rules(**config))


class FeatureTests(unittest.TestCase):
    def test_all_future_state_and_final_totals_cannot_change_features(self):
        match, timeline = match_fixture()
        before = feature_row(match, timeline, spawn=330000)
        for participant in match["info"]["participants"]:
            participant.update(win=False,totalGold=999999,kills=999)
        for frame in timeline["info"]["frames"]:
            if frame["timestamp"] > 330000:
                for player in frame["participantFrames"].values():
                    player.update(totalGold=999999,xp=99999,position={"x":0,"y":0})
            for event in frame["events"]:
                if event["timestamp"] > 330000:
                    event.update(killerTeamId=200,killerId=6)
        self.assertEqual(before, feature_row(match, timeline, spawn=330000))
        self.assertEqual(before["snapshot_ms"],300000)
        self.assertEqual(before["snapshot_age_ms"],30000)

    def test_features_can_drop_group_without_changing_other_values(self):
        match, timeline = match_fixture()
        all_features = feature_row(match,timeline)["features"]
        economy_only = feature_row(match,timeline,groups=["economy"])["features"]
        self.assertLess(len(economy_only),len(all_features))
        self.assertEqual(economy_only,{k:all_features[k] for k in economy_only})

    def test_unavailable_health_only_blocks_availability_group(self):
        match,timeline=match_fixture()
        for frame in timeline["info"]["frames"]:
            for player in frame["participantFrames"].values():
                player.pop("championStats")
        self.assertIn("gold_diff",feature_row(match,timeline,groups=["economy"])["features"])
        with self.assertRaises(DataQualityError):
            feature_row(match,timeline)

    def test_stale_frame_missing_players_and_nonfinite_fail(self):
        for mode in ("stale", "players", "nan"):
            match,timeline=match_fixture()
            frame=timeline["info"]["frames"][5]
            if mode == "stale":
                timeline["info"]["frames"] = [f for f in timeline["info"]["frames"] if not 240000 <= f["timestamp"] <= 300000]
            elif mode == "players":
                frame["participantFrames"].pop("1")
            else:
                frame["participantFrames"]["1"]["xp"]=float("nan")
            with self.assertRaises(DataQualityError):
                feature_row(match,timeline)

    def test_event_at_spawn_excluded_and_turret_team_is_defender(self):
        match,timeline=match_fixture()
        timeline["info"]["frames"][5]["events"].extend([
            {"timestamp":299999,"type":"BUILDING_KILL","buildingType":"TOWER_BUILDING","teamId":100},
            {"timestamp":300000,"type":"CHAMPION_KILL","killerId":1}])
        features=feature_row(match,timeline)["features"]
        self.assertEqual(features["red_prior_towers"],1)
        self.assertEqual(features["blue_prior_kills"],0)


class DatasetTests(unittest.TestCase):
    def test_build_split_and_freeze(self):
        with temporary_directory() as directory:
            root=Path(directory)
            write_smoke_fixtures(root,count=12)
            summary=build(CONFIG,root,root/"dataset.json",synthetic=True)
            self.assertEqual(summary["usable_matches"],12)
            dataset=read_json(root/"dataset.json")
            with self.assertRaisesRegex(ValueError,"already exists"):
                build(CONFIG,root,root/"dataset.json",synthetic=True)
            splits=freeze_splits(dataset,root/"splits.json")
            from dragon_control.modeling import verify_inputs
            rows=verify_inputs(dataset,splits,synthetic=True)
            self.assertEqual(sum(len(r) for r in rows.values()),len(dataset["rows"]))
            with self.assertRaises(ValueError):
                freeze_splits(dataset,root/"splits.json")
            dataset["rows"][0]["label"]="red"
            with self.assertRaisesRegex(DataQualityError,"content changed"):
                verify_inputs(dataset,splits,synthetic=True)

    def test_overlapping_or_reordered_split_rejected(self):
        with temporary_directory() as directory:
            root=Path(directory)
            write_smoke_fixtures(root,count=10)
            build(CONFIG,root,root/"data.json",synthetic=True)
            dataset=read_json(root/"data.json")
            splits=freeze_splits(dataset,root/"split.json")
            from dragon_control.modeling import verify_inputs
            splits["cohorts"]["test"].append(splits["cohorts"]["train"][0])
            with self.assertRaisesRegex(DataQualityError,"overlap"):
                verify_inputs(dataset,splits,synthetic=True)

    def test_equal_timestamps_cannot_cross_split_boundary(self):
        with temporary_directory() as directory:
            root=Path(directory)
            write_smoke_fixtures(root,count=10)
            build(CONFIG,root,root/"data.json",synthetic=True)
            dataset=read_json(root/"data.json")
            for row in dataset["rows"]:
                row["game_start_ms"]=100
            with self.assertRaisesRegex(DataQualityError,"Too few"):
                freeze_splits(dataset,root/"split.json")

    def test_corrupt_match_logged_and_no_rows_accepted(self):
        with temporary_directory() as directory:
            root=Path(directory)
            write_smoke_fixtures(root,count=2)
            path=root/"raw/NA1_1/timeline.json"
            path.write_text("{truncated",encoding="utf-8")
            summary=build(CONFIG,root,root/"data.json",synthetic=True)
            self.assertEqual(summary["excluded_matches"],1)
            self.assertTrue(all(r["match_id"]=="NA1_2" for r in read_json(root/"data.json")["rows"]))


class RiotTests(unittest.TestCase):
    def fake_client(self,responses):
        now=[0.0]
        sleeps=[]
        calls=[]
        def sleep(seconds):
            sleeps.append(seconds)
            now[0]+=seconds
        def opener(request,timeout):
            calls.append((request,now[0]))
            response=responses.pop(0)
            if isinstance(response,Exception):
                raise response
            return io.BytesIO(json.dumps(response).encode())
        client=RiotClient(key="TEST_KEY_NEVER_NETWORKED",opener=opener,sleep=sleep,clock=lambda:now[0])
        return client,sleeps,calls

    def test_retry_after_and_pacing(self):
        error=HTTPError("test",429,"limit",{"Retry-After":"3"},None)
        client,sleeps,calls=self.fake_client([error,{"ok":True}])
        self.assertEqual(client.get("/lol/match/v5/test"),{"ok":True})
        self.assertIn(3,sleeps)
        self.assertGreaterEqual(calls[1][1]-calls[0][1],3)
        self.assertEqual(calls[0][0].get_header("User-agent"), "CS441-DragonControl-Research/0.1")
        self.assertEqual(calls[0][0].get_header("Accept"), "application/json")

    def test_long_rate_limit_stops_and_does_not_retry_early(self):
        client,_,calls=self.fake_client([HTTPError("test",429,"limit",{"Retry-After":"121"},None)])
        with self.assertRaisesRegex(RiotError,"121 seconds"):
            client.get("/lol/match/v5/test")
        self.assertEqual(len(calls),1)

    def test_auth_fail_not_retried_or_exposed(self):
        client,_,calls=self.fake_client([HTTPError("test",403,"secret_response",{},None)])
        with self.assertRaises(AuthenticationError) as caught:
            client.get("/lol/match/v5/test")
        self.assertNotIn("secret_response",str(caught.exception))
        self.assertEqual(len(calls),1)

    def test_network_retries_bounded(self):
        client,_,calls=self.fake_client([URLError("dns")]*5)
        with self.assertRaisesRegex(RiotError,"bounded retries"):
            client.get("/lol/match/v5/test")
        self.assertEqual(len(calls),5)

    def test_non_json_access_denial_is_not_misreported_as_bad_key(self):
        client,_,calls=self.fake_client([HTTPError("test",403,"denied",{"Content-Type":"text/plain; charset=UTF-8"},None)])
        with self.assertRaises(RiotError) as caught:
            client.get("/lol/match/v5/test")
        self.assertNotIsInstance(caught.exception, AuthenticationError)
        self.assertIn("before replacing the key",str(caught.exception))
        self.assertEqual(len(calls),1)

    def test_path_traversal_rejected(self):
        for mid in ("../x","EUW1_123","NA1_12/abc"):
            with self.assertRaises(ValueError):
                match_id_checked(mid)

    def test_cache_resume_and_deduplication(self):
        class Fake:
            def __init__(self): self.raw_calls=0
            def resolve(self,*args): return "private-puuid"
            def history(self,*args,**kwargs): return ["NA1_1","NA1_1"]
            def get(self,path):
                self.raw_calls+=1
                match,timeline=match_fixture()
                return timeline if path.endswith("timeline") else match
        with temporary_directory() as directory:
            client=Fake()
            seeds=[{"game_name":"one","tag_line":"NA1"},{"game_name":"two","tag_line":"NA1"}]
            first=collect(CONFIG,seeds,directory,client=client)
            second=collect(CONFIG,seeds,directory,client=client)
            self.assertEqual(first["downloaded"],1)
            self.assertEqual(second["cached"],1)
            self.assertEqual(client.raw_calls,2)
            self.assertNotIn("private-puuid",(Path(directory)/"manifests/collection.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
