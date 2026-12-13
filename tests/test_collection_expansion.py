import copy
from pathlib import Path
import tempfile
import unittest

from dragon_control.io import read_json, write_json
from dragon_control.riot import CollectionBudget, StorageLimit, collect, sample_seeds
from dragon_control.fixtures import match_fixture

ROOT = Path(__file__).resolve().parents[1]


class ExpansionTests(unittest.TestCase):
    def test_budget_counts_existing_data_and_preserves_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'existing').write_bytes(b'x'*800)
            budget = CollectionBudget(root, 1000)
            with self.assertRaises(StorageLimit):
                budget.write(root/'large.json', {'x':'y'*200})
            self.assertFalse((root/'large.json').exists())
            budget.write(root/'small.json', {'x':1})
            budget.write(root/'small.json', {'x':'must not replace'})
            self.assertEqual(read_json(root/'small.json'), {'x':1})

    def test_elite_endpoints_and_provenance(self):
        class Fake:
            def get(self, path, **kwargs):
                self.path = path
                return {'entries':[{'puuid':'test-elite'}]}
        c = read_json(ROOT/'configs/pilot.json')
        c['seed_sampling'].update(tiers=['CHALLENGER'],per_tier=1)
        client = Fake()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'seeds.json'
            sample_seeds(c,p,client=client)
            self.assertIn('/challengerleagues/by-queue/',client.path)
            seed=read_json(p)[0]
            self.assertEqual(seed['seed_current_tier'],'CHALLENGER')
            self.assertIsNone(seed['seed_current_division'])

    def test_collection_stops_before_oversized_timeline_and_resumes(self):
        class Fake:
            def history(self,*args,**kwargs): return ['NA1_1']
            def get(self,path):
                match,timeline=match_fixture()
                if path.endswith('timeline'):
                    timeline['padding']='x'*20000
                    return timeline
                return match
        c=copy.deepcopy(read_json(ROOT/'configs/pilot.json'))
        c['max_data_bytes']=15000
        with tempfile.TemporaryDirectory() as tmp:
            r=collect(c,[{'puuid':'test','seed_current_tier':'IRON'}],tmp,client=Fake())
            self.assertEqual(r['stop_reason'],'storage_budget_reached')
            self.assertEqual(r['completed'],0)
            self.assertFalse((Path(tmp)/'raw/NA1_1/timeline.json').exists())
            c['max_data_bytes']=1000000
            r=collect(c,[{'puuid':'test','seed_current_tier':'IRON'}],tmp,client=Fake())
            self.assertEqual(r['completed'],1)
            self.assertIn('IRON',(Path(tmp)/'manifests/collection.jsonl').read_text())


if __name__ == '__main__':
    unittest.main()
