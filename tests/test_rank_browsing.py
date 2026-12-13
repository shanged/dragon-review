import tempfile
from pathlib import Path
import unittest

from dragon_control.io import append_jsonl,write_json,fingerprint
from dragon_control.rank_browsing import browse_matches,load_seed_tiers


class RankBrowsingTests(unittest.TestCase):
    def test_rank_filters_and_unknowns_last_in_both_sort_directions(self):
        ids=['unknown','bronze','diamond','mixed'];times={m:i for i,m in enumerate(ids)}
        ranks={'unknown':(),'bronze':('BRONZE',),'diamond':('DIAMOND',),'mixed':('GOLD','PLATINUM')}
        self.assertEqual(browse_matches(ids,times,ranks,tier='Platinum'),['mixed'])
        self.assertEqual(browse_matches(ids,times,ranks,tier='Iron'),[])
        self.assertEqual(browse_matches(ids,times,ranks,tier='Unknown'),['unknown'])
        self.assertEqual(browse_matches(ids,times,ranks,sort='Seed rank: low to high'),['bronze','mixed','diamond','unknown'])
        self.assertEqual(browse_matches(ids,times,ranks,sort='Seed rank: high to low'),['diamond','mixed','bronze','unknown'])

    def test_date_order_and_rank_ties_are_deterministic(self):
        ids=['a','b','c'];starts={'a':1,'b':3,'c':2};ranks={m:('GOLD',) for m in ids}
        self.assertEqual(browse_matches(ids,starts,ranks),['b','c','a'])
        self.assertEqual(browse_matches(ids,starts,ranks,sort='Oldest first'),['a','c','b'])
        self.assertEqual(browse_matches(ids,starts,ranks,sort='Seed rank: high to low'),['b','c','a'])

    def test_metadata_is_scoped_to_review_games_and_successful_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'data/manifests/collection.jsonl'
            write_json(root/'seeds.local.json',[{'puuid':'private-seed','seed_current_tier':'BRONZE'}])
            append_jsonl(path,{'match_id':'a','status':'downloaded','source_seed_current_tiers':['DIAMOND'],
                              'source_seed_hashes':[fingerprint('private-seed')[:16]]})
            append_jsonl(path,{'match_id':'b','status':'failed','source_seed_current_tiers':['CHALLENGER']})
            append_jsonl(path,{'match_id':'holdout','status':'downloaded','source_seed_current_tiers':['MASTER']})
            append_jsonl(path,{'match_id':'c','status':'cached','source_seed_hashes':[fingerprint('private-seed')[:16]]})
            with path.open('a') as f:f.write('{interrupted')
            result=load_seed_tiers(root,['a','b','c'])
            self.assertEqual(result,{'a':('DIAMOND',),'b':(),'c':('BRONZE',)})
