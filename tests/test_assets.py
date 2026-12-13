from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from dragon_control.assets import download_assets
from dragon_control.io import read_json,write_json


class AssetCoverageTests(unittest.TestCase):
    def test_complete_patch_roster_does_not_require_pilot_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);folder=root/'assets/riot/1.2.3'
            write_json(folder/'champion.json',{'data':{
                'One':{'key':'1','image':{'full':'One.png'}},
                'Two':{'key':'2','image':{'full':'Two.png'}}}})
            calls=[]
            class Response:
                def __enter__(self):return self
                def __exit__(self,*args):pass
                def read(self):return b'\x89PNG\r\n\x1a\nfixture'
            def request(req,timeout):
                calls.append(req.full_url);return Response()
            with patch('dragon_control.assets.urlopen',side_effect=request):
                result=download_assets(root,'1.2.3')
            self.assertEqual(result['missing_icons'],0)
            self.assertEqual(result['cached_assets'],4)
            self.assertTrue((folder/'champion/One.png').exists())
            self.assertTrue((folder/'champion/Two.png').exists())
            self.assertEqual(len(calls),3)
            self.assertEqual(read_json(folder/'manifest.json')['failures'],[])
            # A complete cache remains usable offline, without a collection key.
            with patch('dragon_control.assets.urlopen',side_effect=AssertionError('Unexpected network request')):
                self.assertEqual(download_assets(root,'1.2.3')['missing_icons'],0)
