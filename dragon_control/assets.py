"""Cache official Riot Data Dragon display assets, without any API credentials."""

from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import re
from urllib.request import Request,urlopen

from .io import read_json,write_json,file_sha256,utc_now


def download_assets(project,version="16.22.1"):
    if not re.fullmatch(r"\d+\.\d+\.\d+",version):raise ValueError("Invalid Data Dragon version")
    project=Path(project);folder=project/"assets/riot"/version
    folder.mkdir(parents=True,exist_ok=True)
    base=f"https://ddragon.leagueoflegends.com/cdn/{version}/"
    def get(relative,destination):
        if not destination.exists():
            with urlopen(Request(base+relative,headers={"User-Agent":"CS441-DragonControl-Research/0.1"}),timeout=30) as response:
                data=response.read()
            if destination.suffix==".png" and not data.startswith(b'\x89PNG\r\n\x1a\n'):
                raise ValueError("Asset response was not a PNG")
            destination.parent.mkdir(parents=True,exist_ok=True)
            temporary=destination.with_suffix(destination.suffix+'.tmp')
            temporary.write_bytes(data);temporary.replace(destination)
        return {"path":str(destination.relative_to(project)),"url":base+relative,"sha256":file_sha256(destination)}
    records=[get('data/en_US/champion.json',folder/'champion.json'),get('img/map/map11.png',folder/'map11.png')]
    metadata=read_json(folder/'champion.json')['data']
    by_id={int(c['key']):c for c in metadata.values()}
    # The viewer can open games outside the pilot. Cache the complete patch
    # roster rather than limiting portraits to champions seen in pilot matches.
    ids=set(by_id)
    failures=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures={}
        for cid in sorted(ids):
            entry=by_id.get(cid)
            if not entry:
                failures.append({"champion_id":cid,"reason":"not in patch metadata"});continue
            name=entry['image']['full']
            if not re.fullmatch(r'[A-Za-z0-9_]+\.png',name):raise ValueError("Unexpected champion asset filename")
            futures[pool.submit(get,'img/champion/'+name,folder/'champion'/name)]=cid
        for future in as_completed(futures):
            try:records.append(future.result())
            except Exception as error:failures.append({"champion_id":futures[future],"reason":type(error).__name__})
    write_json(folder/'manifest.json',{"version":version,"fetched_at":utc_now(),"source":"Riot Games Data Dragon",
               "map_alignment":"approximate 0-15000 world coordinate extent","assets":records,"failures":failures})
    return {"version":version,"cached_assets":len(records),"missing_icons":len(failures)}


class MapAssets:
    def __init__(self,project,version="16.22.1"):
        self.folder=Path(project)/'assets/riot'/version
        self.version=version;self._images={};self.by_id={}
        metadata=self.folder/'champion.json'
        if metadata.exists():self.by_id={int(c['key']):c['image']['full'] for c in read_json(metadata)['data'].values()}

    def image(self,name):
        path=self.folder/name
        if not path.exists():return None
        if name not in self._images:
            from PIL import Image
            import numpy as np
            with Image.open(path) as source:self._images[name]=np.asarray(source.convert('RGBA'))
        return self._images[name]

    def champion(self,champion_id):
        filename=self.by_id.get(champion_id)
        return self.image('champion/'+filename) if filename else None


if __name__=='__main__':
    print(download_assets(Path(__file__).resolve().parents[1]))
