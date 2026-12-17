"""Validate the released PyTorch zip files once per node, before creating the 16 ranks."""
import json
import os
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

def stage_view(pair):
    source,destination=pair
    for retry in range(4):
        try:
            with source.open('rb') as src, destination.open('wb') as dst:
                shutil.copyfileobj(src,dst,2**20)
            if source.stat().st_size!=destination.stat().st_size:
                raise OSError(f'truncated read: {source}')
            with zipfile.ZipFile(destination) as f:
                if f.testzip() is not None:
                    raise OSError(f'invalid CRC: {source}')
            return
        except (OSError,EOFError,zipfile.BadZipFile):
            if retry==3:raise
            time.sleep(2**retry)

def main():
    work=Path(os.environ['W'])
    index=work/'manifest/episodes.json'
    rows=json.loads(index.read_text())
    (work/'robot').mkdir()
    pairs=[]
    for i,r in enumerate(rows):
        dest=[work/'robot'/f'{i}-{j}.pth' for j in range(len(r['views']))]
        pairs.extend(zip(map(Path,r['views']),dest))
        r['views']=list(map(str,dest))
    assert len(rows)==2499 and len(pairs)==7497
    with ThreadPoolExecutor(4) as pool:
        for n,_ in enumerate(pool.map(stage_view,pairs),1):
            if n%1500==0:print('robot views staged',n,flush=True)
    index.write_text(json.dumps(rows))
    print('LOCAL_ROBOT_DATA_VERIFIED',len(rows),len(pairs),flush=True)
if __name__=='__main__':main()
