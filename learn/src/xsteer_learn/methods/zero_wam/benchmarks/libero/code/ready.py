import json,os,time
from pathlib import Path
base=Path(os.environ['ATTEMPT'])
token=os.environ.get('PAI_JOB_ID',os.environ['MASTER_ADDR']+'-'+os.environ['MASTER_PORT'])
ready=base/'progress'/('init-'+token.replace('/','_'));ready.mkdir(exist_ok=True)
(ready/os.environ['NODE_RANK']).write_text('ready')
end=time.monotonic()+7200
while not all((ready/str(i)).is_file() for i in range(int(os.environ['PODS']))):
    if time.monotonic()>end:raise TimeoutError('another pod did not finish staging')
    time.sleep(4)
