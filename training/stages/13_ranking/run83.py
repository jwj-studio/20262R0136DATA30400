"""Run from this directory with the original folders, .venv and previous experiment caches."""
from pathlib import Path
import sys,os,subprocess
here=Path(__file__).resolve().parent
d=here.parents[1];root=d.parents[1];b=d.parent/'36_bert_electra_only'
paths=[d,b,d/'review57',root,d/'warm67',d/'mining61',here.parent,here.parent/'review73']
env=dict(os.environ,PYTHONPATH=os.pathsep.join(map(str,paths)),HF_HUB_OFFLINE='1',PYTHONIOENCODING='utf-8',PYTHONHASHSEED='42',OPENBLAS_NUM_THREADS='3',OMP_NUM_THREADS='4')
def run(line):
 print(line,flush=True)
 subprocess.run([sys.executable,'-u',*line.split()],cwd=here,env=env,check=True)
if __name__=='__main__':
 if '--finish' not in sys.argv:
  for line in ['vectors.py','bm.py','search.py proxy0 proxy1 val test','shortlist.py','prior.py','rank83.py','dates.py','timed.py','resample.py','aligned83.py','ablate.py']:
   run(line)
 for line in ['ablate.py test','finish83.py submit']:run(line)
