"""Exp37 driver: prepare, RoBERTa training, scoring and ranking."""
import os,sys,subprocess,time
from pathlib import Path
out=Path(__file__).resolve().parent
os.environ.update(PYTHONHASHSEED='42',HF_HUB_OFFLINE='1',PYTHONIOENCODING='utf-8',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='5')
def launch(name,*args):
    tag='_'.join([name,*args])
    print(time.ctime(),tag,flush=True)
    with (out/f'{tag}.log').open('ab') as f:
        subprocess.run([sys.executable,'-u',str(out/f'{name}.py'),*args],cwd=out.parents[1],stdout=f,stderr=subprocess.STDOUT,check=True)
if not (out/'inputs.json').exists():launch('prepare')
if not (out/'roberta_ce.safetensors').exists():launch('model','train')
launch('model','val')
launch('rank')
launch('model','test')
launch('rank','test')
print(time.ctime(),'done')
