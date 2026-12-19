"""Exp36 driver: BM25, tokens, dense retrieval, views and features, cross-encoder training and scoring, ranking."""
from pathlib import Path
import os,sys,time,subprocess,json,hashlib
out=Path(__file__).resolve().parent
root=out.parents[1]
os.environ.update(PYTHONHASHSEED='42',PYTHONIOENCODING='utf-8',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='5')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
manifest={str(p.relative_to(root)):sha(p) for p in [*sorted((root/'data/project_release').glob('*.json')),root/'utils.py',*sorted((out/'bert').glob('*')), *sorted((out/'electra_base').glob('*'))] if p.is_file()}
source=out/'sources.json'
if source.exists():assert json.loads(source.read_text())==manifest
else:source.write_text(json.dumps(manifest,indent=2))
def run(cmd):
    print(time.ctime(),cmd,flush=True)
    with (out/(cmd.replace(' ','_')+'.log')).open('ab') as f:
        name,*args=cmd.split()
        subprocess.run([sys.executable,'-u',str(out/(name+'.py')),*args],cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True)
if '--wait' in sys.argv:
    for _ in range(720):
        if (out/'pool.npz').exists():time.sleep(2);break
        if 'Traceback' in (out/'dense.log').read_text(errors='replace'):raise RuntimeError('see dense.log')
        time.sleep(5)
    else:raise RuntimeError('retrieval timeout')
else:
    for cmd,f in [('bm','bm.npz'),('tokens','test_q.npy'),('dense','pool.npz')]:
        if not (out/f).exists():run(cmd)
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(2) as workers:
    v=workers.submit(run,'views')
    a=workers.submit(run,'features') if not (out/'features.npz').exists() else None
    if not (out/'electra_ce.safetensors').exists():run('ce electra')
    v.result()
    if a:a.result()
run('score electra val')
if not (out/'bert_ce.safetensors').exists():run('ce bert')
run('score bert val')
run('rank')
run('score electra test')
run('score bert test')
run('rank test')
print(time.ctime(),'COMPLETE',flush=True)
