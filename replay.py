"""Fresh, isolated solver workspace. Never run the archive in place."""
import sys,shutil,subprocess,json
from pathlib import Path
import numpy as np

mode=sys.argv[1] if len(sys.argv)==2 else ''
if mode not in ('selected','patch','search'):
    raise SystemExit('Usage: python replay.py selected|patch|search')
work=Path('replay_'+mode)
work.mkdir(exist_ok=False)
src=Path('original')/('patch_study' if mode=='patch' else 'monopole')
for p in src.glob('*.py'):
    shutil.copy(p,work/('patch_batch.py' if p.name=='queue.py' else p.name))
    if mode != "patch":
        (work/p.name).write_text(p.read_text().replace("/tmp/mono_", "scratch/mono_"))
(work/'runs').mkdir()
(work/'scratch').mkdir()
def run(script,*args):
    subprocess.run([sys.executable,script,*args],check=True,cwd=work)

if mode=='patch':
    shutil.copy(src/'run.sh',work)
    run('patch_batch.py')
    run('post.py')
elif mode=='selected':
    x=np.load(src/'runs/o1_02.npz')['x'].tolist()
    cases={'free':dict(ff=True),'fine_mesh':dict(res=2.5,nz=3,ff=True),
           'er_4.2':dict(er=4.2),'er_4.6':dict(er=4.6)}
    for material in ['concrete','wet_soil','muscle','metal']:
        for gap in ([30] if material=='metal' else [10,30]):
            cases[f'{material}_{gap}mm']=dict(env=material,gap_env=gap,ff=True)
    for name,kw in cases.items():
        run('mono.py','f_'+name,json.dumps(dict(x=x,**kw)))
    for mm in [2,3]:
        run('mono.py','m_res'+str(mm),json.dumps(dict(x=x,res=mm,nz=3)))
else:
    for p in (src/'runs').glob('d*.npz'):
        shutil.copy(p,work/'runs')
    for i in ('1','2'):
        run('opt.py',i)
    shutil.copy(src/'compare.json',work)
    run('final.py')
    run('extra.py')
