"""Execute the original benchmark without modifying the archive."""
import tempfile, shutil, subprocess, sys
from pathlib import Path

src = Path('original/monopole').resolve()
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    for name in ('compare.py', 'ml.py'):
        shutil.copy(src/name, work/name)
    shutil.copytree(src/'runs', work/'runs')
    subprocess.run([sys.executable, '-B', 'compare.py'], cwd=work, check=True)
    shutil.copy(work/'compare.json', 'results/refit.json')
