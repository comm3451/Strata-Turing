"""Monitor one isolated benchmark, stopping its namespace on low host RAM."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

assert os.environ.get('STRATA_TURING_ISOLATED') == '1'
path = Path(sys.argv[1]).resolve()
assert path.is_relative_to(Path('/home/eesdf/Strata-Turing'))
child = subprocess.Popen(sys.argv[2:], start_new_session=True)
low_samples = 0
try:
    with path.open('x') as stream:
        while child.poll() is None:
            mem = {k: int(v.split()[0]) for k, v in
                   (line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
                   if k in ('MemAvailable', 'SwapFree', 'SwapTotal', 'AnonHugePages')}
            vm = {k: int(v) for k, v in
                  (line.split() for line in Path('/proc/vmstat').read_text().splitlines())
                  if k in ('pswpin', 'pswpout')}
            gpu = subprocess.check_output(['nvidia-smi',
                '--query-gpu=memory.used,memory.free,temperature.gpu,power.draw,clocks.sm,utilization.gpu,clocks.mem',
                '--format=csv,noheader,nounits'], text=True).strip()
            stream.write(json.dumps({'time': time.time(), 'gpu': gpu, **mem, **vm}) + '\n')
            stream.flush()
            low_samples = low_samples + 1 if mem['MemAvailable'] < 2048 * 1024 else 0
            if low_samples >= 2:
                raise RuntimeError('available host RAM remained below 2 GiB; stop this isolated benchmark')
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
    sys.exit(child.returncode)
finally:
    if child.poll() is None:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
