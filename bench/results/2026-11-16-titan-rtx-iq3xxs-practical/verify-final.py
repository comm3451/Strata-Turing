"""Read-only host-process verification. Does not submit a generation request."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root=Path('/home/eesdf/Strata-Turing')
out=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'tools'))
from strata_bench import http_json, usable_key
config_path=root/'.turing/launch/qfn-iq3s-256k.json'
cfg=json.loads(config_path.read_text())
s=http_json('http://127.0.0.1:8080','/v1/status',usable_key(cfg.get('api_key')))
assert s['loaded'] and s['model']=='qwen3.8-flash-next-iq3_xxs'
assert s['context']['max_positions']==262144 and s['concurrency']['serving']==1
assert subprocess.check_output(['systemctl','is-active','strata.service'],text=True).strip()=='active'
pids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).split()
assert len(pids)==1
proc=Path('/proc')/pids[0]
assert (proc/'exe').resolve()==Path(cfg['exe']).resolve()
argv=(proc/'cmdline').read_bytes().decode().strip('\0').split('\0')
env=dict(v.split('=',1) for v in (proc/'environ').read_bytes().decode().split('\0') if '=' in v)
flags=['STRATA_'+k for k in ('ROUTE_PRIOR','ROUTE_TAIL_SKIP','KVA','PREFILL_CPU_SHARE','HC_Q8')]
assert all(env.get(k)=='0' for k in flags)
assert '--mtp' not in argv and argv[argv.index('--draft')+1]=='dflash2'
assert argv[argv.index('--aux-cpus')+1]=='14'
assert 'BF16' in argv[argv.index('--ple-gguf')+1]
sha=hashlib.sha256(Path(cfg['exe']).read_bytes()).hexdigest()
assert sha==json.loads((out/'metadata.json').read_text())['engine_sha256']
result={'active':True,'model':s['model'],'context':s['context'],'draft':'dflash2','bf16_ngram':True,
        'aux_cpus':'14','flags':{k:env[k] for k in flags},'engine_sha256':sha,
        'config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'activity':s['activity'],'same_service_start':s['started']==json.loads((out/'metadata.json').read_text())['initial_status']['started']}
assert result['same_service_start']
(out/'final-verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
