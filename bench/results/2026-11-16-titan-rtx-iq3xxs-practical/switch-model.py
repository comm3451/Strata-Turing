"""Switch model paths only, preserving the measured IQ3_S serving profile."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

assert os.environ.get('STRATA_TURING_ISOLATED')=='1'
root=Path('/home/eesdf/Strata-Turing')
out=Path(__file__).resolve().parent
target=root/'.turing/launch/qfn-iq3s-256k.json'
raw=target.read_bytes()
old=json.loads(raw)
assert old['model_name']=='qwen3.8-flash-next-iq3_s'
new=copy.deepcopy(old)
pack=root/'.turing/packs/iq3_xxs'
native=Path('/home/eesdf/.local/share/strata/Strata-data/models/IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf')
models=[]
for p in (native,native.with_name(native.name.replace('00001-of-00002','00002-of-00002'))):
    with p.open('rb') as f: assert f.read(4)==b'GGUF'
    models.append({'path':str(p),'size':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns})
for flag,value in (('--native',str(native)),('--pack',str(pack))):
    assert new['args'].count(flag)==1 and flag not in new.get('user_args',[])
    new['args'][new['args'].index(flag)+1]=value
new['model_name']='qwen3.8-flash-next-iq3_xxs'
new['tokenizer']=str(pack/'tokenizer')
assert new['vision']['model']==old['args'][old['args'].index('--native')+1]
new['vision']['model']=str(native)
tokenizer_hashes={}
for p in Path(old['tokenizer']).iterdir():
    if p.is_file():
        q=pack/'tokenizer'/p.name
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        assert q.is_file() and hashlib.sha256(q.read_bytes()).hexdigest()==sha,p.name
        tokenizer_hashes[p.name]=sha
assert {k for k in old if old[k]!=new[k]}=={'args','model_name','tokenizer','vision'}
assert {k for k in old['vision'] if old['vision'][k]!=new['vision'][k]}=={'model'}
flags=['STRATA_'+s for s in ('ROUTE_PRIOR','ROUTE_TAIL_SKIP','KVA','PREFILL_CPU_SHARE','HC_Q8')]
assert new['env']==old['env'] and all(new['env'].get(k)=='0' for k in flags)
def without_model(args):
    args=list(args)
    for flag in ('--native','--pack'):
        i=args.index(flag); del args[i:i+2]
    return args
assert without_model(old['args'])==without_model(new['args'])
spec=importlib.util.spec_from_file_location('installed_server',Path('/home/eesdf/.local/share/strata/components/control/0.1.57/serve/server.py'))
server=importlib.util.module_from_spec(spec); sys.modules[spec.name]=server; spec.loader.exec_module(server)
before=server.engine_args(old,old['exe'],announce=False)
after=server.engine_args(new,new['exe'],announce=False)
assert without_model(before)==without_model(after)
assert '--mtp' not in after and after[after.index('--draft')+1]=='dflash2'
for flag,value in (('--max-context','262144'),('--aux-cpus','14'),('--pool-workers','13'),
                   ('--conversation-cache-mib','8192'),('--conversation-cache-slots','8'),
                   ('--conversation-cache-min-free-mib','3072'),('--spec','6'),('--draft-conf','0.5')):
    assert after[after.index(flag)+1]==value
assert after[after.index('--ple-gguf')+1]==before[before.index('--ple-gguf')+1]
assert after[after.index('--ple-gguf')+1].endswith('ngrams-Qwen3.8-Flash-Next-BF16.gguf')
for k in flags: assert server.child_env(new)[k]=='0'
backup=out/'original-iq3s.json'
with os.fdopen(os.open(backup,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f: f.write(raw)
candidate=out/'iq3xxs-candidate.json'
with os.fdopen(os.open(candidate,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'w') as f:
    json.dump(new,f,indent=2); f.write('\n')
tmp=target.with_suffix('.xxs-20261116.tmp')
assert target.read_bytes()==raw
with os.fdopen(os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600),'wb') as f:
    f.write(candidate.read_bytes()); f.flush(); os.fsync(f.fileno())
os.replace(tmp,target)
result={'configuration_applied':True,'runtime_verified':False,'model':new['model_name'],
        'changed_fields':['args: --native/--pack','model_name','tokenizer','vision.model'],
        'all_other_engine_arguments_identical':True,'all_env_identical':True,
        'required_flags':{k:new['env'][k] for k in flags},'ngram':'BF16 unchanged','context':262144,
        'draft':'dflash2','original_sha256':hashlib.sha256(raw).hexdigest(),
        'config_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
        'tokenizer_files_identical':tokenizer_hashes,'models':models,'backup':str(backup)}
(out/'applied.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('models','tokenizer_files_identical')}))
