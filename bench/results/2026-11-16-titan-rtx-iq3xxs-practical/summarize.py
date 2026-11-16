"""Summarize every completed request without selecting high-speed samples."""
import ast
import collections
import copy
import json
from pathlib import Path
import random
import re
import statistics

OUT = Path(__file__).resolve().parent
rows=[json.loads(l) for l in (OUT/'results.jsonl').read_text().splitlines()]
groups=collections.defaultdict(list)
for r in rows: groups[r['case']].append(r)

def stats(values):
    v=[x for x in values if x is not None]
    return {'min':min(v),'median':statistics.median(v),'max':max(v)} if v else None

def aggregate(rs):
    ms=[r['metrics'] for r in rs]
    api_tokens=sum(m['generated_tokens'] for m in ms)
    # Both API completion_tokens and timings.predicted_n include server wrap-up text.
    # Engine-log accounting, published separately, can exclude that inserted text.
    n=api_tokens
    seconds=sum(m['decode_ms']/1000 for m in ms)
    wall=sum(m['total_s'] for m in ms)
    offered=sum(m['drafts_offered'] or 0 for m in ms)
    accepted=sum(m['drafts_accepted'] or 0 for m in ms)
    return {'n':len(ms),'total_generated_tokens':n,'api_completion_tokens':api_tokens,
            'token_count_basis':'API completion count, including server-inserted text',
            'total_request_seconds':wall,
            'decode_weighted_tps':n/seconds,'end_to_end_weighted_tps':n/wall,
            'draft_acceptance_fraction':accepted/offered if offered else None,
            'cap_count':sum(m['reached_cap'] for m in ms),
            'all_have_final_text':all(m['answer_characters']>0 for m in ms),
            **{field:stats([m.get(field) for m in ms]) for field in (
                'decode_tps','prompt_tps','ttft_s','first_answer_s','total_s','prompt_tokens',
                'read_tokens','reused_tokens','generated_tokens','end_to_end_tps')}}

summary={'groups':{name:aggregate(rs) for name,rs in groups.items()},
         'single_primary':aggregate([r for r in rows if r['case'] not in
            ('docs-followup-medium','concurrent-korean','concurrent-code')])}
mem=[json.loads(l) for l in (OUT/'memory.jsonl').read_text().splitlines()]
gpu=[[float(v.strip()) for v in m['gpu'].split(',')] for m in mem if ',' in m['gpu']]
summary['resources']={'samples':len(mem),'min_MemAvailable_MiB':min(m['MemAvailable'] for m in mem)/1024,
    'max_GPU_MiB':max(g[0] for g in gpu),'max_GPU_C':max(g[1] for g in gpu),'max_GPU_W':max(g[2] for g in gpu),
    'swapin_pages_delta':mem[-1]['pswpin']-mem[0]['pswpin'],
    'swapout_pages_delta':mem[-1]['pswpout']-mem[0]['pswpout']}

# Validate only the requested pure function, not model-generated test scripts or arbitrary imports.
checks=[]
for r in rows:
    if r['case'] not in ('code-none','code-medium','code-default','concurrent-code'): continue
    text=r['response']['text']
    blocks=re.findall(r'```(?:python|py)?\s*\n(.*?)```',text,re.S)
    check={'case':r['case'],'round':r['round'],'status':'not_checked'}
    try:
        module=ast.parse('\n'.join(blocks))
        fn=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='dedupe_events')
        assert not fn.decorator_list and not fn.args.defaults and not any(fn.args.kw_defaults)
        for n in ast.walk(fn):
            assert not isinstance(n,(ast.Import,ast.ImportFrom,ast.While,ast.With,ast.AsyncWith,ast.Global,ast.Nonlocal))
            if isinstance(n,ast.Name): assert not n.id.startswith('__')
            if isinstance(n,ast.Attribute): assert n.attr in ('get','values','items','sort','append')
            if isinstance(n,ast.Call):
                assert isinstance(n.func,ast.Attribute) or (isinstance(n.func,ast.Name) and n.func.id in ('list','dict','sorted','len','enumerate'))
        ns={'__builtins__':{'list':list,'dict':dict,'sorted':sorted,'len':len,'enumerate':enumerate,'str':str,'int':int}}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),'<reviewed-pure-function>','exec'),ns)
        rng=random.Random(853204)
        for i in range(200):
            events=[{'id':rng.choice('abcdef'),'timestamp':rng.randrange(-2,6),'payload':{'index':j}}
                    for j in range(rng.randrange(0,60))]
            snapshot=copy.deepcopy(events)
            selected={}
            for j,e in enumerate(events):
                if e['id'] not in selected or (e['timestamp'],j) > (events[selected[e['id']]]['timestamp'],selected[e['id']]):
                    selected[e['id']]=j
            expected=sorted((events[j] for j in selected.values()),key=lambda e:(e['timestamp'],e['id']))
            out=ns['dedupe_events'](events)
            assert out==expected and events==snapshot
            assert all(a is b and a['payload'] is b['payload'] for a,b in zip(out,expected))
        check.update(status='passed',independent_inputs=200)
    except Exception as e: check.update(status='failed_or_not_checked',detail=repr(e))
    checks.append(check)
summary['code_function_checks']=checks
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(summary,ensure_ascii=False,indent=2))
