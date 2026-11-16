"""Check the chosen serving profile through one isolated server lifecycle."""
import concurrent.futures
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path('/home/eesdf/Strata-Turing')
WORK = ROOT / '.turing/bench/iq3s-opt-20261116'
assert os.environ.get('STRATA_TURING_ISOLATED') == '1'
sys.path.insert(0, str(ROOT / 'tools'))
from qfn_turing_bench import retrieval_prompt, stop, wait_ready
from strata_bench import chat, digest, http_json

source = WORK / 'serving-bench.json'
cfg = json.loads(source.read_text())
assert not cfg.get('api_key')
flags = ['STRATA_' + name for name in
         ('ROUTE_PRIOR', 'ROUTE_TAIL_SKIP', 'KVA', 'PREFILL_CPU_SHARE', 'HC_Q8')]
assert all(cfg['env'][name] == '0' for name in flags)
out = WORK / 'serving-validation'
out.mkdir(exist_ok=False)
server = Path('/home/eesdf/.local/share/strata/components/control/0.1.57/serve/server.py')
cfg.update(host='127.0.0.1', port=18080, open_browser=False, cwd=str(ROOT),
           log=str(out / 'serving-engine.log'))
(out / 'config.json').write_text(json.dumps(cfg, indent=2))
meta = {'config': cfg, 'engine_sha256': hashlib.sha256(Path(cfg['exe']).read_bytes()).hexdigest(),
        'server_sha256': hashlib.sha256(server.read_bytes()).hexdigest(),
        'harness_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'note': 'One serving slot. Queued clients do not mean two resident 256K contexts. Synthetic checks only.'}
(out / 'metadata.json').write_text(json.dumps(meta, indent=2))
url = 'http://127.0.0.1:18080'
with (out / 'results.jsonl').open('x') as results, (out / 'serving-server.log').open('x') as log:
    proc = subprocess.Popen([sys.executable, str(server), '--engine', 'strata', '--config',
                             str(out / 'config.json'), '--port', '18080'],
                            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        wait_ready(url, proc, 600)
        status = http_json(url, '/v1/status')
        assert status['context']['max_positions'] == 262144
        assert status['concurrency']['serving'] == 1
        (out / 'ready-status.json').write_text(json.dumps(status, indent=2))
        engines = []
        for path in Path('/proc').iterdir():
            if not path.name.isdigit():
                continue
            try:
                if (path / 'exe').resolve() != Path(cfg['exe']).resolve():
                    continue
                argv = [os.fsdecode(v) for v in (path / 'cmdline').read_bytes().split(b'\0') if v]
                env = dict(v.decode().split('=', 1) for v in (path / 'environ').read_bytes().split(b'\0') if b'=' in v)
            except (OSError, UnicodeError):
                continue
            assert all(env.get(k) == v for k, v in cfg['env'].items())
            effective = cfg['args'] + cfg.get('user_args', [])
            for key in ('--native', '--ple-gguf', '--max-context', '--kv-resident', '--prefill', '--prompt-cache', '--aux-cpus'):
                positions = [i for i, v in enumerate(effective) if v == key]
                if positions:
                    assert argv[argv.index(key)+1] == effective[positions[-1]+1], key
            assert argv[argv.index('--draft')+1] == 'dflash2'
            engines.append({'pid_in_namespace': int(path.name), 'args': argv,
                            'env': {key: env[key] for key in cfg['env']}})
        assert len(engines) == 1
        (out / 'actual-engine.json').write_text(json.dumps(engines, indent=2))

        def ask(group, name, messages, expected=None, cap=64):
            response = chat(url, '', messages, cap, timeout=1200)
            metrics = digest(response)
            row = {'group': group, 'case': name, 'metrics': metrics, 'response': response,
                   'messages_sha256': hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()}
            if expected is not None:
                row.update(expected_values=expected,
                           correct_values=metrics['ok'] and re.findall(r'\d+', response['text']) == expected)
            return row

        def record(row):
            results.write(json.dumps(row, ensure_ascii=False) + '\n')
            results.flush()
            print(json.dumps({k: v for k, v in row.items() if k not in ('response', 'messages_sha256')}), flush=True)
            assert row['metrics']['ok'], row['case']
            assert row.get('correct_values', True), row['case']

        warm = chat(url, '', [{'role': 'user', 'content': 'Return only the number 7.'}], 16)
        assert warm['err'] is None
        quality = json.loads((ROOT / 'bench/results/2026-11-11-titan-rtx-iq3s/iq3s-quality-prompts.json').read_text())
        for name, prompt in quality:
            record(ask('quality', name, [{'role': 'user', 'content': prompt}], cap=384))

        def cache_cases(group, words, unrelated):
            document = retrieval_prompt(words)
            messages = [{'role': 'user', 'content': document}]
            first = ask(group, 'cold', messages, ['729183', '416927', '853204'])
            record(first)
            record(ask(group, 'repeat', messages, ['729183', '416927', '853204']))
            history = messages + [{'role': 'assistant', 'content': first['response']['text']}]
            beta = history + [{'role': 'user', 'content': 'Return only the access code for BETA.'}]
            gamma = history + [{'role': 'user', 'content': 'Return only the access code for GAMMA.'}]
            record(ask(group, 'followup', beta, ['416927']))
            record(ask(group, 'edit-last-turn', gamma, ['853204']))
            if unrelated:
                record(ask(group, 'unrelated', [{'role': 'user', 'content': 'Return only the number: 19 + 23 = ?'}], ['42']))
                record(ask(group, 'resume', beta, ['416927']))
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                pending = [pool.submit(ask, group, 'queued-beta', beta, ['416927']),
                           pool.submit(ask, group, 'queued-gamma', gamma, ['853204'])]
                for future in pending:
                    record(future.result())
            if unrelated:
                changed = document.replace('ALPHA has access code 729183', 'ALPHA has access code 654321', 1)
                assert changed != document
                record(ask(group, 'edit-prefix', [{'role': 'user', 'content': changed}], ['654321', '416927', '853204']))

        cache_cases('cache32', 30000, True)
        name, prompt = json.loads((WORK / 'near-cases.json').read_text())[0]
        record(ask('near-code', name, [{'role': 'user', 'content': prompt}], cap=768))
        seed = [{'role': 'user', 'content': 'Independent cache seed.\n' + retrieval_prompt(30000)}]
        record(ask('cache-near', 'parked-seed', seed, ['729183', '416927', '853204']))
        cache_cases('cache-near', 240000, False)
        (out / 'final-status.json').write_text(json.dumps(http_json(url, '/v1/status'), indent=2))
    finally:
        stop(proc)
