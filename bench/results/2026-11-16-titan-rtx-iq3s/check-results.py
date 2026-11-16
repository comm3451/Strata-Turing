"""Validate synthetic answers without executing unreviewed generated code."""
import contextlib
import io
import json
from pathlib import Path
import re
import runpy

ROOT = Path('/home/eesdf/Strata-Turing')
WORK = ROOT / '.turing/bench/iq3s-opt-20261116'
with contextlib.redirect_stdout(io.StringIO()):
    reviewed = runpy.run_path(str(ROOT / 'bench/results/2026-11-12-titan-rtx-iq3s-speed/check-answers.py'))

checks, failures, observed_errors = [], [], []
for path in sorted(WORK.glob('*/results.jsonl')):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        name = path.parent.name + '/' + str(row.get('round', '')) + '/' + row.get('arm', row.get('group', '')) + '/' + row['case']
        if not row['metrics']['ok']:
            observed_errors.append({'case': name, 'error': row['metrics']['err']})
            continue
        text = row['response']['text'].strip()
        kind = row['case'].split('-')[0]
        try:
            if kind == 'code' or row['case'].startswith('long-code'):
                reviewed['check_code'](text)
            elif 'expected_values' in row:
                assert row['correct_values'] and re.findall(r'\d+', text) == row['expected_values']
            elif row.get('group') == 'quality':
                assert row['metrics']['generated_tokens'] < 384
                if kind == 'json':
                    assert json.loads(text) == {'name': 'copper', 'quantity': 17, 'active': True}
                elif kind == 'tool':
                    assert json.loads(text) == {'name': 'get_weather', 'arguments': {'city': 'Seoul'}}
                elif kind == 'math':
                    assert re.findall(r'\d+', text)[-1] == '313'
                elif kind == 'logic':
                    assert text.startswith('No,') and 'lamps' in text and 'stones' in text
                elif kind == 'korean':
                    assert text in reviewed['reviewed_korean'] or all(w in text for w in ('리스트', '튜플', '가변', '불변')), text
                else:
                    raise AssertionError(kind)
            else:
                continue
            checks.append(name)
        except (AssertionError, SyntaxError, ValueError, IndexError) as error:
            failures.append({'case': name, 'error': str(error), 'text': text})
data = {'passed_answers': len(checks), 'checked_cases': checks, 'failures': failures,
        'observed_request_errors': observed_errors, 'random_merge_inputs_per_answer': 100}
(WORK / 'answer-checks.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({k: v for k, v in data.items() if k != 'checked_cases'}, ensure_ascii=False, indent=2))
raise SystemExit(bool(failures))
