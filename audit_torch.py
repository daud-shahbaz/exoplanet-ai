"""Independent checks of the exported fold predictions using the standard library."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
report = json.loads((root/'neural-results.json').read_text())
catalogs = json.loads((root/'catalog.js').read_text(encoding='utf8').split('=',1)[1].strip().rstrip(';'))
for mission, original in catalogs.items():
    with (root/'torch_runs'/f'{mission}.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    hosts = {}
    original_by_id = {r['id']:r for r in original}
    assert len(set(r['object'] for r in rows)) == len(rows)
    for r in rows:
        src = original_by_id[r['object']]
        assert src['y'] == int(r['label']) and str(src['star']) == r['host']
        assert hosts.setdefault(r['host'],r['fold']) == r['fold']
        if mission != 'K2':
            assert src['fold'] == int(r['fold'])
            assert math.isclose(src['score'], float(r['Trees']))
            assert math.isclose(float(r['Hybrid']),mean(float(r[k]) for k in ('Trees','Neural mean')))
        assert math.isclose(float(r['Neural mean']),mean(float(r[k]) for k in ('DNN','CNN','LSTM')))
    known = [r for r in rows if r['label'] in ('0','1')]
    assert len(known) == {'Kepler':7585,'TESS':2562,'K2':762}[mission]
    for model, result in report[mission]['models'].items():
        assert all(0 <= float(r[model]) <= 1 for r in rows)
        correct = sum((float(r[model]) >= .5) == bool(int(r['label'])) for r in known)
        assert math.isclose(correct/len(known), result['accuracy'])
        # Compute ROC area as trapezoids between tied score groups.
        counts = {}
        for r in known:
            counts.setdefault(float(r[model]),[0,0])[int(r['label'])] += 1
        area = positives = negatives = 0
        for key in sorted(counts,reverse=True):
            fp, tp = counts[key]
            area += fp*(positives+tp/2)
            positives += tp
            negatives += fp
        assert math.isclose(area/(positives*negatives),result['auc'])
    print(mission, len(known), 'resolved records passed')
