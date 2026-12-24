"""Replay all saved folds and audit predictions, or look up one object."""
import argparse
import csv
import json

import numpy as np
import torch
from train_torch import ROOT, OUT, Network, prepare


def replay(mission, original, query):
    rows, raw = prepare(mission, original)
    with (OUT / (mission + '.csv')).open(newline='') as f:
        cached = list(csv.DictReader(f))
    assert [r['object'] for r in cached] == [r['id'] for r in rows]
    fold = np.array([r['fold'] for r in rows])
    for k in range(5):
        mask = fold == k
        if query and not any(r['id'] == query and r['fold'] == k for r in rows):
            continue
        for name in ('DNN raw', 'DNN', 'CNN', 'LSTM'):
            path = OUT / f"{mission}-{name.replace(' ', '_')}-{k}.pt"
            data = torch.load(path, map_location='cpu', weights_only=True)
            assert (data['mission'], data['kind'], data['fold']) == (mission, name, k)
            model = Network(name, data['width'])
            model.load_state_dict(data['state'])
            model.eval()
            prep = data['preprocess']
            values = raw[mask, :data['width']]
            filled = np.where(np.isnan(values), prep['median'], values)
            x = ((filled - prep['mean']) / prep['std']).clip(-6, 6)
            with torch.inference_mode():
                p = model(torch.tensor(x, dtype=torch.float32)).sigmoid().numpy()
            expected = [float(cached[i][name]) for i in np.flatnonzero(mask)]
            np.testing.assert_allclose(p, expected, atol=1e-5)
    if query:
        match = next((r for r in cached if r['object'] == query), None)
        if not match:
            raise SystemExit('Object absent or excluded from this benchmark')
        print(json.dumps(match, indent=2))
    else:
        print(mission, len(rows), 'rows verified')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mission', choices=['Kepler','TESS','K2'])
    parser.add_argument('--object')
    args = parser.parse_args()
    if args.object and not args.mission:
        parser.error('--object requires --mission')
    torch.set_num_threads(1)
    catalogs = json.loads((ROOT/'catalog.js').read_text(encoding='utf8').split('=',1)[1].strip().rstrip(';'))
    for m, records in catalogs.items():
        if not args.mission or m == args.mission:
            replay(m, records, args.object)
