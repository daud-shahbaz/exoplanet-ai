"""Run after python build.py. CPU-only, grouped out-of-fold neural benchmarks."""
import csv
import json
import zlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'torch_runs'
EPOCHS = 20
BATCH = 256
SEED = 142


class Network(nn.Module):
    """CNN and LSTM traverse fixed catalog columns, not time samples."""
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        if kind == 'CNN':
            self.front = nn.Sequential(nn.Conv1d(1, 12, 3, padding=1), nn.GELU(),
                                       nn.Conv1d(12, 8, 3, padding=1), nn.GELU(), nn.Flatten())
            width *= 8
        elif kind == 'LSTM':
            self.front = nn.LSTM(1, 12, batch_first=True)
            width *= 12
        self.head = nn.Sequential(nn.Linear(width, 48), nn.GELU(), nn.Dropout(.15),
                                  nn.Linear(48, 24), nn.GELU(), nn.Linear(24, 1))

    def forward(self, x):
        if self.kind == 'CNN':
            x = self.front(x.unsqueeze(1))
        elif self.kind == 'LSTM':
            x = self.front(x.unsqueeze(2))[0].flatten(1)
        return self.head(x).squeeze(1)


def prepare(mission, rows):
    if mission == 'K2':
        # Discard incomplete records rather than expose a coverage indicator.
        rows = [r for r in rows if r['y'] < 3 and all((r['x'][j] or 0) > 0 for j in (0, 6, 8))]
        for r in rows:
            r['fold'] = zlib.crc32(r['star'].encode()) % 5
        p, t, s = np.array([[r['x'][j] for j in (0, 6, 8)] for r in rows]).T
        luminosity = s**2 * (t / 5772)**4
        raw = np.column_stack([p, t, s, luminosity, p**(2/3) / s])
    else:
        raw = np.array([r['x'] for r in rows], dtype=float)
    return rows, np.sign(raw) * np.log1p(np.abs(raw))


def normalize(x, train):
    med = np.nanmedian(x[train], axis=0)
    filled = np.where(np.isnan(x), med, x)
    mean = filled[train].mean(axis=0)
    std = filled[train].std(axis=0).clip(min=1e-7)
    scaled = ((filled - mean) / std).clip(-6, 6)
    return torch.tensor(scaled, dtype=torch.float32), dict(median=med.tolist(), mean=mean.tolist(), std=std.tolist())


def metrics(y, p):
    assert np.isfinite(p).all()
    a = y == 1
    b = p >= .5
    tp, fp, tn, fn = (int(v.sum()) for v in (a & b, ~a & b, ~a & ~b, a & ~b))
    neg = np.sort(p[~a])
    wins = sum(np.searchsorted(neg, p[a], side=k) for k in ('left', 'right'))
    return dict(auc=float(wins.mean() / (2 * len(neg))), accuracy=(tp+tn)/len(y),
                precision=tp/max(1,tp+fp), recall=tp/(tp+fn), brier=float(np.mean((p-y)**2)),
                tp=tp, fp=fp, tn=tn, fn=fn)


def run(mission, original):
    rows, raw = prepare(mission, original)
    y = np.array([r['y'] for r in rows])
    group = np.array([r['star'] for r in rows])
    fold = np.array([r['fold'] for r in rows])
    known = y < 2
    target = torch.tensor(y, dtype=torch.float32)
    names = ['DNN raw', 'DNN', 'CNN', 'LSTM']
    scores = {name: np.full(len(rows), np.nan) for name in names}
    for k in range(5):
        test = fold == k
        train = ~test & known
        assert not set(group[train]).intersection(group[test])
        ids = torch.from_numpy(np.flatnonzero(train))
        for name in names:
            torch.manual_seed(SEED+k)
            width = (3 if mission == 'K2' else raw.shape[1]-4) if name == 'DNN raw' else raw.shape[1]
            x, prep = normalize(raw[:, :width], train)
            model = Network(name, width)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01)
            loss = nn.BCEWithLogitsLoss()
            for _ in range(EPOCHS):
                for ix in ids[torch.randperm(len(ids))].split(BATCH):
                    optimizer.zero_grad(set_to_none=True)
                    error = loss(model(x[ix]), target[ix])
                    error.backward()
                    optimizer.step()
            model.eval()
            with torch.inference_mode():
                pred = model(x[test]).sigmoid()
                scores[name][test] = pred.numpy()
            path = OUT / f"{mission}-{name.replace(' ', '_')}-{k}.pt"
            torch.save(dict(state=model.state_dict(), width=width, kind=name, preprocess=prep,
                            mission=mission, fold=k), path)
            restored = Network(name, width)
            restored.load_state_dict(torch.load(path, weights_only=True)['state'])
            with torch.inference_mode():
                torch.testing.assert_close(restored.eval()(x[test]).sigmoid(), pred)
        print(mission, 'fold', k+1, 'complete', flush=True)
    scores['Neural mean'] = np.mean([scores[n] for n in names[1:]], axis=0)
    if mission != 'K2':
        scores['Trees'] = np.array([r['score'] for r in rows])
        scores['Hybrid'] = (scores['Trees'] + scores['Neural mean']) / 2
    with (OUT / (mission+'.csv')).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['object','host','label','fold',*scores])
        for i,r in enumerate(rows):
            writer.writerow([r['id'],r['star'],r['y'],r['fold'],*[v[i] for v in scores.values()]])
    summary = {n:metrics(y[known],p[known]) for n,p in scores.items()}
    print(mission, {n:round(m['accuracy'],4) for n,m in summary.items()}, flush=True)
    return dict(resolved=int(known.sum()), candidates=int((~known).sum()),
                majority=float(max(np.mean(y[known]),1-np.mean(y[known]))), models=summary,
                folds=[{n:metrics(y[ix],p[ix]) for n,p in scores.items()}
                       for ix in [known & (fold == k) for k in range(5)]])


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    data = json.loads((ROOT/'catalog.js').read_text(encoding='utf8').split('=',1)[1].strip().rstrip(';'))
    report = dict(torch=str(torch.__version__), numpy=np.__version__, seed=SEED, epochs=EPOCHS, batch=BATCH)
    for mission in ('Kepler','TESS','K2'):
        report[mission] = run(mission, data[mission])
    (ROOT/'neural-results.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    compact = {m:{k:v for k,v in report[m].items() if k!='folds'} for m in data}
    (ROOT/'neural.js').write_text('const neural = '+json.dumps(compact,indent=2)+';\n',encoding='utf8')
