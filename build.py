"""Normalize the three bundled snapshots and build the offline explorer."""
import csv
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
def read(name):
    with (root / 'Dataset' / name).open(encoding='utf-8-sig') as file:
        yield from csv.DictReader(line for line in file if not line.startswith('#'))

fields = 'pl_orbper pl_trandep pl_trandurh pl_rade pl_eqt pl_insol st_teff st_logg st_rad'.split()
labels = {'FP':0,'FA':0,'CP':1,'KP':1,'PC':2,'APC':2,
          'FALSE POSITIVE':0,'CONFIRMED':1,'CANDIDATE':2,'REFUTED':3}
extra = {}
for mission, name in [('TESS','TOI_2025.10.04_01.32.13.csv'),('K2','k2pandc_2025.10.04_01.30.48.csv')]:
    rows = []
    for r in read(name):
        if mission == 'K2':
            if r['default_flag'] != '1':
                continue
            identifier, star, status = r['pl_name'], r['hostname'], r['disposition']
        else:
            identifier, star, status = 'TOI '+r['toi'], r['tid'], r['tfopwg_disp']
        values = [float(r[k]) if r.get(k) else None for k in fields]
        rows.append(dict(id=identifier, star=star, status=status, y=labels[status], x=values))
    assert len(set(r['id'] for r in rows)) == len(rows)
    extra[mission] = rows
subprocess.run(['node','study.js'],input=json.dumps(extra),text=True,cwd=root,check=True)
