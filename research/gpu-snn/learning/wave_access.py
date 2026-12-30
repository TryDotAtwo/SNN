"""Summarize physical slot usage, topology and accuracy for singleton queries."""
import argparse
import csv
import json
from pathlib import Path
from math import comb, log2

import numpy as np

from fit import Fabric


def audit(a,d):
    model=json.loads((d/'ring/fit.json').read_text())
    paths={path[-1]:path for path in model['paths']}
    periods=json.loads((d/'identity.json').read_text())['period_histogram']
    n=sum(int(k)*v for k,v in periods.items())
    def upper(length):
        # E[max(U,n-U)]/n for U~Binomial(n,1/2)
        return sum(max(i,length-i)*comb(length,i) for i in range(length+1))/(length*2**length)
    hits=sum(v*int(k)*upper(int(k)) for k,v in periods.items())
    population_bits=sum(v*log2(int(k)+1) for k,v in periods.items())
    ratios=dict(summed_rate_bits=population_bits,iid_rate_accuracy=hits/n,
                memory_bits=n)
    with (d/'async/predictions.csv').open() as src:
        rows=list(csv.DictReader(src))
    groups={}
    for row in rows:
        if row['condition']!='singleton':
            continue
        slot=model['slots'][int(row['address'])]
        route=paths[a.site[slot['write']]]
        crosses=sum(a.r[x]['block']!=a.r[y]['block'] for x,y in zip(route,route[1:]))
        groups.setdefault(crosses,[]).append(int(row['pred']==row['true']))
    with (d/'crossings.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['crossings','singletons','correct','quartets','full'])
        for k,items in sorted(groups.items()):
            q=np.array(items).reshape(-1,4)
            stats=k,len(items),sum(items),len(q),int(q.all(1).sum())
            print('CROSS',d,*stats)
            w.writerow(stats)
    (d/'access.json').write_text(json.dumps(ratios,indent=2)+'\n')
    print('RATE',d,ratios)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('layout',type=Path)
    ap.add_argument('panels',type=Path,nargs='+')
    args=ap.parse_args()
    layout=Fabric(args.layout)
    for d in args.panels:
        audit(layout,d)
