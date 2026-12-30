"""Extract paired study totals at the receiver boundary, without counts or inputs."""
import argparse
from pathlib import Path
from math import log2
import numpy as np
from paired import load,predictions,write,summarize


def binary_gain(t,n):
    # Descriptive optimum for giving the chosen class a single confidence.
    if t*2<=n: return 0.0
    if t==n: return 1.0
    a=t/n
    return 1+a*log2(a)+(1-a)*log2(1-a)


def totals(dirs,arms,which,tag,output):
    rows=[]
    panels=[load(d/'test.csv') for d in dirs]
    for arm in arms:
        data=[]
        for d,panel in zip(dirs,panels):
            y=np.array([int(v['target']) for v in panel])
            example=predictions(d,arm,y)
            keep=np.array([which(m) for m in panel[::4]])
            data.append(tuple(x[keep] for x in example))
        r=summarize('all',arm,tag,'all',data)
        n,hit=r['n'],r['correct']
        r.update(accuracy=hit/n,pair_rate=2*r['both']/n,wrong_rate=2*r['wrong']/n,
                 full_rate=4*r['full']/n,reversed_rate=4*r['reversed']/n,
                 single_confidence_bits=binary_gain(hit,n))
        rows.append(r)
        print(tag,arm,n,hit,r['both'],r['wrong'],r['full'],
              *(round(r[k],6) for k in ['accuracy','pair_rate','wrong_rate','full_rate',
                    'gain_bits','single_confidence_bits']),
              r['p50_us'],r['p95_us'])
    write(output,rows)


def run(root,domain):
    if domain=='query':
        arms=['explicit','joint','blocks','joint-external','blocks-external',
              'joint-late','blocks-late','joint-boundary','blocks-boundary']
        totals([root/'queries'/'0'],arms,lambda _:True,'query',root/'logical-report'/'total.csv')
    else:
        arms=['profile','compact','flatfit','input-bin','joint','blocks',
              'joint-bin','blocks-bin','joint-gap','blocks-gap']
        totals([root/'trials'/str(f) for f in range(3)],arms,lambda m:m['condition']=='mix',
               'mix',root/'report'/'total.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('domain',choices=['voice','query'])
    a=p.parse_args()
    run(a.work,a.domain)
