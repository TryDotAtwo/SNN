# SPDX-License-Identifier: Apache-2.0
"""Read an extracted panel directory. Only reporting runs here."""
import json
from pathlib import Path
import numpy as np


def paired(pred,ref,y):
    good=np.array(pred)==y; other=np.array(ref)==y
    return [int((good&~other).sum()),int((other&~good).sum())]


def report(folder):
    folder=Path(folder)
    def read(p): return json.loads((folder/(p+'.json')).read_text())
    meta=read('meta'); y=np.asarray(meta['labels'])
    baseline=read('compact')['heads']
    candidates={k:v for k,v in baseline.items() if 'loo' in v}
    best=min(candidates,key=lambda k:candidates[k]['loo'])
    print(folder.name,'train_choice',best,[(k,v['correct'],round(v['loo'],5)) for k,v in candidates.items()])
    print('control IF',baseline['direct_if']['spike']['correct'])
    reference=read('intact_w'+str(meta['warps']))
    for path in sorted(folder.glob('*_w*.json')):
        d=read(path.stem); u=d['upper']
        triple=[d['mean'],d['radial'],u['spike']]
        other=[reference['mean'],reference['radial'],reference['upper']['spike']]
        p=d.get('pool')
        print(path.stem,'mean radial spike',*[s['correct'] for s in triple],
              'vs_connected',*[paired(s['pred'],b['pred'],y) for s,b in zip(triple,other)],
              'radial_vs_compact',paired(d['radial']['pred'],baseline[best]['pred'],y),
              'spike_vs_analog',paired(u['spike']['pred'],u['analog']['pred'],y),
              'analog first reversed ties silent',u['analog']['correct'],u['first']['correct'],
              u['reversed_current']['correct'],u['spike']['ties'],u['silent'])
        if p:
            print('members',[a['correct'] for a in d['members']], 'choice',d['train_choice'],
                'pool',*[p[k]['correct'] for k in ('arithmetic','geometric','vote')],
                'all_wrong',p['all_wrong'],'intersect',p['joint_wrong'],
                'd',round(p['disagreement'],6))
        if path.stem.startswith('intact'):
            a=read('no_return_w'+str(d['width']))
            print('vs_no_return',*[paired(s['pred'],b['pred'],y) for s,b in
                zip(triple,[a['mean'],a['radial'],a['upper']['spike']])],
                'rates',*[round(x,5) for x in d['mean_rates']],
                'saturated',d['always_on'],'silent',d['silent_neurons'])


if __name__=='__main__':
    import sys
    for path in sys.argv[1:]: report(path)
