"""Public aggregate counts. No hardcoded scores. Keep test denominators explicit."""
import csv
import argparse
from pathlib import Path
from itertools import groupby
import numpy as np

from analysis import write

MAIN=('surrey','1','1')


def read(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def group(rows,keys):
    key=lambda v:tuple(v[k] for k in keys)
    for values,part in groupby(sorted(rows,key=key),key=key):
        yield dict(zip(keys,values)),list(part)


def aggregate(base,src,dst,fields,keys=('room','cross','noise','model')):
    items=[]
    for item,rows in group(read(base/src),keys):
        assert sorted(int(r['fold']) for r in rows)==[0,1,2]
        for k in fields:
            item[k]=sum(int(v[k]) for v in rows) if all(v[k] for v in rows) else ''
        items.append(item)
    write(base/dst,items)
    return items


def times(data,models):
    items=[]
    for arm in models:
        values=[]
        for fold in range(3):
            file=data/str(fold)/(arm+'-test.csv')
            for row in read(file):
                ns=int(row['time_ns'])
                if ns>=0:
                    values.append(ns)
        if values:
            x=np.array(values)*.001
            items.append(dict(model=arm,n=len(x),median_us=np.median(x),
                              p95_us=np.percentile(x,95),mean_us=x.mean()))
    return items


def support(log,dst):
    summary=[]
    for v in log.read_text().splitlines():
        if v.startswith('SUPPORT '):
            _,fold,model,mask=v.split()
        if v.startswith('GRAPH,support,'):
            z=v.split(',')[2:]
            keys='cells tensor portals local routes contacts adapt feedback reachable_from_input reaches_output both components largest largest_tensor largest_both'.split()
            assert len(z)==len(keys)
            h=dict(fold=fold,model='acute' if mask=='25' else model)
            h.update(zip(keys,z))
            summary.append(h)
        if v.startswith('CHOSEN '):
            print('CHECKPOINT',*v.split()[1:6])
    assert len(summary)==9
    write(dst,summary)
    print('SCC',[(s['fold'],s['model'],s['largest']) for s in summary])


def main_summary(work):
    folder=work/'report'
    top=aggregate(folder,'conditions.csv','main-total.csv',(
        'n correct other outside pair_choice ties answer_changed both10 both2 assignment_wins '
        'assignment_ties n_intact hit_intact').split())
    paired=aggregate(folder,'paired.csv','pairs-total.csv',
            'n first_only second_only different both_right both_wrong'.split(),
            ('room','cross','noise','first','second'))
    for z in top:
        if tuple(z[k] for k in ['room','cross','noise'])==MAIN:
            print('MAIN',*[z[k] for k in ('model','correct','pair_choice','both10','both2','other','answer_changed','hit_intact','n_intact')])
    for z in paired:
        if tuple(z[k] for k in ['room','cross','noise'])==MAIN and z['first']=='joint':
            print('CASES',*[z[k] for k in ('second','first_only','second_only','different')])
    matches=aggregate(folder,'matching.csv','association-total.csv','n wins ties nonadditive'.split())
    for z in matches:
        if tuple(z[k] for k in ['room','cross','noise'])==MAIN:
            print('MATCH',z['model'],z['wins'],z['ties'],z['nonadditive'])
    timing=times(work/'folds',sorted({v['model'] for v in top}))
    write(folder/'call-times.csv',timing)
    support(work/'net.log',folder/'support.csv')


def delayed_summary(work):
    folder=work/'delayed-report'
    fields=('n ok other choice ties cue_bit_ok both10 both2 all10 all2 switches no_cut ok_no_cut '
            'choice_no_cut nonadditive first_speech last_speech both2_without_mixing').split()
    top=aggregate(folder,'delayed.csv','delayed-total.csv',fields)
    routers=aggregate(folder,'routing.csv','routing-total.csv',fields)
    for z in top+routers:
        if tuple(z[k] for k in ['room','cross','noise'])==MAIN:
            print('DELAY',*[z[k] for k in ('model','ok','choice','all10','all2','switches','other',
                  'ok_no_cut','no_cut','nonadditive','first_speech','last_speech','both2_without_mixing')])
    retention=aggregate(folder,'timeline.csv','side-total.csv','n correct equal'.split(),
                        ('room','cross','noise','model','bin'))
    for a in ['joint','cut','acute']:
        scores=[v['correct'] for v in retention if v['model']==a and tuple(v[k] for k in ['room','cross','noise'])==MAIN]
        print('SIDE',a,*scores)
    timing=times(work/'cue',sorted({v['model'] for v in top}))
    write(folder/'call-times.csv',timing)
    support(work/'cue-net.log',folder/'support.csv')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('study',choices=['main','delayed'])
    opt=p.parse_args()
    (main_summary if opt.study=='main' else delayed_summary)(opt.work)
