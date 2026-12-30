"""Archive delayed-choice outcomes, weights, counter traces and controls."""
import argparse
from pathlib import Path
from package import bundle

ARMS=['joint','acute','cut']
BASE=['local','onebit','spatial']


def make(work,out,folds,which):
    for fold in folds:
        base='cue/'+str(fold)+'/'
        def add(name,items):
            bundle(work,out,'cue-'+name+'-'+str(fold),[base+k for k in items])
        meta=['train.csv','valid.csv','test.csv','data.json','valid.ids']
        if 'wire' in which:
            add('wire',meta+['train.u8','valid.u8','test.u8'])
        if 'baseline' in which:
            add('baseline',meta+[a+b for a in BASE for b in ('-weights.npz','-test.csv','.json','-epochs.csv')])
        if 'snn' in which:
            files=meta+[a+b for a in ARMS for b in ('-test.csv','-counts.csv','-side.npz','-timeline.npz')]
            files+=[a+b for a in ['joint','cut'] for b in ('.log','/epochs.csv','/summary.txt','/weights.f32le')]
            add('snn',files)
        if 'routing' in which:
            files=[]
            for a in ('joint','cut'):
                files.extend([a+'-router.csv',a+'-router.npz'])
                files.extend([a+'-'+m+'-test.csv' for m in ('pooled','gated','reversed')])
            add('routing',files)
        if 'counts' in which:
            for arm in ARMS:
                add(arm+'-spikes',[arm+'-counts.npz',arm+'-early.npz'])
    if 'report' in which:
        cols=['delayed','delayed-pairs','timeline','timeline-pairs']
        logs=['cue-'+f+'.log' for f in BASE+['net','gen','gen-setup']]
        # Setup interruption, when present, is part of the run record.
        if not (work/logs[-1]).exists():
            logs.pop()
        if (work/'delayed-report/delayed-total.csv').is_file():
            cols+=['delayed-total','routing-total','side-total','call-times','support']
        bundle(work,out,'cue-tables',logs+['delayed-report/'+f+'.csv' for f in cols])
    if 'routing_report' in which:
        bundle(work,out,'cue-routing',['routing.log','delayed-report/routing.csv','delayed-report/routing-pairs.csv'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('work',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--folds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--which',nargs='+',default=['wire','baseline','snn','counts','report'])
    a=p.parse_args()
    make(a.work,a.out,a.folds,a.which)
