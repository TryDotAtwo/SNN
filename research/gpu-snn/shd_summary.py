"""Summarize batch-one results, paired interventions and negative controls."""
from collections import Counter
import csv,math,sys
from pathlib import Path

folder=Path(sys.argv[1])
def rows(name):
    with (folder/(name+'.csv')).open() as f:
        a=[{k:float(v) if k=='us' else int(v) for k,v in row.items()} for row in csv.DictReader(f)]
    assert [x['i'] for x in a]==list(range(2264))
    return a

def compare(name,a,b,y):
    both=sum(i==j==t for i,j,t in zip(a,b,y))
    u=sum(i==t for i,t in zip(a,y))
    v=sum(i==t for i,t in zip(b,y))
    print('PAIR',name,len(y),u,v,both,u-both,v-both,len(y)-u-v+both,
          sum(i!=j for i,j in zip(a,b)),sep=',')

replay=rows('replay')
y=[x['y'] for x in replay]
print('CLASS',len(y),max(Counter(y).values()),*[Counter(y)[t] for t in range(20)],sep=',')
donors=[x['donor_i'] for x in replay]
assert sorted(donors)==list(range(len(y))) and all(i!=j for i,j in enumerate(donors))
answers={}
for key in ['pred','self','donor_pred','zero_pred']:
    answers[key]=[a[key] for a in replay]
    if key!='pred':compare('replay-'+key,answers['pred'],answers[key],y)

for mode in ['async-service','clock-service','fits-service','split-service','remote-service',
             'split-linear','clock-linear','direct-linear','pooled-linear','cut-29','cut-27','cut-7','census']:
    a=rows(mode)
    assert y==[r['y'] for r in a]
    p=answers[mode]=[r['pred'] for r in a]
    print('QUALITY',mode,sum(t==u for t,u in zip(y,p)),len(set(p)),sep=',')
    if 'us' in a[0]:
        d=sorted(r['us'] for r in a)
        print('LATENCY',mode,round(sum(d)/len(d),3),d[math.ceil(.5*len(d))-1],d[math.ceil(.95*len(d))-1],d[-1],sep=',')

for u,v in [('pred','clock-service'),('pred','census'),('clock-service','async-service'),
            ('fits-service','clock-service'),('split-service','split-linear'),('remote-service','clock-linear'),
            ('clock-service','remote-service'),('remote-service','split-service'),('split-service','direct-linear'),
            ('split-service','pooled-linear')]:
    compare(u+'__'+v,answers[u],answers[v],y)

for same in [False,True]:
    ixs=[i for i,j in enumerate(donors) if (y[i]==y[j])==same]
    p,d=answers['pred'],answers['donor_pred']
    print('DONOR',int(same),len(ixs),
          sum(p[i]==y[i] for i in ixs),sum(d[i]==y[i] for i in ixs),
          sum(p[i]==y[donors[i]] for i in ixs),sum(d[i]==y[donors[i]] for i in ixs),
          sum(p[i]==p[donors[i]] for i in ixs),sum(d[i]==p[donors[i]] for i in ixs),sep=',')
