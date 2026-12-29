"""Summarize the observed finite intervention sets, including zero effects."""
from pathlib import Path
import csv, gzip, statistics, sys


def rows(file):
    with open(file) as f:
        return [{k:int(v) for k,v in x.items()} for x in csv.DictReader(f)]


def say(*args):
    print(*args,sep=',',flush=True)


def field(mode,data,name):
    x=[r[name] for r in data]
    if x:
        say('FIELD',mode,name,len(x),sum(b!=0 for b in x),min(x),statistics.median(x),max(x),sum(x))


def reach(links):
    # Two passes over the bit rows of the directed response relation.
    # Kosaraju with no graph library and no assumption of symmetry.
    n=len(links)
    white=(1<<n)-1
    order=[]
    for v in range(n):
        if not (white>>v)&1:continue
        white^=1<<v
        stack=[v]
        while stack:
            a=links[stack[-1]]&white
            if not a:
                order.append(stack.pop())
            else:
                mask=a&-a
                white^=mask
                stack.append(mask.bit_length()-1)
    assert not white and len(order)==n
    # Traverse incoming edges. Each expansion examines only unassigned vertices.
    # For an empty or very sparse graph skip the scan when there are no in-edges.
    used=0
    for x in links:used|=x
    left=set(order)
    largest=0
    for v in reversed(order):
        if v not in left:continue
        left.remove(v)
        stack=[v];size=0
        while stack:
            p=1<<stack.pop()
            size+=1
            if used&p:
                src={u for u in left if links[u]&p}
                left-=src
                stack.extend(src)
        largest=max(size,largest)
    return largest


def synthetic(prefix):
    data=rows(prefix+'.csv')
    n=len({r['source'] for r in data})
    tests=[r for r in data if r['mode']>=0]
    out=[[0]*n for _ in range(5)]
    path=Path(prefix+'-first.csv')
    stream=gzip.open(str(path)+'.gz','rt') if not path.exists() else path.open()
    with stream as f:
        fields=next(f).strip().split(',')
        assert fields==['source','mode']+list(map(str,range(n)))
        for x in f:
            s,m,bits=x.rstrip().split(',',2)
            mask=int(''.join('0' if t=='0' else '1' for t in bits.split(','))[::-1],2)
            out[int(m)][int(s)]=mask
    for mode,links in enumerate(out):
        use=[r for r in tests if r['mode']==mode]
        union=0
        for r in use:
            union|=links[r['source']]
            r['net']=r['variant']-r['base']
            r['xor']=r['tensor_xor']+r['cuda_xor']
            r['cells']=r['tensor']+r['cuda']
            r['all']=int(r['reached']==n)
            r['lag']=r['first']-r['generation'] if r['first'] else 0
            assert r['reached']==bin(links[r['source']]).count('1')
        say('RELATION',mode,n,len(use),bin(union).count('1'),reach(links))
        for name in ('cells','tensor','cuda','xor','net','end_xor','reached','nonneighbor',
                     'other_sheet','return_tick','max_distance','tight','all','lag','last',
                     'changed_words','abs_count'):
            field(mode,use,name)
        for name in ('cells','reached','max_distance','xor'):
            if not use:continue
            winner=max(use,key=lambda r:r[name])
            say('EXTREME',mode,name,winner['source'],winner[name])
    for i in [1,2]:
        lost=gained=0
        for a,b in zip(out[0],out[i]):
            lost+=bin(a&~b).count('1')
            gained+=bin(b&~a).count('1')
        say('CHANGE_REACH',i,lost,gained)


def speech(file,old):
    data=rows(file)
    with open(old) as f:
        prior={int(r['i']):(int(r['y']),int(r['pred'])) for r in csv.DictReader(f)}
    base={r['i']:(r['y'],r['base']) for r in data}
    assert base.keys()==prior.keys()
    say('ARCHIVE',len(base),sum(base[i]!=prior[i] for i in base))
    for mode in (0,1):
        use=[r for r in data if r['mode']==mode]
        for r in use:
            r['flip']=int(r['base']!=r['pred'])
            r['corrected']=int(r['flip'] and r['pred']==r['y'])
            r['broken']=int(r['flip'] and r['base']==r['y'])
        say('SPEECH',mode,len(use),sum(r['pred']==r['y'] for r in use),
            sum(r['base']==r['y'] for r in use),sum(not mode or r['previous']!=r['amount'] for r in use))
        for name in ('published','generation','amount','changed_words','l1_words','regions','return_tick',
                     'changed_bins','l1_bins','flip','corrected','broken'):
            field(mode,use,name)
        if use:
            r=max(use,key=lambda r:r['l1_bins'])
            say('EXTREME',mode,'l1_bins',r['i'],r['l1_bins'])
        for r in use:
            if r['flip']:
                say('FLIP',mode,r['i'],r['y'],r['base'],r['pred'],r['generation'],r['amount'],r['previous'])


if __name__=='__main__':
    if len(sys.argv)==2:synthetic(sys.argv[1])
    elif len(sys.argv)==3:speech(*sys.argv[1:])
    else:raise SystemExit('impact_report.py PREFIX | TEST.csv CLOCK-JOINT.csv')
