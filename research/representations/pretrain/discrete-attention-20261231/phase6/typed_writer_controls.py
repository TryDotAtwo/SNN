from typed_writer import *
from affix_edges import baserows
def pair_control(sh,ev,base,mode,k=None):
    ratio=[];active=0;t=0
    for doc in ev:
        state=Writer(sh);bank=defaultdict(Counter)
        for w,done,lp in doc:
            c=bank.get(state.word)
            if c:
                hit=c[w] if done else sum(v for y,v in c.items() if y.startswith(w))
                ratio.append(math.exp(math.log(hit/sum(c.values()))-base[t]) if hit else 0.);active+=1
            if done and w:
                v=canon(sh,w,state.known);u=state.last;n=len(state.body)
                if v is not None and u is not None:
                    # exact old solution only depends on count of intervening tokens, never lexical identities
                    mul=n if mode=='count' else (int(bool(n)) if mode=='nonempty' else 1)
                    if mul:bank[v][u]+=mul
                state.see(w)
            t+=1
    z=np.array(ratio)-1
    if k is None:k,g=gate(z)
    else:g=float(np.log1p(k/256*z).sum())
    return [k,g,active]
def compare(train,test,aff,cp):
    rows=baserows(train);ev,b=baseevents(train,rows,aff);sh=getsh(cp['shape']);modes=['count','nonempty','all'];o={}
    for m in modes:o[m]=dict(train=pair_control(sh,ev,b,m))
    if test:
        ee,bb=baseevents(test,rows,aff)
        for m in modes:o[m]['test']=pair_control(sh,ee,bb,m,o[m]['train'][0])
    return o
