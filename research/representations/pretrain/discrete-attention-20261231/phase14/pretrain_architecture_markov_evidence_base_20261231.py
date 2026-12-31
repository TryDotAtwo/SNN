"""True document resetting, causal learned raw suffix base, no labels. Data source already authorized for task."""
import hashlib,urllib.request,numpy as np,pyarrow as pa,pyarrow.parquet as pq
from pretrain_architecture_finite_actions_20261231 import var,L2,emitwire,fitrow,logrow
from pretrain_architecture_residual_actions_20261231 import suffixwire
from pretrain_architecture_residual_actions_codec_20261231 import Model as SFX
REV='eb185aade064a813bc0b7f42de02595523103ca4'
def data(phase):
 u='https://huggingface.co/datasets/fancyzhx/ag_news/resolve/'+REV+'/data/train-00000-of-00001.parquet'
 with urllib.request.urlopen(u,timeout=90) as f:z=f.read()
 col=pq.read_table(pa.BufferReader(z),columns=['text']).column(0);mid=len(col)//2
 key=lambda b:hashlib.sha256(b).digest()
 def take(rows,exclude):
    ss=sorted({v.encode('utf8') for v in rows if v},key=key);out=[];n=0
    for b in ss:
        if b in exclude:continue
        out.append(b);n+=len(b)
        if n>=65536:break
    return out
 d=take(col.slice(0,mid).to_pylist(),set())
 return d if phase=='train' else take(col.slice(mid).to_pylist(),set(d))
def joined_sha(ds):return hashlib.sha256(b''.join(len(r).to_bytes(4,'little')+r for r in ds)).hexdigest()
def fit_suffix(docs,cap):
 raw=b''.join(docs);x=np.frombuffer(raw,np.uint8).astype(int);N=len(x);loc=np.concatenate([np.arange(len(d)) for d in docs])
 base=fitrow(np.bincount(x,minlength=256));bl=logrow(base);q=bl[x].copy();paid=4+len(emitwire(base))+2;initial={}
 for j in range(256):
    t=np.where((x[:-1]==j)&(loc[1:]>0))[0]+1
    if len(t):initial[bytes([j])]=t
 proposals=[];stack=list(initial.items());visited=0
 while stack:
    rev,t=stack.pop();k=len(rev);visited+=1
    if len(t)*16<(k+5)*8:continue
    c=np.bincount(x[t],minlength=256);e=fitrow(c);s=logrow(e);cost=len(var(k))+k+len(emitwire(e));gross=float((s-bl)@c)
    if gross>8*L2*cost:proposals.append((gross/cost,rev,t,s,cost))
    stay=t[loc[t]>k]
    if len(stay)*16<(k+6)*8:continue
    y=x[stay-k-1];ix=np.argsort(y,kind='stable');v=y[ix];cuts=np.r_[0,np.nonzero(v[1:]!=v[:-1])[0]+1,len(v)]
    for i,j in zip(cuts[:-1],cuts[1:]):
        if (j-i)*16>=(k+6)*8:stack.append((rev+bytes([int(v[i])]),stay[ix[i:j]]))
 lens=np.zeros(N,int);chosen={}
 for _,rev,t,s,cost in sorted(proposals,key=lambda z:(-z[0],z[1])):
    if paid+cost>cap:continue
    k=len(rev);p=t[lens[t]<k]
    if len(p) and (s[x[p]]-q[p]).sum()>8*L2*cost:paid+=cost;q[p]=s[x[p]];lens[p]=k;chosen[rev]=s
 B=suffixwire((bl,chosen));assert len(B)==paid
 return B,dict(wire=paid,cap=cap,selected=len(chosen),maxdepth=max(map(len,chosen),default=0),visited=visited,train_ll=float(q.sum()))
def basecap(ds):
 # Data-derived budget: independent raw first-order ticket predictor, with global fallback for unwarranted symbol rows.
 x=np.frombuffer(b''.join(ds),np.uint8).astype(int);h=np.zeros((256,256),int)
 for row in ds:
    z=np.frombuffer(row,np.uint8);np.add.at(h,(z[:-1],z[1:]),1)
 base=fitrow(np.bincount(x,minlength=256));bl=logrow(base);sel={}
 for i,r in enumerate(h):
    if r.sum():
        w=fitrow(r);q=logrow(w)
        if (q-bl)@r>8*L2*(2+len(emitwire(w))):sel[bytes([i])]=q
 return len(suffixwire((bl,sel)))
def closed(B):
 # A suffix EMISSION row ID alone generally is not closed. Use all prefixes of chronological selected contexts.
 z=SFX(B);words={b''}
 for r in z.ids:
    w=r[::-1];words.update(w[:j] for j in range(1,len(w)+1))
 states=sorted(words,key=lambda w:(len(w),w));num={w:j for j,w in enumerate(states)};m=len(states);F=np.empty((m,256),np.int32);V=np.empty((m,256),int)
 for j,w in enumerate(states):
    suffix=w
    while suffix and suffix[::-1] not in z.ids:suffix=suffix[1:]
    V[j]=z.P[z.ids[suffix[::-1]]] if suffix else z.P[0]
    for x in range(256):
        k=w+bytes([x])
        while k not in num:k=k[1:]
        F[j,x]=num[k]
 return F,V
