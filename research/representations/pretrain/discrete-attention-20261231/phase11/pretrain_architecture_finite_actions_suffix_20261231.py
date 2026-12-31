"""Standalone proper causal raw suffix comparator, priced against the entire FWA wire. Learned literals stay local."""
from collections import defaultdict
import numpy as np,math
from pretrain_architecture_finite_actions_20261231 import fitrow,logrow,emitwire,var,L2
def fit(raw,cap,width=4096):
 x=np.frombuffer(raw,np.uint8).astype(int);N=len(x);base=fitrow(np.bincount(x,minlength=256));bl=logrow(base);q=bl[x].copy();paid=4+len(emitwire(base))+2;yy=np.arange(N);initial={}
 for j in range(256):
    t=np.where((x[:-1]==j)&(yy[1:]%width!=0))[0]+1
    if len(t):initial[bytes([j])]=t
 proposals=[];stack=list(initial.items());visited=0
 while stack:
    rev,t=stack.pop();k=len(rev);visited+=1
    # Every possible future leaf with this suffix can gain at most 16 bits per existing site vs our positive-ticket incumbent; its literal code has length at least k+5 bytes.
    if len(t)*16<(k+5)*8:continue
    c=np.bincount(x[t],minlength=256);e=fitrow(c);s=logrow(e);cost=len(var(k))+k+len(emitwire(e));gross=float((s-bl)@c)
    if gross>8*L2*cost:proposals.append((gross/cost,rev,t,s,cost))
    stay=t[t%width>k]
    if len(stay)*16<(k+6)*8:continue
    older=x[stay-k-1];groups=np.argsort(older,kind='stable');vals=older[groups];starts=np.r_[0,np.nonzero(vals[1:]!=vals[:-1])[0]+1,len(vals)]
    for lo,hi in zip(starts[:-1],starts[1:]):
        if (hi-lo)*16>=(k+6)*8:stack.append((rev+bytes([int(vals[lo])]),stay[groups[lo:hi]]))
    # No fixed suffix depth; per-prefix count and code dominate deep branches.
 lens=np.zeros(N,dtype=int);selected={}
 for _,rev,t,s,cost in sorted(proposals,key=lambda z:(-z[0],z[1])):
    if paid+cost>cap:continue
    k=len(rev);p=t[lens[t]<k]
    if not len(p):continue
    gain=float((s[x[p]]-q[p]).sum())
    if gain>8*L2*cost:
        paid+=cost;q[p]=s[x[p]];lens[p]=k;selected[rev]=s
 return (bl,selected),dict(wire=paid,cap=cap,selected=len(selected),visited=visited,maxdepth=max(map(len,selected),default=0),train_ll=float(q.sum()),train_gain_over_unigram=float((q-bl[x]).sum()))
def score(raw,M,width=4096):
 base,selected=M;maxk=max(map(len,selected),default=0);ll=0.
 for t,x in enumerate(raw):
    q=base
    for k in range(1,1+min(maxk,t%width)):
        z=raw[t-k:t][::-1]
        if z in selected:q=selected[z]
    ll+=q[x]
 return float(ll)
