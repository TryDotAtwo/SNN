"""Independent exact raw oracle for shared multi-cell direct table."""
from phase112_multitransducer import *
from phase88_frozen_context import wire as fw
from phase89_smoothing import cpwire
from phase100_neutral_lift_check import ep
from itertools import product
from fractions import Fraction as F
def exact_multi(inc,mp,tn,td,raw,offsets):
    base,k,wn,wd,dn,dd=fields(inc);B=ExactFrozen(base);dict0=set(B.contexts);prefixes={c[:i]for c in dict0 for i in range(len(c)+1)};bw=F(wn,wd);lam=F(dn,dd);tau=F(tn,td);D=E=M0=F(0);total=F(1)
    def pr(h,w):
        p=F(1)
        for y in w:p*=B.probability(B.leaf(h),y);h+=bytes([y])
        return p
    def key(h):
        S=prefixes if k==0 else dict0
        return next((h[-d:]if d else b''for d in range(min(len(h),B.D),-1,-1)if (h[-d:]if d else b'')in S),b'')
    for lo,hi in zip(offsets,offsets[1:]):
        x=raw[lo:hi];N=len(x);last={};w=[];target=[];oldz=[];oldarc=[];newarc=[]
        for i in range(N):
            h=x[:i];q=key(h);j=last.get(q);last[q]=i;v=max((v0 for v0 in dict0 if v0 and x[j:i].startswith(v0)),key=len,default=b'')if j is not None else b'';w.append(v);p=pr(h,v)if v else F(0);tail=x[i:]
            t=bytes(mp.get(c,c)for c in v)if any(c in mp for c in v)else b'';target.append(t)
            z=1+(bw*p+lam if v else 0);oldz.append(z)
            c=F(0)
            if v and tail.startswith(v):c=F(1)
            elif v and v.startswith(tail):c=pr(x,v[len(tail):])
            oldarc.append((bw*c+lam*c/p)if c else F(0));newarc.append(1/pr(h,tail[:len(t)])if t and(tail.startswith(t)or t.startswith(tail))else F(0))
        f=[F(0)]*(N+1);old=[F(0)]*(N+1);f[N]=old[N]=F(1)
        for i in range(N-1,-1,-1):
            j=min(N,i+len(w[i]));old[i]=(old[i+1]+oldarc[i]*old[j])/oldz[i];f[i]=(f[i+1]+oldarc[i]*f[j]+tau*newarc[i]*f[j])/(oldz[i]+(tau if target[i]else 0))
        total*=f[0];g=[F(0)]*(N+1);g[0]=F(1)
        for i in range(N):
            j=i+len(w[i]);g[i+1]+=g[i]/oldz[i]
            if oldarc[i]and j<=N:g[j]+=g[i]*oldarc[i]/oldz[i]
            if target[i]:
                l=g[i]*old[i]/old[0];M0+=l;E+=l/oldz[i]
                if newarc[i]:D+=g[i]*newarc[i]*old[min(N,j)]/(oldz[i]*old[0])
    return total,D,E,M0
def check():
 base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1));n=0
 def contains(r,e):lo,hi=map(ep,r);assert lo<=e<=hi,(lo,e,hi)
 for prog in ({0:2},{1:7}):
    inc=direct_wire(provider_wire(base,3,prog),1,5)
    for k in range(6):
     for seq in product(b'ab',repeat=k):
      raw=bytes(seq);off=(0,k);P=NativeMulti('./libmultitransducer.so',inc,raw,off,2**28,60.)
      for mp in ({97:98},{97:98,98:97},{97:99,98:97}):
       z,D,E,M=exact_multi(inc,mp,1,7,raw,off);q=P.query(mp);contains(q.D.pair(),D);contains(q.debit.E.pair(),E);contains(q.debit.M.pair(),M)
       s=score_multi('./libmultitransducer.so',inc,mp,1,7,raw,off,2**28,60.);contains(s['relative'],z);n+=1
      P.close()
 print('multi-cell native shared table exact controls',n)
if __name__=='__main__':check()
