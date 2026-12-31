"""Coordinator-only custom unsupervised morphology operation learner.
Inputs chronological normalized raw tokens (one per line), supplied distinct
training lemma names only. NO paired forms, gold slots, heldout names.
Actual portable operation library CP; pure program set prediction separately.

Proper prequential lexical reserve: byte-word base B0(w)=2^(-gamma(L)-8L)
for nonempty byte length L (complete Elias gamma length prior, uniform bytes),
adaptive Dirichlet reserve B_t=(previous count + B0)/(t+1). Explicit uniform
symmetry over supplied lemma inventory, operation's available distinct-input
support gate depends only earlier observed corpus tokens. All positive
operation mass joins ONE normalization. Unknown segmentation not inferred
as hard gold lemma labels.

Finite source scalar offers by exact directed Jensen and actual ULEB widths;
strict whole sparse source ratio score before accepting any operation.
Candidate generation resource refusals and omitted scalar/library combinations
explicit, no global optimum. Actual deployment set includes lemma identity.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import defaultdict,Counter
from bisect import bisect_right,bisect_left
from time import perf_counter
from functools import lru_cache
import argparse,json,hashlib,resource,sys,math
import numpy as np
from capture_rewrite import Template
from reward_transducer_search import Reader,uv,blob,Refuse
from lemma_middle_join import JoinMiner as Miner
from neutral_lift_em import root_neighbor,width_caps

@lru_cache(None)
def ln2_ticks(bits):return ln_ticks(2,1,bits)
def ceil(n,d):return (n+d-1)//d
def ln_ticks(n,d,bits):
    # 1<=n/d<=2, positive atanh series with directed integer fixed point.
    B=1<<bits;l=B*(n-d)//(n+d);h=ceil(B*(n-d),n+d);pl=l;ph=h;sl=sh=0;ll=l*l//B;hh=ceil(h*h,B)
    for j in range((bits+2)//3+2):
        c=2*j+1;sl+=2*pl//c;sh+=ceil(2*ph,c);pl=pl*ll//B;ph=ceil(ph*hh,B)
    return sl,sh+3*ph

def log_ticks(q,bits):
    q=F(q)
    if q<1:raise ValueError('positive log gain factor')
    n,d=q.numerator,q.denominator;k=n.bit_length()-d.bit_length()
    if n<d<<k:k-=1
    d<<=k;l,h=ln_ticks(n,d,bits);a,b=ln2_ticks(bits);B=1<<bits
    return k*B+B*l//b,k*B+ceil(B*h,a)

def decode_operation(w):
    if w[:4]==b'CTR1':return Template.read(w)
    if w[:4]==b'EDT1':
        from edit_tree_candidates import Tree
        return Tree.read(w)
    raise ValueError('unknown executable morphology operation')
def operation_wire(T):
    w=T.wire;return w()if callable(w)else bytes(w)
def output(T,x):
    return T.output(x)if hasattr(T,'output')else T.run(x)

class Model:
    def __init__(self,entries=()):
        self.entries=tuple(sorted(((bytes(w),F(r))for w,r in entries),key=lambda z:z[0]));
        if len({w for w,r in self.entries})!=len(self.entries)or any(r<=0 for w,r in self.entries):raise ValueError('positive unique operation library')
    def wire(self):return b''if not self.entries else b'MOR1'+uv(len(self.entries))+b''.join(blob(w)+uv(r.numerator)+uv(r.denominator)for w,r in self.entries)
    @classmethod
    def read(cls,b):
        if not b:return cls()
        R=Reader(b)
        if R.raw(4)!=b'MOR1':raise ValueError('tag')
        A=[]
        for _ in range(R.uint()):w=R.word();decode_operation(w);A.append((w,F(R.uint(),R.uint())))
        X=cls(A)
        if R.i!=len(R.b)or X.wire()!=bytes(b):raise ValueError('canonical model')
        return X
    def forms(self,x):
        z={x}
        for w,r in self.entries:
            y=output(decode_operation(w),x)
            if y:z.add(y)
        return tuple(sorted(z))

class Ledger:
    def __init__(self,tokens,lemmas):
        self.tokens=tuple(tokens);self.L=tuple(lemmas);self.N=len(tokens);self.n=len(lemmas)
        if self.N<1 or self.n<2 or len(set(lemmas))!=self.n:raise ValueError('actual source/inventory')
        self.W=tuple(sorted(set(tokens)));self.id={w:i for i,w in enumerate(self.W)};self.pos=[[]for _ in self.W];self.prev=np.zeros(self.N,np.int64);n=Counter();self.k=tuple(8*len(w)+2*(len(w).bit_length()-1)+1 for w in self.W);self.words=np.empty(self.N,np.int32)
        self.p=(8*self.N).bit_length();self.B=1<<self.p;self.ticks=np.empty(self.N,np.uint64)
        for i,w in enumerate(tokens):
            j=self.id[w];c=n[j];n[j]+=1;self.words[i]=j;self.prev[i]=c;self.pos[j].append(i)
            s=1<<self.k[j];self.ticks[i]=ceil((c*s+1)*self.B,(i+1)*s)
        self.pos=tuple(np.asarray(x,dtype=np.int64)for x in self.pos);self.counts=tuple(len(x)for x in self.pos);self.first=tuple(int(x[0])for x in self.pos);self.bonus={};self.events={0:F(0),self.N:F(0)};self.entries=[];self.gain_lo=0;self.gain_hi=0
        if self.N*self.B>=(1<<64):raise Refuse('base prefix tick total exceeds u64')
        self.prefix=tuple(np.cumsum(self.ticks[A],dtype=np.uint64)for A in self.pos);self.tick_extra=defaultdict(list);self.deadline=None
    def base(self,t):
        j=int(self.words[t]);d=1<<self.k[j];return F(int(self.prev[t])*d+1,(t+1)*d)
    def match(self,support):
        # One-hole injective and general candidate alias support handled:
        # support may contain multiple lemmas producing same raw word.
        # Determine first two DISTINCT lemma support events. If aliases share
        # one observed word, both become supported AFTER that token.
        by=defaultdict(list)
        for l,w in support:by[int(w)].append(int(l))
        A=sorted((self.first[w],l,w)for w,L in by.items()for l in L)
        if len(A)<2 or A[0][1]==A[1][1]:raise ValueError('distinct support')
        t0,l0,w0=A[0];t1,l1,w1=A[1]
        # For general collisions before second support, at t1 active donor
        # mass excludes l0 only. After t1 all available donors active.
        return by,t0,t1,l0,w1
    def ranges(self,C):
        by,t0,t1,l0,w1=self.match(C.support);R=[]
        if t1>t0:
            n=sum(l!=l0 for l in by[w1])
            if n:
                j=int(np.searchsorted(self.pos[w1],t1));R.append((w1,j,j+1,n))
        for w,L in by.items():
            A=self.pos[w];j=int(np.searchsorted(A,t1,side='right'))
            if j<len(A):R.append((w,j,len(A),len(L)))
        return t0,t1,tuple(R)
    def check_time(self):
        if self.deadline is not None and perf_counter()>=self.deadline:raise Refuse('selector deadline')
    def tick_sum(self,w,l,r):
        P=self.prefix[w];v=int(P[r-1])-(int(P[l-1])if l else 0)
        for a,b,u in self.tick_extra.get(w,()):
            v+=max(0,min(r,b)-max(l,a))*u
        return v
    def terms(self,C):
        t0,t1,R=self.ranges(C)
        return t0,t1,tuple((int(t),n)for w,l,r,n in R for t in self.pos[w][l:r])
    def segments(self,t0,t1,s):
        # Candidate thinning availability mass by prior distinct support.
        D=dict(self.events);D.setdefault(t0+1,F(0));D.setdefault(t1+1,F(0));Z=F(1);R=[];A=sorted(D)
        for i,j in zip(A,A[1:]):
            Z+=D[i]
            a=F(0)if i<=t0 else F(s-1,self.n)if i<=t1 else F(s,self.n)
            if a and j>i:R.append((j-i,a,Z))
        return tuple(R)
    def size(self,w,r):
        k=len(self.entries);h=(len(uv(k+1))-len(uv(k))) if k else 4+len(uv(1))
        return h+len(blob(w))+len(uv(r.numerator))+len(uv(r.denominator))
    def propose(self,C):
        self.check_time();w=operation_wire(C.template if hasattr(C,'template')else C.operation);t0,t1,T=self.ranges(C);s=len(C.available);S=self.segments(t0,t1,s)
        # General aliases: numerator log(1+λ n/(L current num)); convex
        # Jensen in current num/n. Sum directed tick upper exact per term.
        J=sum(r-l for w,l,r,n in T);M=sum(n for n,a,z in S)
        if not J or M<J:return None
        U=sum((F(self.tick_sum(w,l,r),n)for w,l,r,n in T),F(0));A=sum((n*a/z for n,a,z in S),F(0))
        if not U or not A:return None
        a=F(self.n)*U/(self.B*J);b=F(M)/A
        if J*b<=M*a:return None # conservative surrogate nonpositive slope, proposal deferred only
        x=F((1<<64)-1)if M==J else (J*b-M*a)/(M-J)
        x=min(x,F((1<<64)-1));bits=self.p+8;B=1<<bits;best=None;seen=set()
        # Exact conservative continuous surrogate upper at root; actual
        # physical byte plateaus can prune offers. No raw exclusion.
        hi=J*log_ticks(1+x/a,bits)[1]-M*log_ticks(1+x/b,bits)[0]
        fee0=8*self.size(w,F(1))*B
        if hi<=fee0:return None
        caps=width_caps()
        for _,d,n in sorted((i+j,d,n)for i,d in enumerate(caps)for j,n in enumerate(caps)):
            self.check_time()
            # Cumulative rectangle nearest root can only dominate candidates
            # in this exact actual numerator/denominator width tier.
            nominal=8*self.size(w,F(1))*B+8*(len(uv(d))+len(uv(n))-2)*B
            if hi<=nominal or best is not None and hi-nominal<=best[0]:continue
            for q in root_neighbor(x,d,n):
                if q in seen or q<=0:continue
                seen.add(q);f=8*self.size(w,q);lo=J*log_ticks(1+q/a,bits)[0]-M*log_ticks(1+q/b,bits)[1]-f*B
                if best is None or lo>best[0]:best=(lo,q,f,T,S,t0,t1,w,s,bits)
        if best is None or best[0]<=0:return None
        return best
    def accept(self,P):
        _,q,f,T,S,t0,t1,w,s,bits=P;B=1<<bits;lo=hi=0
        for v,l,r,n in T:
            self.check_time()
            for k,t0a in enumerate(self.pos[v][l:r]):
                if k%256==0:self.check_time()
                t=int(t0a);z=self.base(t)+self.bonus.get(t,F(0));a,b=log_ticks(1+q*n/(self.n*z),bits);lo+=a;hi+=b
        for n,a,z in S:
            x,y=log_ticks(1+q*a/z,bits);lo-=n*y;hi-=n*x
        if lo<=f*B:return None
        # All quantities are arbitrary precision Python ints/Fractions. Range
        # tick updates avoid per-position uint64 accumulation/overflow.
        for v,l,r,n in T:
            rr=q*n/self.n;u=ceil(rr.numerator*self.B,rr.denominator)
            self.tick_extra[v].append((l,r,u))
            for t in self.pos[v][l:r]:
                t=int(t);self.bonus[t]=self.bonus.get(t,F(0))+rr
        self.events[t0+1]=self.events.get(t0+1,F(0))+q*F(s-1,self.n);self.events[t1+1]=self.events.get(t1+1,F(0))+q/F(self.n)
        self.entries.append((w,q));self.gain_lo+=F(lo,B);self.gain_hi+=F(hi,B)
        return dict(rate=str(q),fee_delta_bits=f,actual_gain_lo=float(F(lo,B)),actual_gain_hi=float(F(hi,B)),paid_gain_lo=float(F(lo,B)-f),matches=sum(r-l for v,l,r,n in T),preq_first=t0,preq_second=t1,available=s)

def fit(a):
    t=perf_counter();end=t+a.seconds;raw=Path(a.tokens).read_bytes();source_sha=hashlib.sha256(raw).hexdigest();tokens=raw.splitlines();del raw;raw=Path(a.train_lemmas).read_bytes();lemma_sha=hashlib.sha256(raw).hexdigest();lemmas=raw.splitlines();del raw;L=Ledger(tokens,lemmas);L.deadline=end;del tokens,lemmas
    if a.mode=='ctr':
        # All physically possible one-hole source-pair templates fit this
        # exact literal code upper from actual max input lengths, not target.
        mx=max(map(len,L.L));my=max(map(len,L.W));cap=a.template_cap if a.template_cap is not None else 10+mx+my+2*(len(uv(mx))-1)+2*(1+len(uv(my)))
        M=Miner(L.L,L.W,L.counts,cap,a.work,a.records,max(0,end-perf_counter()),unicode=True);it=M.offer(a.index_route)
    else:
        from edit_tree_candidates import Miner as EditMiner
        mx=max(map(len,L.L));my=max(map(len,L.W));k=min(mx,my);cap=a.template_cap if a.template_cap is not None else 4+mx+my+k*(1+2*len(uv(mx)))+(k+1)*(1+len(uv(mx))+len(uv(my)));M=EditMiner(L.L,L.W,L.counts,cap,a.work,a.records,max(0,end-perf_counter()));it=M.offer()
    counts=Counter();accepted=[];seen=set()
    def save(status):
        b=Model(L.entries).wire();Path(a.out+'.bin').write_bytes(b);r=dict(scope='custom unlabelled raw tokens + supplied source lemma inventory; proper distinct-input prequential lexical mixture, finite concrete operation/rate offers, greedy strict actual source additions, no global optimum/gold/heldout',status=status,mode=a.mode,source_tokens=L.N,vocab=len(L.W),train_lemmas=L.n,source_sha=source_sha,lemma_sha=lemma_sha,cp_bytes=len(b),cp_sha=hashlib.sha256(b).hexdigest(),operations=len(L.entries),actual_raw_gain_lo=float(L.gain_lo),actual_raw_gain_hi=float(L.gain_hi),actual_paid_gain_lo=float(L.gain_lo-8*len(b)),actual_paid_gain_hi=float(L.gain_hi-8*len(b)),accepted=accepted,counts=dict(counts),generator=getattr(M,'status',{}),elapsed_s=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path(a.out+'.json').write_text(json.dumps(r,indent=2,default=str));return r
    # Early OFF and every strict accepted model saved, no all-pass stall.
    save('source proposal running')
    try:
        for C in it:
            if perf_counter()>=end:break
            counts['candidates']+=1
            if not counts['candidates']&(counts['candidates']-1):print(json.dumps({'stage':'candidate produced','count':counts['candidates'],'elapsed_s':perf_counter()-t}),flush=True)
            w=operation_wire(C.template if hasattr(C,'template')else C.operation)
            if w in seen:continue
            seen.add(w)
            if len(seen)>a.records:break
            q0=perf_counter();q=L.propose(C);counts['proposal_seconds']+=perf_counter()-q0
            if q is None:counts['surrogate deferred']+=1;continue
            counts['finite_proposed']+=1;q0=perf_counter();s=L.accept(q);counts['accept_seconds']+=perf_counter()-q0
            if s is None:counts['exact overlap/deferred']+=1;continue
            accepted.append(s);save('strict source model, further menu unresolved');print(json.dumps({'accepted':len(accepted),'paid_gain':float(L.gain_lo-8*len(Model(L.entries).wire()))}),flush=True)
    except Refuse as ex:counts['refused']+=1
    if a.mode=='edit' and M.status.get('complete'):
        O=Model((operation_wire(C.template),F(1))for C in M.official_controls());Path(a.out+'.official.bin').write_bytes(O.wire());counts['official_threshold_operations']=len(O.entries);counts['official_threshold_cp_bytes']=len(O.wire())
    return save('finite source pass finished or resource partial')
def predict(cp,lemmas,out):
    X=Model.read(Path(cp).read_bytes());ops=tuple(decode_operation(w)for w,r in X.entries);L=Path(lemmas).read_bytes().splitlines();Fout=[]
    for x in L:
        Y={x};Y.update(y for T in ops if (y:=output(T,x)));Fout.append(json.dumps({'lemma':x.decode('utf-8'),'forms':[z.decode('utf-8')for z in sorted(Y)]},ensure_ascii=False))
    Path(out).write_text('\n'.join(Fout)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();S=p.add_subparsers(dest='cmd',required=True);q=S.add_parser('fit');q.add_argument('--tokens',required=True);q.add_argument('--train-lemmas',required=True);q.add_argument('--out',required=True);q.add_argument('--seconds',required=True,type=float);q.add_argument('--work',required=True,type=int);q.add_argument('--records',required=True,type=int);q.add_argument('--template-cap',type=int);q.add_argument('--index-route',default='auto',choices=('auto','store','stream','join'));q.add_argument('--mode',default='ctr',choices=('ctr','edit'));q=S.add_parser('predict');q.add_argument('--cp',required=True);q.add_argument('--lemmas',required=True);q.add_argument('--out',required=True);a=p.parse_args()
    if a.cmd=='fit':print(json.dumps(fit(a),default=str),flush=True)
    else:predict(a.cp,a.lemmas,a.out)
