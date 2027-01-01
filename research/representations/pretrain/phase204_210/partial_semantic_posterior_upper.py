"""Partial all-path semantic posterior: certified all-rate upper.

Acquire one actual canonical delimiter/template/capture segmentation
under the SAME pure role grammar, merge raw/atom origins only if actual
write ABI does not observe them. No full fact inventory or raw loader.
Unknown posterior mass granted target probability 1. Shared exact
response classes grant arbitrary proper relative expert row per class.
This is a relaxation upper for the declared fixed write/rule menu,
not an actual model score or a claim about arbitrary semantic programs.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from decimal import Decimal
from collections import defaultdict
from joint_latent_parse import Refused
from latent_relation_memory import Carrier,State,classifier,ORIGIN
from predictive_state_operations import ticks,Refused as ScoreRefused
from joint_latent_head_fit import ln2,ceil

def frac(x,L):
    if isinstance(x,Decimal) and x:
        d=x.as_tuple()
        if L.bits is not None and 4*max(len(d.digits)+max(d.exponent,0),max(-d.exponent,0))>L.bits:
            raise Refused('actual directed endpoint limb width')
    if type(x)is not int and not isinstance(x,(F,Decimal)):raise ValueError('actual exact endpoint')
    v=F(x)
    if L.bits is not None and max(v.numerator.bit_length(),v.denominator.bit_length())>L.bits:raise Refused('actual rational endpoint limb width')
    return v

def guard(L,*x):
    for v in x:frac(v,L)

def count_cells(x):
    if type(x)is bytes or type(x)is str:return 1+len(x)
    if type(x)is int:return 1+(abs(x).bit_length()+7)//8
    if isinstance(x,F):return count_cells(x.numerator)+count_cells(x.denominator)
    if type(x)in(tuple,frozenset):return 1+sum(count_cells(v)for v in x)
    raise ValueError('actual immutable response class key')

def no_literals_boolean(C):
    return all(q.mode==0 for q in C.queries)and all(type(x)is int for r in C.R for a in r.body+(r.head,)for x in a.args)and all(type(x)is int for q in C.queries for a in q.body for x in a.args)

def typed_rename(C,DB):
    """Equal keys imply actual typed relational isomorphism (not
    necessarily the converse). Safe for literal-free Boolean menu.
    No graph-isomorphism search or guessed equality from a hash.
    """
    D=defaultdict(set);L=C.L
    for S,R in zip(C.P.sigs,DB):
        for r in R:
            L.charge(1+len(r))
            for s,v in zip(S,r):D[s].add(v)
    I={s:{v:k for k,v in enumerate(sorted(R))}for s,R in D.items()}
    return tuple(tuple(sorted(tuple(I[s][v]for s,v in zip(S,r))for r in R))for S,R in zip(C.P.sigs,DB))

def response_key(C,DB,compile_proofs=True):
    """Exact entire declared rule-response function certificate;
    same key means identical all-feasible-mask observer responses.
    Optional complete proof compiler; refusal keeps safe finer class.
    """
    if compile_proofs:
        try:
            Z=C.compile(DB)
            if Z.complete:return ('proof',tuple(q.tuples for q in Z.queries))
        except (Refused,ScoreRefused,MemoryError,RecursionError):pass
    if no_literals_boolean(C):return ('typed-rename',typed_rename(C,DB))
    return ('exact-db',DB)

class Restricted:
    """One actual frame, streaming immutable provider per field.
    Canonical segmentation is chosen by existing INPUT-only G.parse,
    not by answer or posterior. Can expose arbitrary actual segmentation
    through blocks=(template_id,capture_bytes,delimiter_index) sequence,
    checked against original observed bytes. Caller owns disjointness
    if it later combines multiple restricted alternatives.
    """
    def __init__(self,A,C,*,transform=None,lexical=None,finite=None):
        if A.L is not C.L:raise ValueError('actual same named arithmetic/compiler resource')
        self.A=A;self.L=A.L;self.C=C;self.P=P=C.P;self.S=Carrier(A,P)
        self.D=classifier(P,transform,lexical,finite);self.alpha=A.one;self.fields=0;self.closed=False;self.live=0
        # Rule prior independent of input writes, intentionally not drawn.
        s=State(tuple(frozenset()for t in P.sigs),(),0)
        self.V=self.S._collect(((s,A.one),));self.L.take(self.V.cells);self.live=self.V.cells
    def close(self):
        if not self.closed:self.closed=True;self.L.release(self.live);self.live=0;self.V=None
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def field(self,provider,w,j,old_prefix,den,blocks=None):
        """den actual directed G(w,STOP)/old-byte-law mass of this
        SAME frozen provider and old source target ledger. No replay.
        Exact path relative mass / den. Unknown rest never estimated.
        """
        if self.closed or type(w)is not bytes:raise ValueError('actual open restricted input field')
        A=self.A;L=self.L;P=self.P;M=provider.field;n=len(w)
        ids=P.G.source_delims if j==0 else P.G.query_delims
        if M.templates!=tuple(tuple(t.anchors)for t in P.G.templates)or M.delimiters!=tuple(P.G.tok.words[k]for k in ids)or len(old_prefix)!=n+1 or old_prefix[0]!=A.one or not 0<den[0]<=den[1]:
            raise ValueError('actual source/grammar/normalizer geometry')
        def force(i,q):return A.one if q==i else A.div(old_prefix[q],old_prefix[i])
        def ev(tag,*a,span=None):
            e=(tag,j,*a);e=e+(span,)if P.positions else e
            U=self.S.step(self.V,e);L.take(U.cells);L.release(self.live);self.V=U;self.live=U.cells
        if blocks is None:
            def offer():
                for b,d in P.G.blocks(w,bool(j)):
                    L.charge(1+len(b)*len(P.G.templates));t,V=P.G.parse(b);yield t,V,d
            blocks=offer()
        try:
            p=0;weight=A.one;seen=False;ended=False;tt=sum(M.t);dd=sum(M.d)
            ev('grammar',span=(0,None))
            for t,V,d in blocks:
                if ended or type(t)is not int or not 0<=t<len(M.templates)or type(d)is not int or not 0<=d<len(M.d):raise ValueError('actual ordered complete segmentation')
                anchors=M.templates[t];V=tuple(V)
                if len(V)!=len(anchors)-1 or not M.t[t]or not M.d[d]:raise Refused('actual positive restricted segmentation unavailable')
                seen=True;weight=A.mul(weight,A.number(F(M.t[t],tt)));ev('template',t,span=(p,None))
                for h,a in enumerate(anchors):
                    if h:
                        s=h-1;v=V[s];q=p+len(v)
                        if type(v)is not bytes or not w.startswith(v,p):raise ValueError('actual capture span reconstruction')
                        X=provider.law(j,t,s);raw=A.mul(A.number(X.reserve),A.number(X.hazard))
                        for i in range(p,q):raw=A.mul(raw,provider.continuation(A,X,w[i],lambda i=i:force(i,i+1)))
                        D=P.demand.get((j,t));demand=frozenset()if D is None else D[0][s]
                        # Origin-dependent operations keep RAW-only
                        # subfamily; other origin alternatives unknown.
                        if ORIGIN not in demand:
                            z=X.atom(v)
                            if z:raw=A.add(raw,A.mul(A.number(z),force(p,q)))
                        weight=A.mul(weight,raw)
                        ev('raw',t,s,span=(p,None));lab=self.D(j,t,s).classify(v,L);ev('capture',t,s,lab,span=(p,q));p=q
                    q=p+len(a);L.charge(1+len(a))
                    if not w.startswith(a,p):raise ValueError('actual literal anchor reconstruction')
                    weight=A.mul(weight,force(p,q));ev('anchor',t,h,span=(p,q));p=q
                weight=A.mul(weight,A.number(F(M.d[d],dd)))
                if d:
                    a=M.delimiters[d-1];q=p+len(a);L.charge(1+len(a))
                    if not w.startswith(a,p):raise ValueError('actual positive delimiter reconstruction')
                    weight=A.mul(weight,force(p,q));ev('delimiter',d-1,span=(p,q));p=q
                else:ended=True
            if not seen or not ended or p!=n:raise ValueError('actual whole raw field segmentation')
            ev('stop',span=(n,n))
            q=A.div(weight,den)
            if q[0]>A.one[1]:raise ArithmeticError('disjoint restricted/complete input mass bounds')
            q=q[0],min(q[1],A.one[1]);self.alpha=A.mul(self.alpha,q);self.fields+=1
            return q
        except BaseException:self.close();raise
    def finish(self,compile_proofs=True):
        """Known disjoint response-class LOWER masses only. Actual
        unknown posterior remainder is never assigned a class.
        """
        if self.closed or not self.fields:raise ValueError('actual completed restricted frame')
        A=self.A;D={};L=self.L
        Z=self.S.fact_mass(self.V);z=A.sum(p for f,p in Z)
        if not z[0]<=1<=z[1]:raise ArithmeticError('proper restricted semantic kernel')
        for f,p in Z:
            if not p[1]:continue
            a=frac(A.mul(p,self.alpha)[0],L)
            if not a:continue
            k=response_key(self.C,f,compile_proofs);D[k]=D.get(k,F(0))+a;guard(L,D[k])
        if sum(D.values())>1:raise ArithmeticError('actual disjoint known posterior lower mass')
        return tuple(D.items())

@dataclass(frozen=True)
class Frame:
    weights:tuple # (response class ID, actual lower mass)
    old:F # lower actual strongest-old target mass
    target:int # actual extra expert index or -1 (not in dictionary)
    count:int

class Panel:
    """Known lower posterior + perfect unknown mass. Arbitrary proper
    shared rows over old reserve and actual whole-answer dictionary.
    Each output is an upper relaxation, not an accepted CP.
    """
    def __init__(self,answers,bits,L):
        self.answers=tuple(answers);self.I={y:i+1 for i,y in enumerate(self.answers)}
        if len(self.I)!=len(self.answers)or any(type(y)is not bytes for y in self.answers)or type(bits)is not int or bits<2:raise ValueError('actual answer dictionary/score precision')
        self.bits=bits;self.S=1<<bits;self.L=L;self.C={};self.frames=[];self.held=0;self.closed=False
        self.absolute=0;self.known=F(0);self.N=0
    def close(self):
        if not self.closed:self.closed=True;self.L.release(self.held);self.held=0;self.C.clear();self.frames.clear()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def add(self,lower,target,old,count=1):
        if self.closed or type(target)is not bytes or type(count)is not int or count<1:raise ValueError('actual completed partial source row')
        L=self.L
        p=frac(old if type(old)is int or isinstance(old,(F,Decimal))else old[0],L)
        if not 0<p<=1:raise ValueError('actual positive old target lower')
        D={};new={};extra=0
        for k,a in lower:
            a=frac(a,L)
            if a<0:raise ValueError('actual nonnegative known posterior lower')
            if a:
                i=self.C.get(k)
                if i is None:
                    i=new.get(k)
                    if i is None:i=len(self.C)+len(new);new[k]=i;extra+=count_cells(k)+2
                D[i]=D.get(i,F(0))+a;guard(L,D[i])
        n=sum(D.values())
        if n>1:raise ValueError('actual disjoint known support total')
        R=tuple(sorted(D.items()));z=4+count_cells(p)+sum(2+count_cells(a)for i,a in R)+extra
        absolute=self.absolute+count*ticks(1/p,self.bits)[1];known=self.known+count*n;N=self.N+count;guard(L,known)
        L.take(z);self.held+=z
        try:
            self.C.update(new);self.frames.append(Frame(R,p,self.I.get(target,-1),count))
            self.absolute=absolute;self.known=known;self.N=N
        except BaseException:self.close();raise
    def ratios(self,rows,f):
        a=F(1)-sum(w for i,w in f.weights);r=a/f.old
        for i,w in f.weights:
            x=rows[i];r+=w*(x[0]+(x[f.target]/f.old if f.target>=0 else 0))
        self.L.charge(1+len(f.weights));guard(self.L,r);return r
    def bound(self,rows):
        """Directed finite reference and exact concavity tangent.
        Gradient accumulates outward fixed dyadic integers, not growing
        common rational denominators over actual source frames.
        """
        L=self.L;d=1+len(self.answers);S=self.S;m=len(self.C)
        if len(rows)!=m or any(len(r)!=d or min(r)<0 or sum(r)!=1 for r in rows):raise ValueError('actual proper shared expert reference')
        hold=2*m*d;L.take(hold)
        try:
            G=[[0]*d for _ in rows];H=[[0]*d for _ in rows];lo=hi=0
            for f in self.frames:
                r=self.ratios(rows,f)
                if r<=0:raise Refused('actual positive relaxed tangent reference')
                a,b=ticks(r,self.bits);lo+=f.count*a;hi+=f.count*b
                for i,w in f.weights:
                    v=f.count*w/r*S;guard(L,v)
                    G[i][0]+=v.numerator//v.denominator;H[i][0]+=ceil(v)
                    if f.target>=0:
                        v/=f.old;guard(L,v);G[i][f.target]+=v.numerator//v.denominator;H[i][f.target]+=ceil(v)
            delta=sum(max(h)-sum(x*g for x,g in zip(row,l))for row,l,h in zip(rows,G,H))
            if delta<0:raise ArithmeticError('actual directed tangent gap')
            u=min(self.absolute,hi+ceil(F(delta)/ln2(self.bits)[0]))
            return lo,u,G,H
        finally:L.release(hold)
    def screen(self,required,expected_observations,refine=True):
        """Decision stopping: if relaxation lower > required, this
        partial-posterior relaxation itself cannot EXCLUDE, regardless
        further optimizer work. Not an actual model lower. If upper
        <=required, hard all-rate exclusion under fixed menu+fee lower.
        """
        if self.closed or not self.frames or type(required)is not int or type(refine)is not bool or type(expected_observations)is not int or expected_observations!=self.N:
            raise ValueError('actual complete source relaxation threshold; fill unacquired frames with unknown mass and actual old target')
        L=self.L;d=1+len(self.answers);m=len(self.C);lo=None;hi=self.absolute;tries=0;reason=None
        hold=5*m*d
        try:L.take(hold)
        except Refused:return self.receipt(lo,hi,required,tries,'actual reference geometry')
        try:
            X=tuple((F(1),)+(F(0),)*(d-1)for _ in range(m))
            while True:
                a,b,G,H=self.bound(X);tries+=1
                old=lo,hi;lo=a if lo is None else max(lo,a);hi=min(hi,b)
                if hi<=required:reason='hard fixed-menu raw upper';break
                if lo>required:reason='relaxation feasible lower above threshold';break
                if not refine or old==(lo,hi):reason='no decision-changing bound progress';break
                T=tuple(max(range(d),key=lambda e:(g[e],-e))for g in G)
                D=F(sum(g[e]-sum(x*h for x,h in zip(row,u))for g,u,e,row in zip(G,H,T,X)),self.S)
                if D<=0:reason='no directed improving tangent';break
                V=0;M=F(1)
                Y=tuple(tuple(F(int(e==j))for j in range(d))for e in T)
                for f in self.frames:
                    r=self.ratios(X,f);v=(self.ratios(Y,f)-r)/r;guard(L,v)
                    M=max(M,abs(v));V+=ceil(f.count*v*v*self.S)
                if not V:reason='constant tangent';break
                # Integral ln(1+x)>=x-x² for |x|<=1/2.
                # λ<=D/(2V) yields strictly positive actual relaxed
                # directional gain, not arbitrary learning-rate tuning.
                rate=min(F(1,2)/M,D/(2*F(V,self.S)))
                guard(L,rate)
                X=tuple(tuple((1-rate)*x+rate*y for x,y in zip(r,s))for r,s in zip(X,Y))
            return self.receipt(lo,hi,required,tries,reason)
        except (Refused,ScoreRefused,MemoryError,RecursionError):
            return self.receipt(lo,hi,required,tries,'actual resource refusal')
        finally:L.release(hold)
    def receipt(self,lo,hi,required,tries,reason):
        return dict(scope='partial posterior all-real shared-head relaxation, fixed actual write/rule menu; unknown target mass granted one',
                    complete_frames=len(self.frames),observations=self.N,classes=len(self.C),
                    known_mass_sum=(self.known.numerator,self.known.denominator),bits=self.bits,
                    relaxed_lower_ticks=lo,raw_upper_ticks=hi,required_raw_ticks=required,
                    hard_excluded=hi<=required,relaxation_cannot_exclude=lo is not None and lo>required,
                    tangent_evaluations=tries,reason=reason)

