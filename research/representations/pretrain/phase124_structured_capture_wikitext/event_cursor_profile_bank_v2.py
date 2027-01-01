"""Exact final cursor source response quotient, coupled structure
branch optimism, and rate atlas repricing. No supplied grammar needed:
caller actual finite typed effect/readout candidates may have arbitrary
outputs. Do NOT quotient intermediate semantic values used as keys or
future state by source response; only final cursor readout here.
"""
from dataclasses import dataclass
from collections import Counter
from fractions import Fraction as F
from itertools import zip_longest
from event_cursor_gate import Profile,Root
from predictive_state_operations import Refused
from reward_transducer_search import uv
from morphology_raw_prequential import ceil

class Cursor:
    """One actual fixed causal boundary schedule. Final output source
    response determined by matched-prefix length and mismatch debit.
    Exact optional word/response/chunk cache; no gold target extent.
    """
    def __init__(self,source,boundaries,bits,work,cache_records=0,cache_bytes=None):
        self.S=source;self.B=boundaries if hasattr(boundaries,'__len__')and hasattr(boundaries,'__getitem__')else tuple(boundaries);self.bits=bits;self.W=work;self.cap=cache_records;self.bytecap=cache_bytes;self.ret=0;self.bytes=0
        self.words={};self.chunks={};self.vectors={};self.stat=Counter();prev=None
        for B in self.B:
            d,a,b=B.doc,B.pos,B.end
            if not 0<=d<len(source.raw)or not 0<a<=b<=len(source.raw[d]):raise ValueError('actual post-byte boundary')
            if prev is not None:
                q,x,y=prev
                if d<q or d==q and(a<=x or a!=y)or d!=q and y!=len(source.raw[q]):raise ValueError('complete ordered boundary extent')
            prev=(d,a,b)
        if prev is not None and prev[2]!=len(source.raw[prev[0]]):raise ValueError('actual terminal extent')
        self.width=max(1,(max((2*(b.end-b.pos)+1 for b in self.B),default=1).bit_length()+7)//8)
    def keep(self,n,b=0):
        if self.ret+n>self.cap or self.bytecap is not None and self.bytes+b>self.bytecap:return False
        self.ret+=n;self.bytes+=b;return True
    def response(self,i,w):
        if w is None or w==b'':return 0,False
        if type(w)is not bytes:raise ValueError('actual immutable output word')
        k=i,w;q=self.words.get(k)
        if q is not None:self.stat['word_response_hits']+=1;return q
        B=self.B[i];v=self.S.raw[B.doc];n=min(len(w),B.end-B.pos);r=0
        # Exact C-level common full prefix shortcut, no arbitrary
        # hash collision. Otherwise consume actual first mismatch.
        if len(w)<=B.end-B.pos and v.startswith(w,B.pos,B.end):
            self.W.charge(n,kind='cursor_full_prefix_compare');r=n
        else:
            while r<n:
                self.W.charge(1,kind='cursor_prefix_compare')
                if v[B.pos+r]!=w[r]:break
                r+=1
        q=r,r<n
        if self.keep(1,len(w)):self.words[k]=q
        return q
    def chunk(self,d,a,n):
        k=d,a,n;D=self.chunks.get(k)
        if D is not None:self.stat['probability_chunk_hits']+=1;return D
        D=Counter()
        for i in range(a,a+n):
            self.W.charge(1,kind='cursor_old_target_prefix');p=F(self.S.p(d,i))
            if not 0<p<=1:raise ValueError('positive actual old source')
            D[p]+=1
        if self.keep(1+len(D)):self.chunks[k]=D
        return D
    def counts(self,i,r,D):
        B=self.B[i]
        if not 0<=r<=B.end-B.pos:raise ValueError('actual matched prefix length')
        a=B.pos
        while r:
            n=1<<(r.bit_length()-1);D.update(self.chunk(B.doc,a,n));a+=n;r-=n
    def profile(self,words):
        sentinel=object();V=bytearray();direct=Counter();m=active=0;use=self.cap>0 and (self.bytecap is None or self.bytes+len(self.B)*self.width<=self.bytecap)
        # Pack exact response vector only when optional retention is
        # plausible; direct aggregate if repeated vector cache absent.
        for i,(B,w)in enumerate(zip_longest(self.B,words,fillvalue=sentinel)):
            if B is sentinel or w is sentinel:raise ValueError('actual output vector alignment')
            r,x=self.response(i,w);active+=r+int(x);m+=int(x)
            if use:V.extend((2*r+int(x)).to_bytes(self.width,'little'))
            else:self.counts(i,r,direct)
        if use:
            k=bytes(V);P=self.vectors.get(k)
            if P is not None:self.stat['response_vector_hits']+=1;return P
            for i in range(len(self.B)):
                r=int.from_bytes(V[i*self.width:(i+1)*self.width],'little')//2;self.counts(i,r,direct)
            P=Profile(tuple(direct.items()),m,active,len(self.B))
            if self.keep(1+len(direct),len(k)):self.vectors[k]=P
            return P
        return Profile(tuple(direct.items()),m,active,len(self.B))
    def optimistic(self,domains):
        """Per-boundary source branch upper for actual partial output
        contracts. Each domain is PrefixDomain:
          absent=True -> every descendant unavailable;
          prefix bytes guaranteed whenever available;
          must_available -> no descendant can turn native off here;
          complete -> available output exactly prefix;
          max_length actual bound or None (whole remaining interval).
        If known prefix mismatch, impossible to match beyond it; debit
        only if availability forced. If known prefix matches, relax
        unknown suffix to all perfect matches, omit future debit.
        This ONE optimistic profile dominates every descendant at ALL
        nonnegative gate odds. For arbitrary operations that can
        change prefix, give empty prefix/top, no unsafe assumption.
        """
        D=Counter();m=active=0;sentinel=object()
        for i,(B,X)in enumerate(zip_longest(self.B,domains,fillvalue=sentinel)):
            if B is sentinel or X is sentinel:raise ValueError('actual structural domain alignment')
            if X.absent:continue
            n=B.end-B.pos;r,x=self.response(i,X.prefix)
            if x:
                # Every available descendant has this mismatch.
                q=r;z=int(X.must_available)
            elif X.complete:q=r;z=0
            else:q=n if X.max_length is None else min(n,X.max_length);z=0
            self.counts(i,q,D);m+=z;active+=q+z
        return Profile(tuple(D.items()),m,active,len(self.B))
    def stats(self):return dict(self.stat,records=self.ret,payload_bytes=self.bytes,word_responses=len(self.words),probability_chunks=len(self.chunks),response_vectors=len(self.vectors))

@dataclass(frozen=True)
class PrefixDomain:
    prefix:bytes=b''
    max_length:int|None=None
    must_available:bool=False
    complete:bool=False
    absent:bool=False
    def __post_init__(self):
        if type(self.prefix)is not bytes or self.max_length is not None and(type(self.max_length)is not int or self.max_length<len(self.prefix)):
            raise ValueError('sound actual prefix/length contract')
        if self.absent and(self.must_available or self.prefix):raise ValueError('absence contract')

@dataclass(frozen=True)
class Price:
    cp:bytes|None
    tickets:tuple|None
    lower:int
    upper:int|None
    complete:bool
    raw:tuple|None
    fee:int|None
    status:str

class Atlas:
    """Gate score AFTER actual gate-field code only, independent of
    structural prefix. Reprice same exact source likelihood profile
    across arbitrary writer/read/effect structures with actual
    prefix+u(b)+u(a) codec. Full useful width atlas optional: first
    single candidate fit_gate often cheaper. Construct on repeated
    equal profiles or actual multi-structure repricing demand.
    """
    def __init__(self,P,bits,work,max_gate_bytes=None):
        self.P=P;self.bits=bits;self.S=1<<bits;self.scale=8*self.S;self.W=work;self.lower={};self.upper={};self.cut=None;self.budget=None;self.complete=False;self.globalU=None;self.points={};self.tiers=0;self.status='resource before rate atlas'
        if max_gate_bytes is not None and(type(max_gate_bytes)is not int or max_gate_bytes<0):raise ValueError('actual gate budget')
        start=work.n
        def point(q):
            if q in self.points:return self.points[q]
            a,b=q.numerator,q.denominator;n=len(uv(a))+len(uv(b));v=P.value(F(a,a+b),bits,work);x=v[0]-self.scale*n;y=v[1]-self.scale*n
            self.points[q]=(n,v);u=self.lower.get(n)
            if u is None or x>u[0]:self.lower[n]=(x,b,a,v)
            self.upper[n]=max(self.upper.get(n,y),y);return n,v
        try:
            self.globalU=P.ceiling(bits,work);R=Root(P,bits,work);D=3*P.active//8+3;R.refine(F(1,D-2));q0=R.hi*(D-2);a=max(1,ceil(q0.numerator,q0.denominator));b=D-a;q=F(a,b)
            self.cut=len(uv(q.numerator))+len(uv(q.denominator));self.budget=self.cut if max_gate_bytes is None else min(self.cut,max_gate_bytes)
            if self.cut<=self.budget:point(q)
            for n in range(2,self.budget+1):
                # If current width and every later width have upper
                # below an already feasible cheaper width candidate,
                # global prefix envelope constant; safe prune.
                B=max((x[0]for w,x in self.lower.items()if w<n),default=None)
                if B is not None and min(self.globalU,R.upper())-self.scale*n<=B:break
                U=None
                for wa in range(1,n):
                    work.charge(1,kind='cursor_atlas_width_tier');self.tiers+=1
                    A=(1<<(7*wa))-1;C=(1<<(7*(n-wa)))-1
                    for q in R.odds(A,C):
                        _,v=point(q);z=v[1]-self.scale*n;U=z if U is None else max(U,z)
                if U is not None:self.upper[n]=max(self.upper.get(n,U),U)
            self.complete=True;self.status='all relevant actual rate widths enclosed'
        except (Refused,MemoryError)as e:self.status='resource partial: '+str(e)
        self.work=work.n-start
    def supports(self,budget):
        return self.complete and self.budget is not None and(budget<=self.budget or self.budget>=self.cut)
    def price(self,prefix,old_cp,incumbent=0,cp_cap=None):
        """Actual structural bytes, same additive final gate fields.
        No whole decoded replay claim, caller verifies selected model."""
        if type(prefix)is not bytes or type(old_cp)is not bytes:raise ValueError('actual physical prefix/old code')
        k=(cp_cap-len(prefix))if cp_cap is not None else self.cut
        if k is None:k=self.budget
        f=self.scale*(len(prefix)-len(old_cp));q=max(0,incumbent)
        if k is None:return Price(None,None,q,None,False,None,None,'unknown actual rate width')
        if k<2:return Price(None,None,q,q,True,None,None,'physical cap excludes positive gate')
        A=[x for n,x in self.lower.items()if n<=k];best=max(A,key=lambda x:x[0],default=None);U=max((x for n,x in self.upper.items()if n<=k),default=None);done=self.supports(k)
        if not done:
            U=None if self.globalU is None else max(self.globalU-2*self.scale,U if U is not None else self.globalU-2*self.scale)
        upper=None if U is None else max(q,U-f)
        if best is None or best[0]-f<=q:return Price(None,None,q,upper,done,None,None,self.status)
        L,b,a,v=best;cp=prefix+uv(b)+uv(a);fee=self.scale*(len(cp)-len(old_cp))
        return Price(cp,(b,a),L-f,None if upper is None else max(upper,L-f),done,v,fee,self.status)

class ProfileBank:
    """Source-only structural quotient for actual final gate profile.
    Equal exact profile and cheaper physical prefix dominates all
    positive rates and hard cap. Retain semantic structure for actual
    replay/transfer; no future equality. Optional rate atlas reused
    only if requested after actual repeated profile, otherwise direct
    fit_gate avoids over-preparing unique profiles.
    """
    def __init__(self,records):
        self.cap=records;self.ret=0;self.D={};self.atlases={};self.stats=Counter()
    def admit(self,P,prefix):
        k=P.key;old=self.D.get(k)
        if old is not None:
            self.stats['profile_reuses']+=1
            if len(old)<=len(prefix):self.stats['source_code_dominated']+=1;return False
            self.D[k]=prefix;return True
        n=1+len(P.matches)
        if self.ret+n<=self.cap:self.D[k]=prefix;self.ret+=n
        else:self.stats['profile_retention_refused']+=1
        return True
    def atlas(self,P,bits,work,max_gate_bytes=None):
        k=(P.key,bits);A=self.atlases.get(k)
        if A is not None and(max_gate_bytes is None and A.complete and A.budget>=A.cut or max_gate_bytes is not None and A.supports(max_gate_bytes)):
            self.stats['rate_atlas_reused']+=1;return A
        A=Atlas(P,bits,work,max_gate_bytes);n=1+len(P.matches)+len(A.points)+len(A.lower)+len(A.upper)
        if self.ret+n<=self.cap and k not in self.atlases:self.atlases[k]=A;self.ret+=n
        return A

