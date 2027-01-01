"""Exact incremental causal relative-age donor score classes.

Physical unit: actual completed-span link occurrence (source,target,
write clock). Age read PREtarget n-j>=1; all completed spans advance
clock including noarg and STOP, reset clears prior pair. Any finite
piecewise-constant class schedule, not a fixed guard or age horizon.
One pending transition per occurrence; exact integer class histograms
rooted and detached. Canonical occurrence archive retained for direct
fallback if optional cache refuses. No source IO or execution.
"""
from dataclasses import dataclass
from bisect import bisect_right,bisect_left
from heapq import heappush,heappop
from collections import Counter
from predictive_state_operations import Refused

def nb(n):return max(1,(abs(n).bit_length()+7)//8)

@dataclass(frozen=True)
class Classes:
    cuts:tuple # positive age boundaries >1, strictly increasing
    labels:tuple # class ID in each interval, may repeat nonadjacently
    def __post_init__(self):
        if type(self.cuts)is not tuple or type(self.labels)is not tuple or len(self.labels)!=len(self.cuts)+1 or any(type(x)is not int or x<=1 for x in self.cuts)or tuple(sorted(set(self.cuts)))!=self.cuts or any(type(x)is not int or x<0 for x in self.labels)or any(a==b for a,b in zip(self.labels,self.labels[1:])):
            raise ValueError("actual finite positive-age class schedule")
    @classmethod
    def from_guard(cls,g):
        # Actual LDP Guard(op,age), domain ages ≥1 (no zero-age donor).
        from positional_donor_model import Guard
        if not isinstance(g,Guard):raise ValueError("actual decoded age guard")
        a=g.age
        if g.op==0:
            if a<1:return cls((),(0,))
            if a==1:return cls((2,),(1,0))
            return cls((a,a+1),(0,1,0))
        if g.op==1:return cls((),(0,))if a<1 else cls((a+1,),(1,0))
        return cls((),(1,))if a<=1 else cls((a,),(0,1))
    def at(self,age):
        if type(age)is not int or age<1:raise ValueError("actual strictly prior age")
        return self.labels[bisect_right(self.cuts,age)]
    def intervals(self):
        lo=1
        for z,c in zip(self.cuts,self.labels):
            yield lo,z-1,c;lo=z
        yield lo,None,self.labels[-1]
    @property
    def ids(self):return tuple(sorted(set(self.labels)))

@dataclass(frozen=True)
class Link:
    source:int
    target:int
    time:int

class History:
    """check(work, prospective_total_named, stage) binds caller's actual
    old state, resident renderer tables, scratch and deadline. integer
    is actual integer limb guard. Cache cap is separate optional named
    offer; canonical archive survives cache refusal. No inferred age
    cap, no lost occurrence support.
    """
    def __init__(self,C,check,integer,*,mode="auto",cache_bytes=None):
        if not isinstance(C,Classes)or mode not in("auto","schedule","postings","direct")or cache_bytes is not None and(type(cache_bytes)is not int or cache_bytes<0):
            raise ValueError("actual age history resource offer")
        self.C=C;self.check=check;self.integer=integer;self.initial="schedule"if mode=="auto"else mode;self.cap=cache_bytes
        self.valid=True;self.reading=False;self.stats=Counter();self.peak=0;self.events=0;self._reset()
    def _reset(self):
        self.clock=0;self.last=None;self.ids={};self.keys=[];self.links=[];self.targets=set()
        self.det={};self.root={};self.heap=[];self.pt={};self.pr={}
        self.base=self.aux=self.scratch=0;self.route=self.initial
    @property
    def named(self):return self.base+self.aux
    def _quote(self,n,extra=0,kind="actual relative-age work"):
        self.check(n,self.named+self.scratch+extra,kind);self.peak=max(self.peak,self.named+self.scratch+extra)
    def _base(self,n):self._quote(0,n,"actual retained link archive");self.base+=n
    def _cache(self,n):
        if self.cap is not None and self.aux+n>self.cap:raise Refused("actual age cache bytes")
        self._quote(0,n,"actual derived age cache");self.aux+=n
    def _scratch(self,n):self._quote(0,n,"actual temporary age histogram");self.scratch+=n
    def _shed(self):
        self.det.clear();self.root.clear();self.heap.clear();self.pt.clear();self.pr.clear();self.aux=0;self.route="direct";self.stats["cache_shed"]+=1
    def _key(self,k):
        if type(k)is not tuple or len(k)!=2 or type(k[0])is not tuple or type(k[1])is not tuple or len(k[0])!=len(k[1])or not k[0]or any(type(t)is not int or t<0 for t in k[0])or any(type(w)is not bytes for w in k[1]):
            raise ValueError("actual typed raw donor key")
        self._quote(1+len(k[0]))
        if k not in self.ids:
            j=len(self.keys);self._base(16+nb(j)+sum(8+nb(t)+len(w)for t,w in zip(*k)));self.keys.append(k);self.ids[k]=j
        return self.ids[k]
    @staticmethod
    def _rowcost(k):return 16+(sum(nb(x)for x in k)if type(k)is tuple else nb(k))
    @staticmethod
    def _countcost(c,n):return 16+nb(c)+nb(n)
    def _bump(self,D,k,c,d):
        self._quote(1)
        row=D.get(k);old=0 if row is None else row.get(c,0);z=self.integer(old+d)
        if z<0:raise ArithmeticError("actual age class occurrence underflow")
        if not z:
            if old:
                del row[c];self.aux-=self._countcost(c,old)
                if not row:del D[k];self.aux-=self._rowcost(k)
            return
        if row is None:
            self._cache(self._rowcost(k));row={};D[k]=row
        if not old:self._cache(self._countcost(c,z))
        else:
            q=self._countcost(c,z)-self._countcost(c,old)
            if q>0:self._cache(q)
            else:self.aux+=q
        row[c]=z
    def _move(self,r,old,new):
        if old is not None:
            self._bump(self.det,r.target,old,-1);self._bump(self.root,(r.source,r.target),old,-1)
        self._bump(self.det,r.target,new,1);self._bump(self.root,(r.source,r.target),new,1)
    @staticmethod
    def _heapcost(q):return 24+sum(nb(x)for x in q)
    def _schedule(self,i,j):
        if j>=len(self.C.cuts):return
        q=(self.integer(self.links[i].time+self.C.cuts[j]),i,j);self._cache(self._heapcost(q));self._quote(1+len(self.heap).bit_length());heappush(self.heap,q)
    def _post(self,D,k,t):
        Q=D.get(k)
        if Q is None:self._cache(self._rowcost(k));Q=[];D[k]=Q
        self._cache(8+nb(t));self._quote(1)
        if Q and Q[-1]>=t:raise ArithmeticError("actual chronological occurrence posting")
        Q.append(t)
    def _append(self,s,t):
        i=len(self.links);r=Link(s,t,self.clock);self._base(24+nb(s)+nb(t)+nb(self.clock));self.links.append(r)
        if t not in self.targets:self._base(8+nb(t));self.targets.add(t)
        self.stats["links"]+=1
        try:
            if self.route=="schedule":self._move(r,None,self.C.labels[0]);self._schedule(i,0)
            elif self.route=="postings":self._post(self.pt,t,r.time);self._post(self.pr,(s,t),r.time)
        except Refused:self._shed()
    def _advance(self):
        self.clock=self.integer(self.clock+1)
        if self.route!="schedule":return
        try:
            while self.heap and self.heap[0][0]<=self.clock:
                due,i,j=heappop(self.heap);self.aux-=self._heapcost((due,i,j));self._quote(1+len(self.heap).bit_length())
                if due!=self.clock or self.links[i].time+self.C.cuts[j]!=due:raise ArithmeticError("actual age transition clock")
                self._move(self.links[i],self.C.labels[j],self.C.labels[j+1]);self._schedule(i,j+1);self.stats["crossings"]+=1
        except Refused:self._shed()
    def commit(self,key,reset=False):
        """Post-observation only. The new link at j=n first becomes
        visible age1 in the NEXT pretarget state. Even noarg events
        advance clock. Barren final pair reset discards every link.
        """
        if not self.valid or self.reading or self.scratch or type(reset)is not bool:raise ValueError("actual exclusive causal history commit")
        try:
            self.events+=1;self._quote(1)
            if reset:
                # The owner's final observation may append then clear;
                # no future read can observe this barren write.
                self.stats["resets"]+=1;self._reset();return
            if key is not None:
                t=self._key(key)
                if self.last is not None:self._append(self.last,t)
                self.last=t
            self._advance()
            self.stats["max_links"]=max(self.stats["max_links"],len(self.links));self.stats["max_keys"]=max(self.stats["max_keys"],len(self.keys))
        except BaseException:self.valid=False;raise
    def _tickets(self,T):
        T=dict(T)
        if set(T)!=set(self.C.ids)or any(type(n)is not int or n<0 for n in T.values())or not any(T.values()):raise ValueError("actual nonnegative class tickets")
        for n in T.values():self.integer(n)
        return T
    def _sum(self,row,T):
        z=0
        for c,n in row.items():self._quote(1);z=self.integer(z+self.integer(n*T[c]))
        return z
    def _range(self,A,T):
        z=0;N=self.clock
        for lo,hi,c in self.C.intervals():
            self._quote(1+2*len(A).bit_length());j=0 if hi is None else bisect_left(A,N-hi)
            k=bisect_right(A,N-lo);z=self.integer(z+self.integer((k-j)*T[c]))
        return z
    def _direct(self,T):
        D={};R={};keep=True
        try:
            try:
                for r in self.links:
                    self._quote(1+len(self.C.cuts).bit_length());c=self.C.at(self.clock-r.time);n=T[c]
                    if not n:continue
                    a=R.get(r.target,0);b=D.get(r.target,0);u=self.integer(a+n)if r.source==self.last else a;v=self.integer(b+n)
                    if r.target not in D:self._scratch(24+nb(r.target)+nb(u)+nb(v))
                    else:
                        d=nb(u)+nb(v)-nb(a)-nb(b)
                        if d>0:self._scratch(d)
                    D[r.target]=v
                    if u:R[r.target]=u
            except Refused:
                keep=False;D.clear();R.clear();self.scratch=0
            if keep:
                for t,n in D.items():yield self.keys[t],R.get(t,0),n
                return
            # Exact constant-extra fallback, no partial histogram
            # output before refusal. Each actual target independently.
            for t in self.targets:
                a=b=0
                for r in self.links:
                    self._quote(1)
                    if r.target!=t:continue
                    n=T[self.C.at(self.clock-r.time)];b=self.integer(b+n)
                    if r.source==self.last:a=self.integer(a+n)
                if b:yield self.keys[t],a,b
        finally:self.scratch=0
    def weights(self,tickets,*,force=None):
        """Exact target key, rooted weight, detached weight. Owner may
        use nonnegative one-hot tickets for independent class parity;
        actual LDP model supplies STRICTLY positive score tickets."""
        if not self.valid or self.reading or self.scratch:raise ValueError("actual exclusive pretarget age query")
        T=self._tickets(tickets);route=self.route if force is None else force
        if route!=self.route and route!="direct":raise Refused("actual inactive optional age route")
        self.reading=True
        try:
            if route=="schedule":
                for t,D in self.det.items():
                    n=self._sum(D,T)
                    if n:yield self.keys[t],self._sum(self.root.get((self.last,t),{}),T),n
            elif route=="postings":
                for t,A in self.pt.items():
                    n=self._range(A,T)
                    if n:yield self.keys[t],self._range(self.pr.get((self.last,t),()),T),n
            elif route=="direct":yield from self._direct(T)
            else:raise ValueError("actual age weight route")
        finally:self.reading=False
    def reset_cut(self):return not self.links and not self.keys and self.last is None and self.clock==0
    def receipt(self):
        return {"events":self.events,"route":self.route,"retained_links":len(self.links),"named":self.named,"peak_named":self.peak,
                "pending_transitions":len(self.heap),"classes":len(self.C.ids),"cuts":len(self.C.cuts),**dict(self.stats)}

