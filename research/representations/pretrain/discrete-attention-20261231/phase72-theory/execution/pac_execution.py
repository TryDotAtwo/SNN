"""PAC1 endpoint execution: exact shared action DAG, aligned bitsets, weighted row cache.
No model fitting or corpus. Python int bitwise hot operations use its native limbs.
"""
from collections import defaultdict
from fractions import Fraction as F
from math import gcd,lcm
from heapq import heappush,heappop
from time import perf_counter

class Refused(RuntimeError):pass
class Budget:
    """Named word, record work only; soft deadline and explicit fallback."""
    def __init__(self,work=None,records=None,deadline=None):
        self.cap=work;self.rcap=records;self.deadline=deadline;self.work=0;self.peak=0
    def take(self,w=1,r=0):
        self.work+=w;self.peak=max(self.peak,r)
        if self.cap is not None and self.work>self.cap:raise Refused("named work")
        if self.rcap is not None and self.peak>self.rcap:raise Refused("named records")
        if self.deadline is not None and perf_counter()>self.deadline:raise Refused("deadline")

def ex(x):
    if type(x) not in (int,F):raise ValueError("exact rational")
    return F(x)

def words(n):return (n+63)//64
def bytes_n(n):return (n+7)//8
def mark(a,i):a[i>>3]|=1<<(i&7)
def xor_mark(a,i):a[i>>3]^=1<<(i&7)
def present(a,i):return (a[i>>3]>>(i&7))&1
def changed_indices(S,P):
    # One conversion; no repeated big-int shifted copies.
    b=S.to_bytes(bytes_n(P),"little")
    for j,x in enumerate(b):
        while x:
            z=x&-x;yield j*8+z.bit_length()-1;x^=z

def step(a,s):
    if a==0:return s
    if a==1:return s^1
    if a in (2,3):return a-2
    raise ValueError("action")
MAP=((0,1),(1,0),(0,0),(1,1))
CID={x:i for i,x in enumerate(MAP)}
# Chronologically execute left then right.
JOIN=tuple(tuple(CID[tuple(step(b,step(a,s))for s in (0,1))]for b in range(4))for a in range(4))
OUT=(0,1,0,1)

def direct(paths,A,B):
    a=bytearray(bytes_n(len(paths)))
    for j,p in enumerate(paths):
        s=0
        for k in p:s=step(A.get(k,0),s)
        if s:mark(a,j)
        B.take(len(p)+1,r=len(a))
    return int.from_bytes(a,"little")

class ActionDAG:
    """Hash-cons ordered function-composition DAG. Generic finite maps use
    the same algorithm with tuple-valued leaves and composition; PAC1 uses JOIN.
    """
    def __init__(self,paths,mode,B):
        if mode not in ("prefix","balanced"):raise ValueError("mode")
        self.paths=paths;self.mode=mode
        self.node=[None];self.leaf={};self.root=[];table={};self.occ=defaultdict(int)
        self.depth=[0]
        def leaf(k):
            self.occ[k]+=1
            if k not in self.leaf:self.leaf[k]=len(self.node);self.node.append(("key",k));self.depth.append(0)
            return self.leaf[k]
        def join(a,b):
            if not a:return b
            if not b:return a
            t=(a,b)
            if t not in table:
                table[t]=len(self.node);self.node.append(t);self.depth.append(1+max(self.depth[a],self.depth[b]))
            B.take(r=2*len(self.node)+len(self.root)+len(self.leaf))
            return table[t]
        def balanced(p,l,r):
            if l==r:return 0
            if l+1==r:return leaf(p[l])
            m=(l+r)//2;return join(balanced(p,l,m),balanced(p,m,r))
        for p in paths:
            B.take(len(p)+1,r=len(self.node)+len(self.root))
            if mode=="prefix":
                a=0
                for k in p:a=join(a,leaf(k))
            else:a=balanced(p,0,len(p))
            self.root.append(a)
        self.parents=[[]for _ in self.node];self.rpaths=defaultdict(list);self.arcs=0
        for i,t in enumerate(self.node):
            if t is not None and t[0]!="key":
                for c in set(t):self.parents[c].append(i);self.arcs+=1
        for p,r in enumerate(self.root):self.rpaths[r].append(p)
        self.h=max(self.depth);self.P=len(paths)
        self.records=len(self.node)+self.arcs+len(self.root)+len(self.leaf)
        B.take(len(self.node)+self.arcs+self.P,r=self.records)
    def full(self,A,B):
        v=bytearray(len(self.node))
        for i,t in enumerate(self.node):
            if t is not None:v[i]=A.get(t[1],0) if t[0]=="key" else JOIN[v[t[0]]][v[t[1]]]
        a=bytearray(bytes_n(self.P))
        for p,r in enumerate(self.root):
            if OUT[v[r]]:mark(a,p)
        B.take(len(v)+self.P,r=self.records+len(v)+len(a))
        return v,int.from_bytes(a,"little")
    def estimate_delta(self,changed):
        # Structural upper for ancestor arcs/root uses (one occurrence chain
        # per original expression leaf), plus heap comparison upper.
        hits=sum(self.occ.get(k,0)for k in changed)
        arcs=min(self.arcs,hits*self.h)
        return len(changed)+arcs*(2+2*max(1,len(self.node).bit_length()))+min(self.P,hits)+words(self.P)
    def delta(self,v,S,changed,B):
        """Old v immutable until commit. Topological pending update."""
        d={};pq=[];queued=set()
        def enqueue(i):
            if i not in queued:queued.add(i);heappush(pq,i)
        def val(i):return d.get(i,v[i])
        # All leaf assignments are simultaneous.
        for k,a in changed.items():
            i=self.leaf.get(k)
            if i is None or a==v[i]:continue
            d[i]=a
            for j in self.parents[i]:enqueue(j)
        # DAG roots can be leaf or concat; endpoint changes need not change map.
        cp=set(i for i in d if i in self.rpaths and OUT[d[i]]!=OUT[v[i]])
        B.take(len(changed)+len(pq),r=self.records+len(v)+len(d)+len(queued))
        while pq:
            i=heappop(pq);queued.remove(i);a,b=self.node[i];z=JOIN[val(a)][val(b)]
            B.take(1,r=self.records+len(v)+len(d)+len(queued))
            if z==v[i]:continue
            d[i]=z
            for j in self.parents[i]:enqueue(j);B.take()
            if i in self.rpaths and OUT[z]!=OUT[v[i]]:cp.add(i)
        s=bytearray(S.to_bytes(bytes_n(self.P),"little"))
        for i in cp:
            for p in self.rpaths[i]:xor_mark(s,p);B.take()
        B.take(words(self.P),r=self.records+len(v)+len(d)+len(s))
        return d,int.from_bytes(s,"little")

class BitSchedule:
    """Aligned position/key disjoint masks. Sparse groups retained as ids.
    No padding symbol acts as a learned action on short paths.
    """
    def __init__(self,paths,B):
        self.P=len(paths);tmp=defaultdict(list)
        total=0
        for p,seq in enumerate(paths):
            for j,k in enumerate(seq):tmp[k,j].append(p)
            total+=len(seq);B.take(len(seq),r=len(tmp)+total)
        by=defaultdict(list);records=0
        for (k,j),I in tmp.items():
            w=words(I[-1]+1)
            if w<=len(I):
                b=bytearray(bytes_n(I[-1]+1))
                for p in I:mark(b,p)
                v=int.from_bytes(b,"little");is_dense=True;cost=w
            else:v=tuple(I);is_dense=False;cost=len(I)
            records+=2+cost
            by[k].append((j,is_dense,v,I[-1]+1,len(I)))
            B.take(len(I)+w,r=records+len(tmp)+total)
        self.by=dict(by);self.records=records
    def plan(self,A,B):
        d=defaultdict(list);cost=0
        for k,a in A.items():
            for j,isd,v,m,n in self.by.get(k,()):
                d[j].append((a,isd,v,m,n));cost+=1
        for G in d.values():
            w=words(max(x[3]for x in G))
            # Three disjoint-action unions, old X may span full P.
            cost+=sum(w+(0 if x[1]else x[4])for x in G)+6*words(self.P)
        B.take(len(A)+sum(map(len,d.values())),r=self.records+sum(map(len,d.values())))
        return d,cost
    def execute(self,d,B):
        X=0
        for j,G in sorted(d.items()):
            M=[0,0,0,0];sparse={}
            for a,isd,v,m,n in G:
                if isd:M[a]|=v;B.take(words(max(m,M[a].bit_length())))
                else:
                    if a not in sparse:sparse[a]=bytearray(bytes_n(max(x[3]for x in G if x[0]==a)))
                    for p in v:mark(sparse[a],p)
                    B.take(n,r=self.records+sum(map(len,sparse.values())))
            for a,v in sparse.items():M[a]|=int.from_bytes(v,"little");B.take(words(8*len(v)))
            X=((X^M[1])&~(M[2]|M[3]))|M[3]
            B.take(6*words(self.P))
        return X

class Occupancy:
    """Canonical primitive weighted path sets, shared exact coverage row."""
    def __init__(self,obs,P,B):
        self.P=P;self.rows=[];self.gid=[];self.inv=defaultdict(list);table={};self.records=0
        for _,_,I,_ in obs:
            R=defaultdict(F)
            for p,w in I:
                if type(p)!=int or not 0<=p<P or ex(w)<=0:raise ValueError("path weights")
                R[p]+=ex(w)
            if R:
                d=lcm(*(w.denominator for w in R.values()));z=tuple((p,int(w*d))for p,w in sorted(R.items()));g=gcd(*(w for p,w in z));z=tuple((p,w//g)for p,w in z)
            else:z=()
            if z not in table:
                i=len(self.rows);table[z]=i
                D=sum(w for p,w in z);groups=defaultdict(list)
                for p,w in z:self.inv[p].append((i,w));groups[w].append(p)
                sparse=[];dense=[];cost=0
                for w,ids in groups.items():
                    a=words(ids[-1]+1)
                    if a<=len(ids):
                        b=bytearray(bytes_n(ids[-1]+1))
                        for p in ids:mark(b,p)
                        dense.append((w,int.from_bytes(b,"little")));cost+=a
                    else:sparse.extend((p,w)for p in ids);cost+=len(ids)
                self.rows.append((z,D,tuple(sparse),tuple(dense),cost))
                self.records+=len(z)*2+len(sparse)+sum(words(m.bit_length())for w,m in dense)+1
            self.gid.append(table[z])
            B.take(len(I)+1,r=self.records+len(self.gid))
        self.full_est=words(P)+sum(r[4]for r in self.rows)
    def full(self,S,B):
        b=S.to_bytes(bytes_n(self.P),"little");v=[]
        for z,D,sparse,dense,cost in self.rows:
            n=sum(w for p,w in sparse if present(b,p))+sum(w*(S&m).bit_count()for w,m in dense)
            v.append(n);B.take(cost+1,r=self.records+len(v)+len(b))
        return tuple(v)
    def delta(self,old,S,V,B):
        if old==S:return V,(),"reused"
        diff=old^S;ids=tuple(changed_indices(diff,self.P));est=words(self.P)+sum(len(self.inv.get(p,()))for p in ids)
        B.take(words(self.P)+len(ids),r=self.records+len(ids))
        if est>=self.full_est:
            U=self.full(S,B);return U,tuple(i for i,(a,b)in enumerate(zip(V,U))if a!=b),"full"
        b=S.to_bytes(bytes_n(self.P),"little");u=list(V);dirty=set()
        for p in ids:
            s=1 if present(b,p)else -1
            for i,w in self.inv.get(p,()):u[i]+=s*w;dirty.add(i);B.take()
        return tuple(u),tuple(sorted(i for i in dirty if u[i]!=V[i])),"delta"
    def read(self,V):
        a=tuple(F(v,r[1])if r[1]else F(0)for v,r in zip(V,self.rows))
        return tuple(a[i]for i in self.gid)

class Compiler:
    """Input-only execution planner; raw scoring remains separate.
    replays declared by caller, not a learned prior. Candidate accepts PAC1 Model.
    """
    def __init__(self,D,*,replays=1,B=None,enable=("bits","prefix","balanced"),force_prepare=False):
        B=B or Budget();self.B=B;self.D=D;self.paths=D.paths;self.P=len(D.paths)
        self.keys={x:i for i,x in enumerate(D.keys)};self.direct_est=sum(map(len,self.paths))+self.P
        self.dags={};self.bits=None;self.refused=[]
        self.occ=Occupancy(D.obs,self.P,B)
        # For single direct query, no amortized alternative compilation.
        self.prep_skipped=[]
        if type(replays)!=int or replays<1:raise ValueError("declared replay horizon")
        if replays>1 or force_prepare:
            # Every optional plan must scan the input tokens; if already charged
            # alternative work plus this lower cost exhausts ALL possible direct
            # work saving over the declared horizon, no extra plan can pay in
            # this named work objective. This is not a wall-time guarantee.
            optional_start=B.work
            for mode in enable:
                if not force_prepare and B.work-optional_start+sum(map(len,self.paths))>=replays*self.direct_est:
                    self.prep_skipped.append((mode,"named full-horizon upper"));break
                try:
                    if mode=="bits":P=BitSchedule(self.paths,B)
                    else:P=ActionDAG(self.paths,mode,B)
                    B.take(0,r=self.occ.records+sum(d.records for d in self.dags.values())+(self.bits.records if self.bits else 0)+P.records)
                    if mode=="bits":self.bits=P
                    else:self.dags[mode]=P
                except Refused as e:self.refused.append((mode,str(e)));break
        self.compiled_records=self.occ.records+sum(d.records for d in self.dags.values())+(self.bits.records if self.bits else 0)
        self.current=None;self.candidate=None
    def encode(self,A):
        out={}
        for k,a in A.items():
            if type(a)!=int or a not in (1,2,3):raise ValueError("PAC1 map")
            if k in self.keys:out[self.keys[k]]=a
        return out
    def run(self,M,B=None,force=None):
        """Return exact occupancy per observation; candidate only on full success.
        force for controls; auto normally chooses least named bound.
        """
        B=B or self.B;self.candidate=None
        A=self.encode(M.actions);old=self.current
        changed=A.copy() if old is None else {k:A.get(k,0)for k in A.keys()|old["A"].keys()if A.get(k,0)!=old["A"].get(k,0)}
        plans=[(self.direct_est,"direct",None)]
        if old is not None and not changed and force is None:plans=[(0,"reuse",None)]
        else:
            for name,d in self.dags.items():
                if old is not None and old["dag"]==name and old["v"] is not None:
                    plans.append((d.estimate_delta(changed),name+"-delta",None))
                plans.append((len(d.node)+self.P,name+"-full",None))
            if self.bits is not None:
                p,w=self.bits.plan(A,B);plans.append((w,"bits",p))
        if force is not None:
            c=[x for x in plans if x[1]==force]
            if not c:raise Refused("unavailable forced route")
            cost,mode,p=c[0]
        else:cost,mode,p=min(plans,key=lambda x:(x[0],x[1]))
        name=None;v=None;delta=None
        if mode=="reuse":S=old["S"];name=old["dag"];v=old["v"]
        elif mode=="direct":S=direct(self.paths,A,B)
        elif mode=="bits":S=self.bits.execute(p,B)
        elif mode.endswith("-full"):
            name=mode[:-5];v,S=self.dags[name].full(A,B)
        elif mode.endswith("-delta"):
            name=mode[:-6];v=old["v"];delta,S=self.dags[name].delta(v,old["S"],changed,B)
        else:raise AssertionError("route")
        if old is None:
            N=self.occ.full(S,B);dirty=tuple(range(len(N)));oroute="full"
        else:N,dirty,oroute=self.occ.delta(old["S"],S,old["N"],B)
        E=self.occ.read(N);wire=M.wire();T=tuple(M.tickets);bits=M.bits;base=bytes(M.base)
        if wire!=base and (type(bits)!=int or bits<1 or len(T)!=self.D.C or any(type(x)!=int or x<0 for x in T) or not 0<sum(T)<1<<bits):raise ValueError("proper overlay")
        self.candidate=dict(A=A,S=S,N=N,E=E,dag=name,v=v,delta=delta,wire=wire,T=T,bits=bits,base=base,
                            route=mode,plans=tuple((a,b)for a,b,p in plans),occupancy_route=oroute,dirty=dirty)
        return E
    def commit(self):
        C=self.candidate
        if C is None:raise Refused("no successful candidate")
        if C["delta"] is not None:
            # Only now mutate old cached node bytes.
            for i,a in C["delta"].items():C["v"][i]=a
            C["delta"]=None
        self.current=C;self.candidate=None
    def factors(self):
        """Exact conditional likelihood factors (not full renewal likelihood)."""
        C=self.candidate
        if C is None:raise Refused("no candidate")
        off=C["wire"]==C["base"]
        D=1 if off else 1<<C["bits"];K=sum(C["T"])if not off else 0
        return tuple((F(1)if off else 1+e*F(C["T"][y]/B[y]-K,D),n)
                     for (B,y,I,n),e in zip(self.D.obs,C["E"])),len(C["wire"])-len(C["base"])
    def laws(self):
        """Actual proper raw answer class law for downstream NSL compiler."""
        C=self.candidate
        if C is None:raise Refused("no candidate")
        off=C["wire"]==C["base"]
        if off:return tuple(B for B,y,I,n in self.D.obs)
        D=1<<C["bits"];K=sum(C["T"])
        return tuple(tuple((1-e*F(K,D))*v+e*F(k,D)for v,k in zip(B,C["T"]))
                     for (B,y,I,n),e in zip(self.D.obs,C["E"]))
    def paid(self,bit_cap=None):
        """Optional exact counted product with explicit arbitrary-limb cap.
        Does NOT certify raw renewal score."""
        factors,fee=self.factors();P=F(1)
        for q,n in factors:
            if q<=0:raise ValueError("factor")
            if bit_cap is not None and P.numerator.bit_length()+P.denominator.bit_length()+n*(q.numerator.bit_length()+q.denominator.bit_length())>bit_cap:raise Refused("exact product bits")
            P*=q**n
        if fee<0:raise ValueError("negative extension")
        if bit_cap is not None and P.denominator.bit_length()+8*fee>bit_cap:raise Refused("fee bits")
        return P/F(1<<(8*fee))
