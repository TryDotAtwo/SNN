"""Persistent exact descriptor preparation for actual native role field.

Same native_positive_prefix C ABI, no new parser/fit or probability
law. Global topology version and dense per-count-map Mass arena are
updated only from ACTUAL canonical owner before/after count deltas
after a complete field; ephemeral donor/copy maps rebuilt per field.
Field immutable pointer lease, no stale packet reuse. Dense cache
admission from actual named resource; original sparse compiler or
owner exact chart remains fallback when cache doesn't fit.
"""
import ctypes as C
from collections import Counter
from fractions import Fraction as F
from time import perf_counter
from predictive_state_operations import Refused
from role_capture_ppm import Adaptive,captures
from raw_typed_grammar import ANY
from role_capture_online import field_named
from native_positive_prefix import (J,B,Node,Edge,Mass,Map,Action,Raw,Byte,Lit,Comp,Atom,In,R,
    Builder,NativeField,dyad,ptr,guard_uint,NIL,GO,RAW,LIT,ATOM,STOP)

def size(t,n):return C.sizeof(t)*n
def nbytes(x):return max(1,(abs(x).bit_length()+7)//8)
def path(T,w):
    q=0;A=[0]
    for y in w:
        q=T.A[q][y];A.append(q)
    if T.terminal[q]!=w:raise ValueError("actual terminal trie identity")
    return A
def checked_map_counts(M):
    return (M.global_atoms,*M.atoms)
def expected_totals(M):
    return (M.global_total-1,*M.atotal)


def small_model_named(M,L):
    """Exact same listed model_named payload except persistent
    global/local atom dictionary and global trie (tracked delta)."""
    z=0
    for t,d in M.rows:
        for n in (*t,*d):L.integer(n);z+=8+nbytes(n)
    for n,m in M.length+M.copy:
        L.integer(n);L.integer(m);z+=16+nbytes(n)+nbytes(m)
    for C0 in M.byte:
        for y,n in C0.items():L.integer(n);z+=16+nbytes(n)
    for C0 in M.donors.values():
        for w,n in C0.items():L.integer(n);z+=16+len(w)+nbytes(n)
    for n in (*M.atotal,M.global_total):L.integer(n);z+=nbytes(n)
    return z

class Arena:
    """Cache owner for one actual deterministic Adaptive instance.

    Contract: all semantic updates go through commit(), using
    owner's actual captures/update. External mutation, restored
    model or changed grammar requires dropping/rebuilding cache.
    L.resident = caller OTHER named payload + arena.named; native
    field owned descriptors/output/old PPM charged separately.
    """
    def __init__(self,M,L,external=0):
        if type(M)is not Adaptive:raise Refused("actual deterministic monotone count-cache route")
        self.M=M;self.L=L;self.external=external;self.T=M.trie;self.C=checked_map_counts(M)
        self.atom_named=sum(16+len(w)+nbytes(n)for C0 in self.C for w,n in C0.items())
        self.trie_named=32*len(self.T.A)+16*sum(len(D)for D in self.T.A)
        self.model_bytes=small_model_named(M,L)+self.atom_named+self.trie_named
        self.index={id(C0):i for i,C0 in enumerate(self.C)}
        if len(self.index)!=len(self.C):raise Refused("actual distinct persistent count objects")
        self.strict=[{}for _ in self.C];self.total=[0]*len(self.C);self.strict_named=0
        self.ng=0;self.mass_nodes=0;self.stride=0;self.donor_cap=0;self.mass=None
        self.nodes=None;self.edges=None;self.eg=0;self.valid=True;self.active=False;self.pending=None;self.version=0
        self.stats=Counter();self.set_external(external)
        self.grow(len(self.T.A),0)
        for m,C0 in enumerate(self.C):
            for w,n in C0.items():
                if type(n)is not int or n<=0:raise ValueError("actual positive initial count")
                A=path(self.T,w);L.integer(n);self.add_total(m,n)
                L.check(1+len(A),kind="actual initial persistent count projection")
                for i in A[:-1]:self.incr_strict(m,i,n,encode=False)
                self.record(m,A[-1]).term=dyad(n)
            for i,n in self.strict[m].items():self.record(m,i).strict=dyad(n)
        self.check_totals();self.reprice()
    @property
    def named(self):
        return (0 if self.mass is None else C.sizeof(self.mass))+(0 if self.nodes is None else C.sizeof(self.nodes))+(0 if self.edges is None else C.sizeof(self.edges))+self.strict_named+sum(16+nbytes(x)for x in self.total)
    def set_external(self,n):
        if type(n)is not int or n<0:raise ValueError("actual other resident named payload")
        self.external=n;self.reprice()
    def reprice(self):
        self.L.at(self.external+self.model_bytes+self.named)
    def ready(self):
        if not self.valid:raise Refused("actual descriptor cache invalid; exact fallback/rebuild")
        if self.active or self.pending is not None:raise ValueError('actual outstanding native descriptor lease')
        if self.M.trie is not self.T or any(a is not b for a,b in zip(self.C,checked_map_counts(self.M)))or len(self.C)!=len(checked_map_counts(self.M)):
            raise ValueError("actual changed owner count/trie identities")
        self.reprice()
    def add_total(self,m,d):
        old=self.total[m];n=self.L.integer(old+d);k=nbytes(n)-nbytes(old)
        self.L.check(0,k,'actual persistent total limb growth');self.total[m]=n;self.L.resident+=k
    def check_totals(self):
        if tuple(self.total)!=expected_totals(self.M):raise ArithmeticError("actual persistent total delta mismatch")
    def record(self,m,i):
        return self.mass[m*self.stride+i]
    def incr_strict(self,m,i,d,encode=True):
        D=self.strict[m];old=D.get(i,0);n=self.L.integer(old+d)
        if n<old or d<=0:raise ValueError("actual monotone strict subtree delta")
        k=16+nbytes(n)if i not in D else nbytes(n)-nbytes(old)
        self.L.check(1,k,"actual changed persistent strict count")
        D[i]=n;self.strict_named+=k
        if encode:self.record(m,i).strict=dyad(n);self.stats['mass_rows_updated']+=1
        self.L.resident+=k
    def _ensure_mass(self,n,donor):
        if n<=self.stride and donor<=self.donor_cap:return
        L=self.L;p=len(self.C);s0=self.stride;d0=self.donor_cap
        # Doubling is only amortized capacity growth, not a model
        # threshold. If coexistence cannot fit, try actual need.
        s=max(n,s0);d=max(donor,d0);a=max(s,2*s0)if n>s0 else s0;b=max(d,2*d0)if donor>d0 else d0
        chosen=None
        for x,y in ((a,b),(s,d)):
            N=p*x+y
            if N>NIL:continue
            z=size(Mass,N)
            if L.resident+z<=L.cap:chosen=(x,y,N,z);break
        if chosen is None:raise Refused("actual dense persistent mass arena admission")
        x,y,N,z=chosen;L.check(p*self.mass_nodes,z,"actual persistent mass arena relocation")
        A=(Mass*N)()
        if self.mass is not None:
            for m in range(p):
                C.memmove(C.addressof(A)+size(Mass,m*x),C.addressof(self.mass)+size(Mass,m*s0),size(Mass,self.mass_nodes))
        self.mass=A;self.stride=x;self.donor_cap=y;self.stats["mass_reallocations"]+=1
        self.stats["mass_relocated_bytes"]+=size(Mass,p*self.mass_nodes);self.reprice()
    def _topology(self):
        T=self.T;n=len(T.A)
        if n==self.ng:return
        if n<self.ng:raise ValueError("actual monotone global trie extent")
        # Current owner's insertion only appends nodes and adds an
        # edge to a new node. No topology change at equal count;
        # new terminal marker at existing node changes mass only.
        e=sum(len(D)for D in T.A);guard_uint(n+1);guard_uint(e)
        z=size(Node,n+1)+size(Edge,e);self.L.check(n+e,z,"actual global trie topology rebuild")
        N=(Node*(n+1))();E=(Edge*e)();i=0
        for j,D in enumerate(T.A):
            N[j]=Node(i,len(D))
            for y,k in sorted(D.items()):
                if not j<k<n:raise ValueError("actual append-only global trie topology")
                E[i]=Edge(guard_uint(y,255),guard_uint(k));i+=1
        # Extra empty root for an actual empty ephemeral copy trie.
        N[n]=Node(e,0)
        self.nodes=N;self.edges=E;self.ng=n;self.eg=e;self.stats["topology_rebuilds"]+=1
        self.stats["topology_encoded_rows"]+=n+e;self.reprice()
    def grow(self,n,donor):
        self._ensure_mass(n,donor)
        self.L.check(len(self.C)*(n-self.mass_nodes),kind='actual newly admitted dense node cells')
        for m in range(len(self.C)):
            for i in range(self.mass_nodes,n):
                self.record(m,i).node=i # zero initialized, no fake tickets
        self.stats["new_zero_mass_cells"]+=len(self.C)*(n-self.mass_nodes);self.mass_nodes=n
        self._topology()
    def validate(self,A):
        """Actual field proper law, without rescanning unchanged
        global/local dictionaries. Exact totals maintained by owner
        update delta and compared to actual authoritative counters."""
        self.check_totals();L=self.L
        if not A.G.templates or A.G.templates[0]!=ANY or (A.j,0,0)not in A.A or not A.T or not A.K or min(A.T)<=0 or min(A.K)<=0 or sum(A.T)!=1 or sum(A.K)!=1:
            raise ValueError("actual proper mandatory fallback")
        def total(C0,t):
            if not C0:return 0
            if t==0:
                i=self.index.get(id(C0))
                if i is None or self.C[i]is not C0:raise ValueError("actual persistent role map binding")
                return self.total[i]
            L.check(len(C0),kind="actual ephemeral donor validation")
            if any(type(n)is not int or n<=0 for n in C0.values()):raise ValueError('actual positive donor count')
            for n in C0.values():L.integer(n)
            return sum(C0.values())
        for r,X in A.A.items():
            L.check(1+len(X.byte_counts),kind="actual dynamic role row validation")
            if not 0<X.hazard<1 or X.reserve<=0 or X.gcoef<=0 or min(X.acoef,X.dcoef)<0 or type(X.byte_escape)is not int or X.byte_escape<=0 or type(X.byte_total)is not int or any(type(n)is not int or n<=0 for n in X.byte_counts.values())or X.byte_total!=X.byte_escape+sum(X.byte_counts.values()):
                raise ValueError("actual normalized role byte/hazard")
            if X.reserve+X.gcoef*total(X.global_atoms,0)+X.acoef*total(X.atoms,0)+X.dcoef*total(X.donors,1)!=1:
                raise ValueError("actual normalized role atom/copy law")
    def _copy_topology(self,T):
        n=len(T.A);e=sum(len(D)for D in T.A)
        if n==1 and not e:return self.nodes,self.edges,self.ng+1,self.eg,0
        guard_uint(self.ng+n);guard_uint(self.eg+e);z=size(Node,self.ng+n)+size(Edge,self.eg+e)
        self.L.check(n+e,z,"actual ephemeral copy topology and bulk global prefix")
        N=(Node*(self.ng+n))();E=(Edge*(self.eg+e))()
        C.memmove(C.addressof(N),C.addressof(self.nodes),size(Node,self.ng))
        if self.eg:C.memmove(C.addressof(E),C.addressof(self.edges),size(Edge,self.eg))
        i=self.eg
        for j,D in enumerate(T.A):
            N[self.ng+j]=Node(i,len(D))
            for y,k in sorted(D.items()):
                if not 0<=k<n:raise ValueError("actual ephemeral copy trie child")
                E[i]=Edge(guard_uint(y,255),guard_uint(self.ng+k));i+=1
        self.stats["copy_topology_fields"]+=1;self.stats["bulk_global_topology_bytes"]+=size(Node,self.ng)+size(Edge,self.eg)
        return N,E,self.ng+n,self.eg+e,z
    def _donor_rows(self,A):
        """Exact ephemeral current-field donor maps. No stale
        source/query recipe or ID reuse. Global/local count arena
        not touched by this operation."""
        D={};rows=[];T=A.copy_trie;L=self.L
        for X in A.A.values():
            C0=X.donors;k=id(C0)
            if not X.dcoef or not C0 or k in D:continue
            start=len(rows);term={};strict={}
            # Actual nonzero prefix cells <= total prefix visits.
            visits=sum(1+len(w)for w in C0);bound=min(visits,len(T.A))
            total=L.integer(sum(C0.values()));limb=nbytes(total)
            L.check(visits,size(Mass,len(rows)+bound)+2*bound*(16+limb),'actual ephemeral donor projection')
            for w,n in C0.items():
                p=path(T,w);term[p[-1]]=L.integer(term.get(p[-1],0)+n)
                for i in p[:-1]:strict[i]=L.integer(strict.get(i,0)+n)
            for i in sorted(term.keys()|strict.keys()):
                rows.append(Mass(self.ng+i,0,dyad(term.get(i,0)),dyad(strict.get(i,0))))
            D[k]=(C0,start,len(rows)-start)
        return D,rows
    def prepare(self,j,prog,P,gate=F(1)):
        self.ready();L=self.L;self.version+=1;t=perf_counter()
        if j!=self.M.next_field:raise ValueError("actual ordered role field")
        A=self.M.snapshot(j);self.validate(A);snap=field_named(A,L);L.check(0,snap,"actual role field snapshot")
        # Temporarily account snapshot + actual ephemeral projection
        # through mass relocation; caller external unchanged.
        ext=self.external;self.set_external(ext+snap)
        try:
            donor,rows=self._donor_rows(A);rowbytes=size(Mass,len(rows))
            self.set_external(ext+snap+rowbytes)
            self.grow(self.ng,len(rows));base=len(self.C)*self.stride
            for i,r in enumerate(rows):self.mass[base+i]=r
            self.stats["ephemeral_mass_cells"]+=len(rows);del rows
            self.set_external(ext+snap)
            N,E,nn,ne,owned=self._copy_topology(A.copy_trie)
            self.set_external(ext+snap+owned)
            B0=Builder(len(prog.gates),L,gate);a,b=P.length[j];B0.raw_id(NIL,F(a,a+b),1,{},1)
            maps={};roles=tuple(A.A);I={r:i for i,r in enumerate(roles)}
            def comp(t,C0,q):
                if not q or not C0:return None
                key=t,id(C0)
                if key not in maps:
                    if t==0:
                        k=self.index.get(id(C0))
                        if k is None or self.C[k]is not C0:raise ValueError("actual persistent component")
                        row=Map(k*self.stride,self.ng,0,1)
                    else:
                        C1,f,n=donor[id(C0)]
                        if C1 is not C0:raise ValueError("actual ephemeral component")
                        row=Map(base+f,n,self.ng,int(n==len(A.copy_trie.A)))
                    maps[key]=B0.append(B0.map,row)
                return maps[key],q
            for g,v in zip(prog.starts,A.T):B0.action(0,GO,g,v)
            gate_role={P0+2*s+1:I[j,k,s]for k,P0 in enumerate(prog.starts)for s in range(len(A.G.templates[k].namespaces))}
            for i,x in enumerate(prog.gates):
                if x is None:continue
                k,w,g=x
                if k==0:B0.action(i,LIT,B0.literal(prog.words[w],g),F(1));continue
                X=A.A[roles[gate_role[i]]]
                B0.action(i,RAW,B0.raw_id(g,X.hazard,X.byte_escape,X.byte_counts,X.byte_total),X.reserve)
                comps=tuple(v for v in(comp(0,X.global_atoms,X.gcoef),comp(0,X.atoms,X.acoef))if v is not None)
                if comps:B0.action(i,ATOM,B0.atom_id((0,self.ng),g,comps),F(1))
                v=comp(1,X.donors,X.dcoef)
                if v is not None:B0.action(i,ATOM,B0.atom_id((self.ng,len(A.copy_trie.A)),g,(v,)),F(1))
            B0.action(prog.end,STOP,0,A.K[0])
            for w,p in zip(prog.delims[j],A.K[1:]):B0.action(prog.end,LIT,B0.literal(prog.words[w],0),p)
            out=Prepared(self,B0,A,N,E,nn,ne,base+sum(n for C0,f,n in donor.values()),snap+owned)
            self.stats['prepared_fields']+=1
            self.stats['prepare_seconds']+=perf_counter()-t
        finally:self.set_external(ext)
        self.pending=out;return out
    def commit(self,w,j):
        """Actual owner update once, then optional cache delta.
        On cache resource refusal the owner state remains completed;
        drop cache and use existing exact sparse/chart fallback."""
        self.ready();self.version+=1;L=self.L;t=perf_counter();ext=self.external;n0=len(self.T.A)
        # Same actual canonical capture parse as Adaptive.update.
        C0=tuple(captures(self.M.G,w,j));before={}
        for r,ns,v,a,b in C0:
            maps=[0]
            if self.M.policy.atom is not None:
                i=self.M._id(self.M.policy.atom,r)
                if i is not None:maps.append(i+1)
            for k in maps:before.setdefault((k,v),self.C[k].get(v,0))
        hold=sum(32+len(v)for k,v in before)+sum(40+len(v)for r,ns,v,a,b in C0)
        M=self.M
        vmax=max(M.global_total,*[sum(x.values())for x in M.byte],*[sum(x)for x in M.length+M.copy],*[sum(t)+sum(d)for t,d in M.rows])+len(w)+len(C0)+1
        L.integer(vmax);b=nbytes(vmax)
        growth=sum(3*(16+len(v)+b)+(64+b)*len(v)+6*b for r,ns,v,a,bb in C0)+b*sum(len(t)+len(d)for t,d in M.rows)
        dfore,dwork=M.donor_forecast(j)
        try:L.check(len(C0)+dwork,hold+growth+8*dfore,"actual owner post-field update and cache journal")
        except Refused:
            # Cache retention is optional, required actual model
            # update isn't. Drop cache before attempting smaller
            # owner route. Genuine time/work refusal still raises.
            self.invalidate();self.reprice()
            L.check(len(C0)+dwork,hold+growth+8*dfore,"actual owner update without cache")
        self.set_external(ext+hold)
        committed=False;reason=None;admitted=True
        try:
            try:M.update(w,j,C0)
            except BaseException:self.valid=False;raise # owner not safely committed
            committed=True
            # Owner's global/local dictionaries only change at
            # actual touched captures, no full per-field scan.
            changes=[]
            for (k,v),old in before.items():
                n=self.C[k].get(v,0);d=n-old
                if d<0:raise ArithmeticError("actual monotone owner count delta")
                if not d:continue
                self.atom_named+=16+len(v)+nbytes(n)if not old else nbytes(n)-nbytes(old)
                changes.append((k,v,n,d))
            n1=len(self.T.A)
            if n1<n0:raise ArithmeticError("actual monotone global topology")
            self.trie_named+=48*(n1-n0) # each new trie vertex + one edge
            self.model_bytes=small_model_named(M,L)+self.atom_named+self.trie_named
            try:self.reprice()
            except Refused:
                self.invalidate();self.reprice()
            if self.valid:
                try:
                    self.ready();self.grow(n1,0)
                    for k,v,n,d in changes:
                        p=path(self.T,v);L.integer(n);self.add_total(k,d)
                        self.record(k,p[-1]).term=dyad(n);self.stats["mass_rows_updated"]+=1
                        for i in p[:-1]:self.incr_strict(k,i,d)
                        self.stats["actual_changed_capture_maps"]+=1
                    self.check_totals();self.reprice()
                except (Refused,MemoryError):
                    # Cache optional; actual owner update complete.
                    self.invalidate();reason="cache resource refusal"
                except BaseException:self.invalidate();raise
            else:reason="cache evicted for required owner update"
        except (Refused,MemoryError)as e:
            if not committed:raise
            self.invalidate();reason="postcommit resource refusal";admitted=False
        except (ValueError,ArithmeticError)as e:
            if not committed:raise
            self.invalidate();reason="postcommit contract mismatch";admitted=False
        finally:
            # No fallible deadline after a committed owner update;
            # caller MUST consume owner_committed/next_field, never
            # retry the same field. Next execution checks resources.
            self.external=ext;L.resident=ext+self.model_bytes+self.named
        if not committed:raise AssertionError("actual owner commit status")
        if L.resident>L.cap or perf_counter()>=L.end or L.n>L.work:admitted=False
        self.stats["update_seconds"]+=perf_counter()-t
        if not self.valid:self.stats["cache_resource_refused"]+=1
        return dict(owner_committed=True,next_field=M.next_field,cache_valid=self.valid,
                    continuation_admitted=admitted,reason=reason)
    def invalidate(self):
        if self.active or self.pending is not None:raise ValueError('actual active/pending native field lease')
        self.valid=False;self.mass=None;self.nodes=None;self.edges=None;self.strict=[];self.strict_named=0
    def receipt(self):
        return dict(valid=self.valid,retained_named=self.named,model_named=self.model_bytes,global_nodes=self.ng,persistent_maps=len(self.C),mass_stride=self.stride,
            donor_capacity=self.donor_cap,stats=dict(self.stats))

class Prepared:
    """Dynamic actual arrays + borrowed persistent arena. Do not
    use stale Prepared with raw NativeField constructor; open()
    binds live version and leases immutable arrays until close."""
    def __init__(self,A,B0,snapshot,N,E,nn,ne,nmass,extra):
        self.arena=A;self.version=A.version;self.snapshot=snapshot;self.released=False
        L=A.L;offset=[0];actions=[]
        for Q in B0.A:actions.extend(Q);offset.append(len(actions))
        rows=((J,offset),(Action,actions),(Raw,B0.raw),(Byte,B0.byte),(Lit,B0.lit),(B,B0.words),
              (Map,B0.map),(Comp,B0.comp),(Atom,B0.atom))
        for t,x in rows:guard_uint(len(x))
        owned=sum(size(t,len(x))for t,x in rows)
        L.check(len(actions),B0.named+owned+8*len(actions),"actual dynamic descriptor assembly")
        D=tuple((t*len(x))(*x)if t is not B else(B*len(x)).from_buffer_copy(x)for t,x in rows)
        # Native In exact original order offsets/actions/raw/bytes/
        # lit/words/node/edge/map/mass/comp/atom.
        self.arrays=(*D[:6],N,E,D[6],A.mass,D[7],D[8])
        counts=(B0.ng,len(actions),len(B0.raw),len(B0.byte),len(B0.lit),len(B0.words),nn,ne,len(B0.map),nmass,len(B0.comp),len(B0.atom))
        for n in counts:guard_uint(n)
        self.input=In(*counts,*(ptr(x)for x in self.arrays));self.base=dyad(1-B0.gate);self.grammar=dyad(B0.gate)
        self.counts=counts;self.named=owned+extra
        self.full_descriptor_bytes=owned+size(Node,nn)+size(Edge,ne)+size(Mass,nmass)
    def open(self,lib,L,native_cap):
        if self.released or not self.arena.valid or self.arena.pending is not self or self.version!=self.arena.version or self.arena.active or L is not self.arena.L:
            raise ValueError("actual current immutable descriptor lease")
        return Lease(self,lib,L,native_cap)
    def release(self):
        if self.arena.active:raise ValueError("actual live descriptor lease")
        self.arrays=();self.input=None;self.base=None;self.grammar=None;self.snapshot=None;self.released=True
        if self.arena.pending is self:self.arena.pending=None

class Lease:
    def __init__(self,P,lib,L,cap):
        self.P=P;self.F=None;P.arena.active=True
        try:self.F=NativeField(lib,P,L,native_cap=cap)
        except BaseException:P.arena.active=False;raise
    def __enter__(self):return self.F
    def close(self):
        if self.F is not None:
            self.F.close();self.F=None;self.P.arena.active=False;self.P.release()
    def __exit__(self,*a):self.close()


def open_arena(M,L,external=0):
    """Optional cache constructor; on refusal restore actual
    caller named resident before exact fallback. Owner unchanged."""
    old=L.resident
    try:return Arena(M,L,external)
    except BaseException:L.resident=old;raise

