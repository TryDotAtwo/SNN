"""Exact source-only acquisition reuse for actual dynamic_clause_acquire.Catalog.

Preserve the original query request order and interleaved first physical
definition IDs, complete source minimal witnesses and whole CP authority.
A proof table depends on actual argument tuple, not requested symbol or
goal definition; transport hypergraph depends only arity and source rows.
Cache only known remaining actual requests, drop at last use/refusal.
No parser/answer input or changed candidate grammar.
"""
from collections import defaultdict,Counter,deque
from itertools import product,permutations,combinations
from dynamic_clause_acquire import Catalog,Input,goal,fact,transport
from dynamic_clause_memory import Execution,Ref
from joint_latent_parse import Refused as ParseRefused
from predictive_state_operations import Refused
def ibytes(x):return max(1,(x.bit_length()+7)//8)

def raw_reads(r,row):
    # Actual Ref.value evaluates all declared argument Refs. Completed
    # uses its delimiter PORT directly (not a second nested read).
    k=r.kind
    if k in(4,5):yield k,row[r.argument]
    elif k==6:yield k,row[r.argument],row[r.args[0].argument]
    elif k==7:yield k,r.argument
    elif k==3:
        for a in r.args:yield from raw_reads(a,row)

class RowExecution(Execution):
    """Pure actual owner raw reads, repeated known Ref demand in
    this immutable source row only. No refusal cached. Maximum output
    contract identical for all calls in this acquisition (None)."""
    def __init__(self,bank,context,R,row,L):
        super().__init__(bank,context);self.L=L;self.rem=Counter();self.cache={};self.held=0;self.meta=0;self.hits=0
        try:
            for r in R:
                for k in raw_reads(r,row):
                    L.charge()
                    if k not in self.rem:
                        n=3+sum(len(x)if type(x)is bytes else ibytes(x)for x in k)
                        L.take(n);self.meta+=n
                    self.rem[k]+=1
        except ParseRefused:
            self.rem.clear();L.release(self.meta);self.meta=0
    def close(self):
        self.cache.clear();self.rem.clear();self.L.release(self.held+self.meta);self.held=self.meta=0
    def get(self,k,call,L,max_output):
        if L is not self.L or max_output is not None:
            # Caller changed resource contract: no cache substitution.
            return call()
        L.charge(1+sum(len(x)if type(x)is bytes else 1 for x in k[1:]))
        left=self.rem.get(k,0)
        if left:self.rem[k]=left-1
        v=self.cache.get(k)
        if v is not None:
            x,n=v;self.hits+=1
            if left<=1:del self.cache[k];L.release(n);self.held-=n
            return x
        try:x=call()
        except ParseRefused as e:
            if not self.held or e.args!=("retained vector cells",):raise
            self.close();left=0;x=call() # pure same operation; spent work retained
        if left>1:
            n=3+sum(len(x)if type(x)is bytes else ibytes(x)for x in k)+len(x)
            if n<=L.cells-L.live:
                L.take(n)
                try:self.cache[k]=(x,n);self.held+=n
                except BaseException:L.release(n);raise
        return x
    def raw_span(self,w,prefix,L,max_output):
        return self.get((5 if prefix else 4,w),lambda:super(RowExecution,self).raw_span(w,prefix,L,max_output),L,max_output)
    def completed(self,w,d,L,max_output):
        return self.get((6,w,d),lambda:super(RowExecution,self).completed(w,d,L,max_output),L,max_output)
    def prior(self,j,L,max_output):
        return self.get((7,j),lambda:super(RowExecution,self).prior(j,L,max_output),L,max_output)
    def apply(self,i,args,L=None,max_output=None):
        try:return super().apply(i,args,L,max_output)
        except ParseRefused as e:
            if not self.held or L is not self.L or e.args!=("retained vector cells",):raise
            self.close();return super().apply(i,args,L,max_output)

def members(m):
    while m:
        g=m&-m;yield g.bit_length()-1;m^=g

def bit(j,L):
    if L.bits is not None and j+1>L.bits:raise ParseRefused("actual packed proof-mask limb admission")
    return 1<<j

def mask_cells(m):return 1+ibytes(m)
def indexes(V):
    D=defaultdict(list)
    for i,x in enumerate(V):D[x].append(i)
    return {k:tuple(v)for k,v in D.items()}

class ReuseCatalog(Catalog):
    """Same acquisition semantics and physical definition wire order
    as owner on every completed frame. Resource schedule/receipt differs;
    a refused incomplete route is never treated as complete."""
    def _intern(self,p,x,outer):
        # Same owner physical ID/cost insertion. Pre-admit its actual
        # additional record with all current derived cache/scratch live.
        if (p,x) not in self.ids:self.charge(outer+4+len(x.wire(self.M.P.sigs[p])))
        return self.intern(p,x)
    def _requests(self,Q,C,sizes,allow_nullary,scratch):
        R=[];seen=set();held=0
        for p,N,v in Q:
            for n in sizes:
                if n==0 or n==1 and not allow_nullary:continue
                for J in permutations(range(len(C)),n):
                    X=tuple(C[j]for j in J);A=tuple(tuple(i for i,u in enumerate(v)if u==x)for x in X)
                    for K in product(*A):
                        self.charge(w=1+n);q=goal(N[K[0]],tuple(N[j]for j in K[1:]));k=(p,q,X)
                        if k in seen:continue
                        z=4+len(X)+sum(map(len,X))+len(q.wire(self.M.P.sigs[p]))
                        self.charge(scratch+held+z);held+=z;seen.add(k);R.append(k)
        # Charge actual known remaining-query index (conservative raw
        # refs; no guessed future call distribution).
        names=defaultdict(Counter);arity=Counter()
        for p,q,X in R:names[X[1:]][X[0]]+=1;arity[len(X)-1]+=1
        z=sum(3+sum(map(len,a))+sum(2+len(n)for n in D)for a,D in names.items())+2*len(arity)
        self.charge(scratch+held+z);held+=z
        self.stats["actual_unique_query_requests"]+=len(R)
        self.stats["actual_unique_argument_charts"]+=len(names)
        self.stats["actual_unique_transport_arities"]+=len(arity)
        return R,names,arity,held
    def _stream(self,f,Q,C,sizes,allow_nullary,S,scratch):
        # Exact owner query enumeration over already extracted values.
        # Used before any request-plan definition insertion on refusal.
        seen=set()
        for p,R,v in Q:
            for n in sizes:
                if n==0 or n==1 and not allow_nullary:continue
                for J in permutations(range(len(C)),n):
                    X=tuple(C[j]for j in J);A=tuple(tuple(i for i,u in enumerate(v)if u==x)for x in X)
                    for K in product(*A):
                        self.charge(w=1+n);q=goal(R[K[0]],tuple(R[j]for j in K[1:]));gid=self.intern(p,q);key=(gid,X)
                        if key in seen:continue
                        seen.add(key);self.charge(scratch+sum(2+len(x)for g,x in seen));self._proofs(f,gid,X,S,scratch)
    def observe(self,I,*,source_fields,query_fields,all_subsets=False,allow_nullary=False):
        try:return self._observe(I,source_fields=source_fields,query_fields=query_fields,all_subsets=all_subsets,allow_nullary=allow_nullary)
        except BaseException:self.complete=False;raise
    def _observe(self,I,*,source_fields,query_fields,all_subsets=False,allow_nullary=False):
        if not isinstance(I,Input)or len(I.DB)!=len(self.refs):raise ValueError("actual complete canonical input frame")
        f=len(self.frames);self.charge(1);self.rec+=1;self.frames.append(I.token);self.stats["frames"]+=1;S=[];Q=[];scratch=0
        for p,(rows,R,F0)in enumerate(zip(I.DB,self.refs,self.fields)):
            if not R:continue
            src=bool(F0&set(source_fields));qry=bool(F0&set(query_fields))
            if src and qry:raise ValueError("actual distinct source/query routes")
            if not(src or qry):continue
            for row in rows:
                B=RowExecution(self.M.span,I.context,R,row,self.L)
                try:v=tuple(r.value(row,B,self.L)for r in R)
                finally:self.stats["raw_read_memo_hits"]+=B.hits;B.close()
                scratch+=3+len(v)+sum(map(len,v));self.charge(scratch,w=1+sum(map(len,v)))
                (S if src else Q).append((p,R,v))
        C=I.copies;k=len(C);sizes=range(1,k+1)if all_subsets else(k,)
        # Planning has no physical definition/witness mutation, so a
        # resource refusal can stream same extracted records.
        failed=False
        try:R,names,arity,req=self._requests(Q,C,sizes,allow_nullary,scratch)
        except (Refused,ParseRefused):failed=True
        if failed:
            self.stats["request_plan_refusals"]+=1;return self._stream(f,Q,C,sizes,allow_nullary,S,scratch)
        if not R:return
        if len(R)==len(names)==len(arity):
            # Known no cross-request table/graph reuse.
            outer=scratch+req
            for p,q,X in R:self._proofs(f,self._intern(p,q,outer),X,S,outer)
            return
        try:self.charge(scratch+req+sum(3*len(v)+sum(map(len,v))for p,N,v in S),w=sum(len(v)for p,N,v in S))
        except (Refused,ParseRefused):
            for p,q,X in R:self._proofs(f,self._intern(p,q,scratch+req),X,S,scratch+req)
            return
        J=tuple(indexes(v)for p,N,v in S);iv=sum(2+len(w)+len(a)for D in J for w,a in D.items())
        outer=scratch+req+iv;graphs={};tables={};cache=0
        for p,q,X in R:
            self.charge(outer+cache);gid=self._intern(p,q,outer+cache);name=X[0];args=X[1:];n=len(args)
            N=names[args];N[name]-=1;arity[n]-=1
            if self.L.bits is not None and gid+1>self.L.bits:
                self._proofs(f,gid,X,S,outer+cache)
                if not any(N.values())and args in tables:_,s0=tables.pop(args);cache-=s0
                if not arity[n]and n in graphs:_,s0=graphs.pop(n);cache-=s0
                continue
            T=tables.get(args)
            if T is None:
                G=graphs.get(n);failed=False
                try:D,H,dc,hc=self._table(args,S,J,G,outer+cache)
                except (Refused,ParseRefused):failed=True
                if failed:
                    # No witness from incomplete table. Definitions
                    # already interned retain actual prefix ordering.
                    # Drop optional caches after failed stack unwinds.
                    G=None;tables.clear();graphs.clear();cache=0;self.stats["proof_table_refusals"]+=1
                    self._proofs(f,gid,X,S,outer);continue
                self.stats["actual_proof_tables_built"]+=1
                if G is not None:self.stats["transport_graph_hits"]+=1
                else:self.stats["actual_transport_graphs_built"]+=1
                self._emit(f,gid,D.get(name,()),outer+cache+dc+hc)
                if G is None and arity[n]>0:
                    try:self.charge(outer+cache+dc+hc)
                    except (Refused,ParseRefused):pass
                    else:graphs[n]=(H,hc);cache+=hc
                if any(N.values()):
                    z=sum(2+len(x)+sum(map(mask_cells,D.get(x,())))for x,c in N.items()if c)
                    try:self.charge(outer+cache+dc+hc+z)
                    except (Refused,ParseRefused):pass
                    else:
                        A={x:tuple(D.get(x,()))for x,c in N.items()if c}
                        tables[args]=(A,z);cache+=z
                del D,H;G=None
            else:
                A,z=T
                if name not in A:raise AssertionError("actual remaining demanded proof symbol")
                self.stats["proof_table_hits"]+=1;self._emit(f,gid,A[name],outer+cache)
                if not N[name]:
                    v=A.pop(name);k0=2+len(name)+sum(map(mask_cells,v));z-=k0;cache-=k0
                    if A:tables[args]=(A,z)
                    else:tables.pop(args);cache-=z
                del A;T=None
            if not arity[n]and n in graphs:
                H,z=graphs.pop(n);cache-=z;del H
        self.stats["known_reuse_request_frames"]+=1
    def _table(self,args,S,I,G,outer):
        """Owner _proofs closure split by actual dependencies.
        First graph build uses EXACT original interleaving of fact
        then transport intern calls per source row. Later every skipped
        transport is already interned, hence physical ID order unchanged.
        """
        n=len(args);D={};todo=deque();queued=set();dc=0;hc=0
        if G is None:R=[];E=defaultdict(list);seen=set()
        else:(R,E),_=G
        def hold(z=0,isgraph=False):
            nonlocal dc,hc
            self.charge(outer+dc+hc+max(0,z)); 
            if isgraph:hc+=z
            else:dc+=z
        if G is None:hold(3,True)
        def price(m):
            self.charge(w=1+m.bit_count());return sum(self.cost[i]for i in members(m))
        def put(v,m):
            A=D.get(v,());self.charge(w=1+m.bit_count()+len(A))
            if price(m)>self.clause_cap or any((q&m)==q for q in A):return
            self.charge(outer+dc+hc+mask_cells(m)+len(A)+1)
            K=[q for q in A if (q&m)!=m]
            hold(mask_cells(m)-sum(mask_cells(q)for q in A if (q&m)==m)+(2+len(v)if not A else 0))
            D[v]=K+[m]
            if v not in queued:queued.add(v);todo.append(v)
        for (p,N,V),J0 in zip(S,I):
            A=tuple(J0.get(x,())for x in args)
            for J in product(*A):
                for h,a in enumerate(V):
                    z=self._intern(p,fact(N[h],tuple(N[j]for j in J)),outer+dc+hc);put(a,bit(z,self.L))
            if G is not None:continue
            for h,a in enumerate(V):
                K=tuple(j for j in range(len(V))if j!=h)
                for k in range(1,len(K)+1):
                    if 1+(k+1)*(2+n)>self.clause_cap:break
                    for J in combinations(K,k):
                        b=tuple(V[j]for j in J)
                        if a in b:continue
                        z=self._intern(p,transport(N[h],tuple(N[j]for j in J),n),outer+dc+hc);r=(a,b,z)
                        if r in seen:continue
                        hold(4+2*len(b)+len(a)+sum(map(len,b)),True);seen.add(r);i=len(R);R.append(r)
                        for v in set(b):E[v].append(i)
        while todo:
            v=todo.popleft();queued.remove(v)
            for i in E.get(v,()):
                a,b,z=R[i];A=tuple(tuple(D.get(x,()))for x in b)
                for J in product(*A):
                    m=bit(z,self.L)
                    for q in J:m|=q
                    put(a,m)
        # Graph is private immutable after complete construction.
        return D,(R,E),dc,hc
    def _emit(self,f,gid,A,outer):
        for x in A:
            y=x|bit(gid,self.L);self.charge(outer,w=1+y.bit_count());m=frozenset(members(y))
            if self.price(m)>self.clause_cap:continue
            a=self.witness.get(m)
            if a is None:self.charge(outer+2+len(m));self.rec+=2+len(m);a=set();self.witness[m]=a
            if f not in a:self.charge(outer+1);self.rec+=1;a.add(f)
        self.stats["query_role_witnesses"]+=1

