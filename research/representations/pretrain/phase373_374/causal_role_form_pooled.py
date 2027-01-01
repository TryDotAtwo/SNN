"""Exact shared residual product execution for causal role/form law.

Consumes audited immutable positive form/identity residual pools. One
memo across ALL prior root pairs, persistent target-independent
denominator residuals across append-only donor births. Prefix query
reuses denominator as soon as its observed prefix is fully consumed.

Root weights aggregate before product; independent donor draws incl
same donor. Append updates old/new cross terms only, same matched
original-form output law. No source run or quality claim. Numeric or
marked pool semantics supplied by owner; changed weighted View needs
a NEW kernel, never stale numeric cache.
"""
from collections import defaultdict
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from causal_role_form_dag import Donor,STOP
from causal_role_form_memory import Engine,Step,_get

class Cache:
    """Reclaimable exact memo, no cache entry is semantic state."""
    def __init__(self,L,cap=None):
        if cap is not None and(type(cap)is not int or cap<0):raise ValueError("actual cache cell admission")
        self.L=L;self.cap=cap;self.H=Arena(L);self.D={};self.hits=0;self.visits=0;self.evictions=0
    def clear(self):
        if self.D:self.evictions+=1
        self.D.clear();self.H.close()
    def get(self,k):
        self.visits+=1
        if k in self.D:self.hits+=1;return self.D[k]
        return None
    def put(self,k,v,n):
        if k in self.D:return
        if self.cap is not None and n>self.cap:return
        if self.cap is not None and self.H.n+n>self.cap:self.clear()
        try:self.H.add(n);self.D[k]=v
        except Refused:
            # Optional named memo admission only. A work/deadline
            # refusal still propagates from actual arithmetic/work.
            self.clear()

class Kernel:
    """Actual immutable node IDs, old nodes unchanged under append.
    For weighted edited View use new Kernel; no revision reuse after
    mutating existing node/arc probability (not a valid Pool append).
    """
    def __init__(self,F,I,D,A,*,owner_certified=False,cache_cells=None):
        if owner_certified is not True or F.side!="form"or I.side!="identity"or F.A is not A or I.A is not A or D.L is not A.L:raise ValueError("actual same positive residual pool law")
        F._check();I._check();self.F=F;self.I=I;self.D=D;self.A=A;self.L=A.L;self.den=Cache(self.L,cache_cells);self.trans=Cache(self.L,cache_cells);self.cache_cells=cache_cells;self.valid=True
    def shed(self):self.den.clear();self.trans.clear()
    def close(self):self.valid=False;self.shed()
    def _transfer(self,w,q):
        # Lazily materialize only demanded entries of the exact
        # segment transfer function, not every DFA start state.
        k=w,q;T=self.trans.get(k)
        if T is not None:return T
        for b in w:
            self.L.charge();q=self.D.rows[q][b]
            if q<0:q=-1;break
        self.trans.put(k,q,3+len(w));return q
    def mass(self,u,v,prefix=(),*,_memo=None):
        if not self.valid or not self.F.valid or not self.I.valid or not 0<=u<len(self.F.nodes)or not 0<=v<len(self.I.nodes):raise ValueError("actual live residual root")
        self.F._check();self.I._check();p=tuple(prefix)
        if any(type(x)is not int or not 0<=x<=STOP for x in p):raise ValueError("actual raw extended prefix")
        A=self.A;L=self.L;D=self.D;X=self.F.nodes;Y=self.I.nodes;N=len(p);own=_memo is None;Q=Cache(L,self.cache_cells)if own else _memo;H=Arena(L)
        try:
            H.add(1+4*(len(X)+len(Y))+N)
            def memo(k,t,call):
                C=self.den if t==N else Q;key=k if t==N else k+(t,);z=C.get(key)
                if z is None:z=call();C.put(key,z,3+len(key))
                return z
            def emit(w,q,t):
                # Exact segment transfer and raw prefix compatibility,
                # shared across identical pooled literal/identity words.
                L.charge(1+min(len(w),N-t));m=min(len(w),N-t)
                if any(w[i]!=p[t+i]for i in range(m)):return None
                q=self._transfer(w,q)
                return None if q<0 else(q,t+m)
            def end(term,q,t):
                f,d=term
                if not D.finish(q,f,d):return False
                z=D.term(f,d);m=min(len(z),N-t);L.charge(1+m)
                return t+m==N and all(z[i]==p[t+i]for i in range(m))
            def form(x,y,q,t):
                def calc():
                    L.charge();a=X[x];z=A.zero
                    if a.stop[1]and Y[y].tail[1]and end(a.term,q,t):z=A.mul(a.stop,Y[y].tail)
                    for e in a.arcs:
                        if e.sig is None:
                            h=emit(e.word,q,t);w=A.zero if h is None else form(e.dest,y,*h)
                        else:w=match(e.dest,e.sig,y,q,t)
                        if w[1]:z=A.add(z,A.mul(e.mass,w))
                    return z
                return memo((0,x,y,q),t,calc)
            def match(dest,sig,y,q,t):
                def calc():
                    L.charge();z=A.zero
                    for e in Y[y].arcs:
                        if e.sig is None:w=match(dest,sig,e.dest,q,t)
                        elif e.sig==sig:
                            h=emit(e.word,q,t);w=A.zero if h is None else form(dest,e.dest,*h)
                        else:continue
                        if w[1]:z=A.add(z,A.mul(e.mass,w))
                    return z
                # Left incoming physical arc weight multiplies outside;
                # equal requested signature+actual continuation shares.
                return memo((1,dest,sig,y,q),t,calc)
            try:return form(u,v,D.start,0)
            except RecursionError as e:raise Refused("actual pooled residual query stack")from e
        finally:
            if own:Q.clear()
            H.close()
    def prefix(self,prefix,F=None,I=None):
        """All unique actual form/identity root masses, not path pairs
        or separate pair memo. Caller-owned root tables optional."""
        A=self.A;F=self.F.root_masses()if F is None else F;I=self.I.root_masses()if I is None else I
        z=A.zero;Q=Cache(self.L,self.cache_cells);p=tuple(prefix)
        try:
            for u,a in F.items():
                for v,b in I.items():
                    w=self.mass(u,v,p,_memo=Q)
                    if w[1]:z=A.add(z,A.mul(A.mul(a,b),w))
            return z
        finally:Q.clear()
    def receipt(self):return dict(den_entries=len(self.den.D),den_hits=self.den.hits,den_visits=self.den.visits,den_evictions=self.den.evictions,transfer_entries=len(self.trans.D),transfer_hits=self.trans.hits,transfer_visits=self.trans.visits,transfer_evictions=self.trans.evictions,named=self.den.H.n+self.trans.H.n)

class Accumulator:
    """Positive append-only actual root measure and same-pair direct
    original word control. Root additions may have arbitrary positive
    independent form/identity donor tickets; no renormalization until
    terminal language consumer. Fixed old roots never change weight.
    """
    def __init__(self,K):
        self.K=K;self.A=K.A;self.L=K.L;self.H=Arena(self.L);self.F={};self.I={};self.W=defaultdict(dict);self.control={};self.total=self.A.zero;self.tokens=set();self.valid=True;self.has_stop=False
    def close(self):
        self.valid=False;self.F.clear();self.I.clear();self.W.clear();self.control.clear();self.tokens.clear();self.H.close()
    def _put(self,D,k,w,c):
        A=self.A
        if not w[1]:return
        if k not in D:self.H.add(c);D[k]=w
        else:D[k]=A.add(D[k],w)
    def add(self,x,y):
        if not self.valid or x.token!=y.token or x.token in self.tokens or x not in self.K.F.roots or y not in self.K.I.roots:raise ValueError("actual new paired independent donor roots")
        A=self.A;u,v=x.state,y.state;a,b=x.weight,y.weight;word=(*x.word[0],*self.K.D.term(*x.word[1:]))
        try:
            # All old/new cross terms plus self; both same state IDs
            # and distinct source donor IDs preserve actual multiplicity.
            z=A.zero
            for j,q in self.I.items():z=A.add(z,A.mul(q,self.K.mass(u,j)))
            z=A.mul(a,z);s=A.mul(A.mul(a,b),self.K.mass(u,v));self._put(self.control,word,A.add(z,s),3+len(word));delta=A.add(z,s)
            for i,q in self.F.items():
                w=A.mul(b,self.K.mass(i,v))
                if not w[1]:continue
                delta=A.add(delta,A.mul(q,w))
                for raw,c in self.W[i].items():self._put(self.control,raw,A.mul(c,w),3+len(raw))
            self._put(self.F,u,a,3);self._put(self.I,v,b,3)
            if u not in self.W:self.H.add(2)
            self._put(self.W[u],word,a,3+len(word));self.total=A.add(self.total,delta);self.H.add(1);self.tokens.add(x.token);self.has_stop|=x.word[1]
        except BaseException:self.valid=False;raise
    def mass(self,prefix,*,direct=False,complete=False):
        if not self.valid:raise ValueError("actual live pooled cumulative law")
        p=tuple(prefix);A=self.A
        if not p:return self.total
        if not self.has_stop and STOP in p:return A.zero
        if not direct:return self.K.prefix(p,self.F,self.I)
        if complete:return _get(self.control,p,A)
        z=A.zero
        for q,w in self.control.items():
            self.L.charge(1+len(p))
            if len(p)<=len(q)and q[:len(p)]==p:z=A.add(z,w)
        return z

class PooledEngine(Engine):
    """Exact alternative execution of SAME decoded CSF1 law. Source
    role/form path graphs quotient actual suffix states; no projected
    output materialization. Root/denominator updates incremental.
    """
    def __init__(self,M,A,source_token,*,owner_certified=False,delimiters=None,marks=False,cache_cells=None,editable=False):
        if type(editable)is not bool or editable and not marks:raise ValueError("actual marked editable residual route")
        self.cache_cells=cache_cells;self.editable=editable;self.Fpool=self.Ipool=self.K=self.S=None
        super().__init__(M,A,source_token,owner_certified=owner_certified,delimiters=delimiters,marks=marks)
    def _clear(self,initial=False):
        from causal_role_form_pool import Pool
        if not initial:
            for k,v in self.K.receipt().items():
                if k.endswith(("_hits","_visits","_evictions")):self.stats[k+"_completed_epochs"]=self.stats.get(k+"_completed_epochs",0)+v
            self.S.close();self.K.close();self.Fpool.close();self.Ipool.close();self.H.close();self.R.reset();self.epoch+=1
        self.H=Arena(self.L);self.donors=[];self.words={};self.table={};self.control={};self.products=[];self.total=self.A.zero;self.ordinal=0;self.frame=None
        self.Fpool=Pool(self.A,"form",editable=self.editable,role_token=self.M.role.wire(),owner_certified=True);self.Ipool=Pool(self.A,"identity",editable=self.editable,role_token=self.M.role.wire(),owner_certified=True)
        self.K=Kernel(self.Fpool,self.Ipool,self.D,self.A,owner_certified=True,cache_cells=self.cache_cells);self.S=Accumulator(self.K)
    def close(self):
        self.valid=False
        for x in(self.S,self.K,self.Fpool,self.Ipool):
            if x is not None:x.close()
        self.S=self.K=self.Fpool=self.Ipool=None
        self.donors=[];self.words={}
        if self.H is not None:self.H.close();self.H=None
        if self.R is not None:self.R.close();self.R=None
        if self.D is not None:self.D.close();self.D=None
    def _append(self,E):
        A=self.A;L=self.L
        def donor():
            with self.R.bank()as B:return Donor(B,self.M.role,self.M.context(E),E.body,E.final,E.delimiter,(self.token,self.epoch,self.ordinal),A,marks=self.marks,exact=True,project=False)
        try:X=donor()
        except Refused as e:
            if str(e)!="retained vector cells"or not self.R.valid or not(self.K.den.D or self.K.trans.D):raise
            self.K.shed();X=donor()
        try:
            f0,i0=len(self.Fpool.nodes),len(self.Ipool.nodes);x=self.Fpool.add(X);y=self.Ipool.add(X);self.stats["donors"]+=1;self.stats["arcs"]+=X.arcs
            for k,P,j in (("form",self.Fpool,f0),("identity",self.Ipool,i0)):
                self.stats[k+"_states_peak"]=max(self.stats.get(k+"_states_peak",0),len(P.nodes));self.stats[k+"_new_states"]=self.stats.get(k+"_new_states",0)+len(P.nodes)-j
            self.stats["unique_form_roots_peak"]=max(self.stats.get("unique_form_roots_peak",0),len(self.S.F)+int(x.state not in self.S.F));self.stats["unique_identity_roots_peak"]=max(self.stats.get("unique_identity_roots_peak",0),len(self.S.I)+int(y.state not in self.S.I))
            self.S.add(x,y);self.total=self.S.total;self.H.add(1);self.donors.append(x.token);self._put(self.words,tuple(E.word),A.one,payload=len(E.word))
            self.stats["donor_peak"]=max(self.stats["donor_peak"],len(self.donors))
        finally:X.close()
        self.stats["atoms_born"]+=self.R.commit(0,E.body)
    def prefix_mass(self,prefix,*,direct=False,complete=False):
        self._check();return self.S.mass(prefix,direct=direct,complete=complete)
    def receipt(self):
        return dict(super().receipt(),form_pool=self.Fpool.receipt(),identity_pool=self.Ipool.receipt(),kernel=self.K.receipt(),scope="same CSF1 positive pooled exact residual execution")

