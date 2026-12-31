"""Exact resource-conditioned positive circuit across union of tied
prototype-weight supports with identical causal memory and templates.
Each primitive marked before row normalization; raw latent score J/Z."""
from dataclasses import replace
from collections import defaultdict,Counter
from bisect import bisect_right
from fractions import Fraction as F
from time import perf_counter
import pretrain_native_causal_recursive_20261231 as G
import pretrain_native_recursive_program_20261231 as R
import pretrain_native_resource_condition_20261231 as B
import pretrain_native_resource_circuit_20261231 as AC

class Limit(RuntimeError):pass
def key(C):return C.structure,C.roots,G.A.pack(C.memory),C.encoder,C.queries
def union_vars(C):return {(g,j) for c in C for g,row in enumerate(c.P) for j,p in enumerate(row) if p}

def unary_rules(C,support):
    live=set(range(C.n));out={}
    for i in range(C.n):
        V=[]
        for j in C.by[i]:
            if j not in support:continue
            r=C.R[j]
            if not r.children:V.append((j,b''.join(x for x in r.template if isinstance(x,bytes)),None))
            elif len(r.children)==1 and r.template and all(type(x)is int and x==0 for x in r.template):V.append((j,None,(r.children[0],len(r.template))))
            else:live.discard(i);break
        out[i]=tuple(V)
    while True:
        bad={i for i in live if any(v is not None and v[0] not in live for j,w,v in out[i])}
        if not bad:break
        live-=bad
    return {i:{j:(w,v) for j,w,v in out[i]} for i in live}

class Rows:
    def __init__(self,C,A,marks):
        self.C=C;self.A=A;self.marks=marks;self.cache={};self.calls=0;self.hits=0;self.gate_ops=0
        self.support={j for g,j in marks}
        for k in sorted(marks):A.var(k)
    def row(self,ty,x):
        k=ty,x
        if k in self.cache:self.hits+=1;return self.cache[k]
        self.calls+=1;C=self.C;M=C.memory;q=C.queries[ty];v=list(M.prior[q])
        for i,w in M.R[q]:
            for c,z in enumerate(x[i]):v[c]+=w*z;self.gate_ops+=2
        Z=sum(v,F(0));g=tuple(a/Z for a in v);self.gate_ops+=2*len(v)
        if any(a<=0 for a in g):raise ArithmeticError('positive causal gate')
        V=[]
        for j in C.by[ty]:
            if j not in self.support:continue
            a=self.A.sum(self.A.mul(self.A.const(p),self.A.var((i,j))) for i,p in enumerate(g) if (i,j) in self.marks)
            if a!=self.A.zero:V.append((j,a))
        self.cache[k]=tuple(V)
        return self.cache[k]
    def report(self):return dict(row_calls=self.calls,row_hits=self.hits,distinct_gate_rows=len(self.cache),gate_scalar_ops=self.gate_ops,
        support_rules=len(self.support),marked_primitives=len(self.marks))

class Unary:
    """Positive chain polynomial; cumulative terminal masses and actual
    nonterminal per-call increments BOTH positive expressions, no
    subtractive cancellation for marked derivative."""
    def __init__(self,R0,max_steps=None,max_records=None):
        self.R=R0;self.A=R0.A;self.types=unary_rules(R0.C,R0.support);self.max_steps=max_steps;self.max_records=max_records
        self.cache={};self.steps=0;self.records=0;self.calls=0;self.hits=0;self.layers=0;self.peak=0;self.fallbacks=0
    def outcomes(self,s):
        A=self.A;ty=s.frames[-1].ty;k=ty,s.memory,s.bytes;n=s.calls;l=s.bytes;self.calls+=1
        if k in self.cache:self.hits+=1
        else:
            if self.max_records is not None and self.records+1>self.max_records:raise Limit('symbolic unary record cap')
            self.cache[k]=[0,{(ty,1):A.one},{}];self.records+=1
        D=self.cache[k]
        while D[0]<n:
            d,V,O=D;Q={};out={}
            for (i,m),a in V.items():
                for j,w in self.R.row(i,s.memory):
                    if self.max_steps is not None and self.steps>=self.max_steps:raise Limit('symbolic unary transition cap')
                    self.steps+=1;raw,v=self.types[i][j]
                    if v is None:
                        if len(raw)*m>l:continue
                        k0=raw*m;T=out
                    else:
                        i0,c=v;k0=i0,min(l+1,m*c);T=Q
                    if k0 not in T and self.max_records is not None and self.records+len(Q)+len(out)+1>self.max_records:raise Limit('symbolic unary record cap')
                    T[k0]=A.add(T.get(k0,A.zero),A.mul(a,w))
            # Complete layer commit; no partial expression presented.
            for w,p in out.items():
                S=O.setdefault(w,[]);S.append((d+1,p,A.add(p,S[-1][2]) if S else p))
            D[0]+=1;D[1]=Q;self.records+=len(Q)+len(out)-len(V);self.layers+=1;self.peak=max(self.peak,len(Q))
        Z=[]
        for w,V in D[2].items():
            j=bisect_right(V,n,key=lambda x:x[0])
            if j:Z.append((w,V[j-1][2],V,j))
        return tuple(Z)
    def report(self):return dict(eligible_types=tuple(sorted(self.types)),cache_tables=len(self.cache),calls=self.calls,hits=self.hits,layer_steps=self.steps,
        layers=self.layers,retained_records=self.records,peak_frontier=self.peak,fallbacks=self.fallbacks)

class Plan:
    """Exact complete symbolic union, same deterministic causal state
    update/query/grammar; finite candidate rows normalized independently.
    No numerical zero pruning; if proof cap fails use actual direct
    candidate compiler, not a falsely normalized partial law."""
    def __init__(self,models,root,calls,raw_bytes,episodes,*,max_circuit_nodes=None,max_graph_nodes=None,max_edges=None,
                 max_unary_steps=None,max_unary_records=None,max_drive_cache_records=None,max_observer_records=None,keep_graph=False):
        if keep_graph:raise ValueError('training plan declares events; arbitrary future observers use resource compiler')
        t=perf_counter();C=tuple(models)
        if not C or any(key(c)!=key(C[0]) for c in C):raise ValueError('same causal/template structure')
        if any(type(x)is not int or x<0 for x in (calls,raw_bytes)) or any(x is not None and (type(x)is not int or x<0) for x in (max_graph_nodes,max_edges,max_unary_steps,max_unary_records,max_observer_records)):raise ValueError('proof caps')
        C[0].G.query(root);self.C=C;self.root=root;self.calls=calls;self.raw_bytes=raw_bytes;self.key=key(C[0]);self.marks=union_vars(C)
        T=Counter()
        for w,closed,n in episodes:
            if not isinstance(w,bytes) or type(closed)is not bool or type(n)is not int or n<0:raise ValueError('observed complete/prefix event')
            if n:T[w,closed]+=n
        self.episodes=tuple((w,c,n) for (w,c),n in sorted(T.items()))
        A=AC.Circuit(max_circuit_nodes);self.A=A;self.R=Rows(C[0],A,self.marks);self.U=Unary(self.R,max_unary_steps,max_unary_records);self.M=B.Machine(C[0],max_drive_cache_records)
        q=self.M.initial(root,calls,raw_bytes)
        if max_graph_nodes==0:raise Limit('symbolic graph node cap')
        self.nodes=[q];self.index={q:0};self.rows=[];self.edges=0;self.direct_rows=0;self.unary_rows=0;self.terminal_groups=0;self.count_expansions=0
        i=0
        while i<len(self.nodes):
            s=self.nodes[i];opts=[];ty=s.frames[-1].ty
            if s.calls:
                handled=False
                if ty in self.U.types:
                    try:V=self.U.outcomes(s);handled=True
                    except Limit:self.U.fallbacks+=1
                    if handled:
                        self.unary_rows+=1
                        for w,p,Q,j in V:
                            z,y=self.M.det(s,'word',w,1)
                            if z==B.FAIL:continue
                            if z==B.SUCCESS:self.terminal_groups+=1;opts.append((z,y,p))
                            else:
                                for n,a,cs in Q[:j]:
                                    self.count_expansions+=1
                                    if n<s.calls:opts.append((replace(z,calls=s.calls-n),y,a))
                if not handled:
                    self.direct_rows+=1
                    for j,p in self.R.row(ty,s.memory):
                        z,y=self.M.det(s,'rule',j,1)
                        if z!=B.FAIL:opts.append((z,y,p))
            S={}
            for z,y,p in opts:S[z,y]=A.add(S.get((z,y),A.zero),p)
            if max_edges is not None and self.edges+len(S)>max_edges:raise Limit('symbolic graph edge cap')
            row=[]
            for (z,y),p in S.items():
                if isinstance(z,B.Config):
                    if z.calls>=s.calls:raise ArithmeticError('symbolic strict call DAG')
                    if z not in self.index:
                        if max_graph_nodes is not None and len(self.nodes)>=max_graph_nodes:raise Limit('symbolic graph node cap')
                        self.index[z]=len(self.nodes);self.nodes.append(z)
                    j=self.index[z]
                else:j=z
                row.append((y,j,p))
            self.rows.append(tuple(row));self.edges+=len(row);i+=1
        self.order=tuple(sorted(range(len(self.nodes)),key=lambda i:self.nodes[i].calls));self.h=[A.zero]*len(self.nodes)
        for i in self.order:self.h[i]=A.sum(A.mul(p,A.one if j==B.SUCCESS else self.h[j]) for w,j,p in self.rows[i])
        self.Z=self.h[0];self.J=[];self.obs_stats=[]
        for w,closed,n in self.episodes:
            J,S=self.event(w,closed,max_observer_records);self.J.append(J);self.obs_stats.append(S)
        self.J=tuple(self.J)
        self.graph_report=dict(nodes=len(self.nodes),edges=self.edges,raw_edge_bytes=sum(len(w) for row in self.rows for w,j,p in row),
            direct_rows=self.direct_rows,unary_rows=self.unary_rows,terminal_groups=self.terminal_groups,count_expansions=self.count_expansions,
            gates=self.R.report(),unary=self.U.report(),machine=self.M.report(),obs=self.obs_stats)
        self.prepare_full_report=A.report()
        # Only declared scalar outputs needed for training. Discard old
        # structural union/unused expressions after exact ancestor prune.
        A0,O,S=A.restrict((self.Z,)+self.J);self.restrict_report=S
        self.A=A0;self.Z=O[0];self.J=O[1:]
        self.keep_graph=False
        del self.M,self.R,self.U,self.nodes,self.index,self.rows,self.order,self.h
        self.seconds=perf_counter()-t
    def event(self,w,closed,max_records):
        t=perf_counter();A=self.A;N=len(w);V={};ops=0;records=(N+1)*len(self.nodes)
        if max_records is not None and records>max_records:raise Limit('symbolic observer record cap')
        for i in self.order:
            for k in range(N+1):
                if not closed and k==N:V[i,k]=self.h[i];continue
                z=[]
                for s,j,p in self.rows[i]:
                    k0=B.observe(w,closed,k,s);ops+=1
                    if k0<0:continue
                    a=(A.one if k0==N else A.zero) if j==B.SUCCESS else V[j,k0]
                    z.append(A.mul(p,a))
                V[i,k]=A.sum(z)
        return V[0,0],dict(raw_bytes=N,closed=closed,records=records,edge_tests=ops,seconds=perf_counter()-t)
    def weights(self,C):
        if key(C)!=self.key or any(p and (g,j) not in self.marks for g,row in enumerate(C.P) for j,p in enumerate(row)):raise ValueError('candidate outside compiled union')
        return {k:C.P[k[0]][k[1]] for k in self.A.vars}
    def code_bits(self,C):return 8*(len(G.pack(C))+len(B.budget_wire(C,self.root,self.calls,self.raw_bytes)))
    def score(self,C,get):
        Z=get(self.Z);J=tuple(get(i) for i in self.J);bits=self.code_bits(C)
        if not 0<=Z<=1 or any(not 0<=x<=Z for x in J):raise ArithmeticError('actual normalized successful law')
        if not Z:return dict(defined=False,Z=Z,J=J,probability=None,code_bits=bits,score=None)
        z=F(1)
        for (w,c,n),p in zip(self.episodes,J):z*=(p/Z)**n
        return dict(defined=True,Z=Z,J=J,probability=z,code_bits=bits,score=z/(1<<bits))
    def evaluate(self,C):
        V,rep=self.A.values(self.weights(C));return V,self.score(C,lambda i:V[i]),rep
    def edit(self,base,C,max_changed_records=None):
        t=perf_counter()
        try:
            O,rep=self.A.edit(base,self.weights(C),max_changed_records);get=lambda i:O.get(i,base[i])
            return O,self.score(C,get),rep|dict(backend='overlay',total_seconds=perf_counter()-t)
        except AC.Limit as e:
            V,s,rep=self.evaluate(C);return V,s,rep|dict(backend='full',reason=str(e),total_seconds=perf_counter()-t)
    def posterior(self,C,get,*,event=None):
        """Trusted valuation contract: get(i) must be the exact
        full/overlay value of this Plan's circuit for this SAME C,
        from evaluate/edit; arbitrary or stale accessors invalid."""
        self.weights(C)
        # Unnormalized primitive occurrence derivatives; correct latent
        # gate split probability gamma*pi per selected rule.
        M=sum(n for w,c,n in self.episodes);Z=get(self.Z)
        if not Z:raise ValueError('zero success')
        if event=='success':seeds={self.Z:1/Z};count=1
        elif type(event)is int:
            p=get(self.J[event])
            if not p:raise ValueError('zero observed event')
            seeds={self.J[event]:1/p};count=1
        elif event is None:
            seeds=defaultdict(F)
            for (w,c,n),j in zip(self.episodes,self.J):
                p=get(j)
                if not p:raise ValueError('zero observed event')
                seeds[j]+=F(n)/p
            count=M
        else:raise ValueError('posterior event')
        D,rep=self.A.reverse(get,seeds);V={k:C.P[k[0]][k[1]]*a for k,a in D.items()};total=sum(V.values(),F(0))
        if any(a<0 for a in V.values()) or not 0<=total<=count*self.calls:raise ArithmeticError('primitive occurrence count')
        return V,rep|dict(total_expected_calls=total,episodes=count)
    def jensen_lower(self,old,new,get,counts,new_Z_upper=F(1)):
        """Lower bound of true code-priced log improvement. Numerator
        Jensen under old event posterior; exact/upper new success Z' in
        denominator. Trusted contract: get is exact OLD-model valuation
        of this plan; counts are its aggregate observed-event posterior
        from posterior(old,get,event=None); new_Z_upper must be a
        certified bound for this new model's same success event.
        Support births allowed, deleting positive old posterior factors
        not certified by this bound. No float logs.
        """
        self.weights(old);self.weights(new);Z=get(self.Z);u=R.frac(new_Z_upper)
        if not 0<Z<=1 or not 0<u<=1:raise ValueError('success bound')
        a=F(0)
        for (g,j),n in counts.items():
            if not n:continue
            x=old.P[g][j];y=new.P[g][j]
            if not x or not y:return dict(admitted=False,reason='old posterior support deletion')
            a+=n*(1-x/y) # log(y/x) >=1-x/y
        n=sum(v for w,c,v in self.episodes)
        b=n*(1-u/Z) # log(Z/Z') >= log(Z/u) >= 1-u/Z
        delta=self.code_bits(new)-self.code_bits(old)
        price=F(-delta) if delta>=0 else F(-delta,2) # 1/2<=log 2<=1
        z=a+b+price
        return dict(admitted=z>0,lower_nats=z,numerator_lower=a,normalizer_lower=b,code_lower=price,delta_bits=delta)
    def report(self):return dict(model_candidates=len(self.C),budget=(self.calls,self.raw_bytes),actual_episodes=len(self.episodes),graph=self.graph_report,
        full_prepare_circuit=self.prepare_full_report,ancestor_prune=self.restrict_report,retained_circuit=self.A.report(),seconds=self.seconds)
