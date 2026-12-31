"""Exact semantic equality of finite resource-conditioned raw laws,
not structural bisimulation. Shared suffix chunk byte automata, epsilon
DAG elimination by sparse action and exact signed reachable row span."""
from fractions import Fraction as F
from collections import defaultdict
from heapq import heappush,heappop
from time import perf_counter
import pretrain_native_resource_condition_20261231 as B

class Limit(RuntimeError):pass
def width(x):return abs(x.numerator).bit_length()+x.denominator.bit_length()

class Ledger:
    def __init__(self,max_ops=None):
        if max_ops is not None and (type(max_ops)is not int or max_ops<0):raise ValueError('scalar operation cap')
        self.max_ops=max_ops;self.ops=0;self.kind=defaultdict(int);self.peak_atom=0
    def tick(self,n,k):
        if self.max_ops is not None and self.ops+n>self.max_ops:raise Limit('exact scalar operation cap at '+k)
        self.ops+=n;self.kind[k]+=n
    def see(self,x):self.peak_atom=max(self.peak_atom,width(x));return x
    def report(self):return dict(scalar_ops=self.ops,by_kind=dict(self.kind),peak_completed_rational_atom_bits=self.peak_atom)

def put(D,k,v,L=None,kind='accumulate'):
    if not v:return
    if k in D:
        if L is not None:L.tick(1,kind)
        v=D[k]+v
    if L is not None:L.see(v)
    if v:D[k]=v
    elif k in D:del D[k]

class Bytes:
    """Unnormalized successful raw series. Suffix nodes intern
    (next_byte, next_state) backwards, no duplicate full suffix string.
    Epsilon arcs only from choice nodes; strict decreasing call budget
    among choices. Sparse E* action, no dense closure matrix.
    """
    def __init__(self,G,max_states=None,max_edges=None):
        t=perf_counter()
        if not G.complete or not G.Z()[0]:raise ValueError('complete positive success law')
        if any(x is not None and (type(x)is not int or x<0) for x in (max_states,max_edges)):raise ValueError('automata caps')
        self.Z=G.Z()[0];self.max_states=max_states;self.max_edges=max_edges;self.eps_edges=0;self.byte_edges=0;self.build_tests=0;self.shared=0;self.coalesced=0
        V=tuple(i for i,h in enumerate(G.lower) if h);self.at={i:j for j,i in enumerate(V)};n=len(V);self.final=n;self.root=self.at[0]
        if max_states is not None and n+1>max_states:raise Limit('positive choice state cap')
        self.E=[{} for _ in V];self.S=[None]*(n+1);self.nchoice=n
        self.order=tuple(self.at[i] for i in reversed(G.order) if i in self.at);self.pos={i:j for j,i in enumerate(self.order)}
        self.intern={};self.L=None;self.close_calls=0;self.close_choice_visits=0;self.close_edge_tests=0;self.byte_transition_visits=0;self.peak_row=0
        for k,i in enumerate(V):
            for e in G.rows[i]:
                if not G.potential(e.dst)[0]:continue
                j=self.final if e.dst==B.SUCCESS else self.at[e.dst]
                for a in reversed(e.raw):
                    self.build_tests+=1;key=a,j
                    if key in self.intern:self.shared+=1;j=self.intern[key]
                    else:
                        if max_states is not None and len(self.S)>=max_states:raise Limit('byte suffix state cap')
                        if max_edges is not None and self.eps_edges+self.byte_edges>=max_edges:raise Limit('byte suffix edge cap')
                        j=len(self.S);self.S.append(key);self.intern[key]=j;self.byte_edges+=1
                if j in self.E[k]:self.E[k][j]+=e.weight;self.coalesced+=1
                else:
                    if max_edges is not None and self.eps_edges+self.byte_edges>=max_edges:raise Limit('epsilon edge cap')
                    self.E[k][j]=e.weight;self.eps_edges+=1
        # Epsilon only from choices; if choice→choice rank moves down.
        if any(j<self.nchoice and self.pos[j]<=self.pos[i] for i,row in enumerate(self.E) for j in row):raise ArithmeticError('epsilon choice DAG')
        self.S=tuple(self.S);self.E=tuple(self.E);self.seconds=perf_counter()-t
        del self.intern,self.at  # compiled byte states no graph/cache dependency
    def close(self,row,L):
        """Map arbitrary signed row to only byte-active/terminal states.
        All paths of initial E* summed once; choice states have no byte
        or final output themselves, so remove their closed mass."""
        self.close_calls+=1;D={i:v for i,v in row.items() if v};Q=[];pending=set()
        for i in D:
            if i<self.nchoice:p=self.pos[i];pending.add(i);heappush(Q,(p,i))
        while Q:
            p,i=heappop(Q);pending.remove(i);a=D.pop(i,F(0));self.close_choice_visits+=1
            if not a:continue
            for j,w in self.E[i].items():
                self.close_edge_tests+=1;L.tick(1,'epsilon');put(D,j,a*w,L,'epsilon')
                if j<self.nchoice and j in D and j not in pending:pending.add(j);heappush(Q,(self.pos[j],j))
        if any(i<self.nchoice for i in D):raise ArithmeticError('epsilon residual state')
        self.peak_row=max(self.peak_row,len(D));return D
    def initial(self,scale,L):return self.close({self.root:scale},L)
    def advance(self,row,L):
        V={}
        for i,w in row.items():
            if i==self.final:continue
            if i<self.nchoice or self.S[i] is None:raise ArithmeticError('byte-ready row')
            a,j=self.S[i];self.byte_transition_visits+=1;D=V.setdefault(a,{})
            put(D,j,w,L,'byte_sum') # deterministic suffix edge weight1
        return {a:self.close(D,L) for a,D in V.items()}
    def report(self):
        x=sum(width(w) for row in self.E for w in row.values());idx=sum(max(1,j.bit_length()) for row in self.E for j in row)
        v=sum(8+max(1,j.bit_length()) for s in self.S if s is not None for a,j in (s,))
        return dict(total_states=len(self.S),choice_states=self.nchoice,byte_suffix_states=len(self.S)-self.nchoice-1,
            active_linear_states=len(self.S)-self.nchoice,epsilon_edges=self.eps_edges,byte_edges=self.byte_edges,
            actual_chunk_byte_tests=self.build_tests,shared_suffix_hits=self.shared,coalesced_epsilon=self.coalesced,
            numeric_edge_payload_bits=x,index_payload_bits=idx+v,preparation_seconds=self.seconds,
            closure_calls=self.close_calls,closure_choice_visits=self.close_choice_visits,closure_edge_tests=self.close_edge_tests,
            byte_transition_visits=self.byte_transition_visits,peak_closed_sparse_row=self.peak_row)

class Compare:
    """Exact finite weighted-series equivalence via sparse reachable
    row span. Initial signed scale Z_B,-Z_A avoids normalized divisions;
    actual witness rows retained, not arbitrary linear-combination words.
    """
    def __init__(self,A,B0,*,max_basis_records=None,max_rank=None,max_ops=None,max_candidates=None):
        t=perf_counter()
        if any(x is not None and (type(x)is not int or x<0) for x in (max_basis_records,max_rank,max_candidates)):raise ValueError('span proof caps')
        self.A=A;self.B=B0;self.off=len(A.S);self.L=Ledger(max_ops);self.max_records=max_basis_records;self.max_rank=max_rank;self.max_candidates=max_candidates
        self.H=[];self.E={};self.piv=[];self.words=[];self.records=0;self.candidates=0;self.dependent=0;self.edge_groups=0;self.complete=False;self.witness=None;self.probabilities=None;self.reason=None
        try:
            V=A.initial(B0.Z,self.L);R=B0.initial(-A.Z,self.L);V.update({self.off+i:v for i,v in R.items()});self.offer(V,b'')
            q=0
            while self.witness is None and q<len(self.H):
                V=self.advance(self.H[q]);w=self.words[q];q+=1
                for b,row in sorted(V.items()):
                    if self.witness is not None:break
                    self.offer(row,w+bytes((b,)))
            self.complete=True
        except Limit as e:self.reason=str(e)
        self.seconds=perf_counter()-t
    def advance(self,row):
        A={i:v for i,v in row.items() if i<self.off};B0={i-self.off:v for i,v in row.items() if i>=self.off}
        L=self.A.advance(A,self.L);R=self.B.advance(B0,self.L);V={}
        for b in set(L)|set(R):
            x=dict(L.get(b,{}));x.update({self.off+i:v for i,v in R.get(b,{}).items()})
            if x:V[b]=x
        self.edge_groups+=len(V);return V
    def offer(self,row,w):
        if self.max_candidates is not None and self.candidates>=self.max_candidates:raise Limit('reachable row candidate cap')
        self.candidates+=1;L=self.L
        a=row.get(self.A.final,F(0));b=row.get(self.off+self.B.final,F(0));L.tick(1,'final_difference')
        if a+b:
            z=self.A.Z*self.B.Z
            self.witness=w;self.probabilities=(a/z,-b/z)
            if not all(0<=x<=1 for x in self.probabilities):raise ArithmeticError('actual raw witness row')
            return
        V=dict(row)
        for i in sorted(self.piv):
            c=V.get(i,F(0))
            if not c:continue
            for j,v in self.E[i].items():
                L.tick(1,'elimination');put(V,j,-c*v,L,'elimination')
        if not V:self.dependent+=1;return
        i=min(V);c=V[i]
        if self.max_rank is not None and len(self.H)>=self.max_rank:raise Limit('reachable rank cap')
        if self.max_records is not None and self.records+len(row)+len(V)>self.max_records:raise Limit('span retained coefficient-record cap')
        L.tick(len(V),'pivot_normalization');U={j:L.see(v/c) for j,v in V.items()}
        self.E[i]=U;self.piv.append(i);self.H.append(dict(row));self.words.append(w);self.records+=len(row)+len(U)
    def report(self):
        bits=sum(max(1,i.bit_length())+width(v) for row in self.H for i,v in row.items())+sum(max(1,i.bit_length())+width(v) for row in self.E.values() for i,v in row.items())
        return dict(equivalent=True if self.complete and self.witness is None else False if self.witness is not None else None,
            proof_complete=self.complete,witness_hex=None if self.witness is None else self.witness.hex(),witness_probabilities=self.probabilities,
            rank=len(self.H),candidates=self.candidates,dependent=self.dependent,transition_groups=self.edge_groups,
            retained_basis_records=self.records,retained_basis_numeric_index_bits=bits,witness_bytes=sum(map(len,self.words)),
            max_basis_word_length=max(map(len,self.words),default=0),reason=self.reason,arithmetic=self.L.report(),seconds=self.seconds)

def map_bound(G,cap=None):
    """Number of successful compiled paths bounds distinct output
    records and sum of suffix map records. Saturate at cap+1 if desired;
    not a lower bound for ambiguous raw support."""
    if not G.complete or not G.Z()[0]:raise ValueError('complete positive law')
    if cap is not None and (type(cap)is not int or cap<0):raise ValueError('record cap')
    t=perf_counter();C=[0]*len(G.nodes);r=0;products=0;sat=cap+1 if cap is not None else None
    for i in G.order:
        z=0
        for e in G.rows[i]:
            if not G.potential(e.dst)[0]:continue
            n=1 if e.dst==B.SUCCESS else C[e.dst]
            z+=n;products+=n
            if sat is not None:
                z=min(sat,z);products=min(sat,products)
        C[i]=z;r+=z
        if sat is not None:r=min(sat,r)
    return dict(root_success_paths_upper=C[0],retained_output_records_upper=r,coefficient_products_upper=products,
        saturated=cap is not None and r>cap,seconds=perf_counter()-t)

def map_compare(A,B0,max_records=None):
    t=perf_counter();X,r=B.output_map(A,max_records=max_records);Y,s=B.output_map(B0,max_records=max_records)
    za=A.Z()[0];zb=B0.Z()[0]
    for w in sorted(set(X)|set(Y),key=lambda w:(len(w),w)):
        x=X.get(w,F(0))/za;y=Y.get(w,F(0))/zb
        if x!=y:return dict(equivalent=False,witness_hex=w.hex(),witness_probabilities=(x,y),left=r,right=s,support=(len(X),len(Y)),seconds=perf_counter()-t)
    return dict(equivalent=True,witness_hex=None,left=r,right=s,support=(len(X),len(Y)),seconds=perf_counter()-t)

def compare(A,B0,*,map_records=None,automata_states=None,automata_edges=None,span_records=None,max_rank=None,max_ops=None,max_candidates=None,prefer_guaranteed_map=True):
    """Feasibility-first exact portfolio. If explicit map cap has
    proven path-record upper within it, can choose direct no proof
    compile. Otherwise sparse byte-series proof, bounded map fallback.
    No universal elapsed optimum or invented cost prior."""
    t=perf_counter();pa=map_bound(A,map_records);pb=map_bound(B0,map_records);M=None;ar=None
    if prefer_guaranteed_map and map_records is not None and not pa['saturated'] and not pb['saturated']:
        M=map_compare(A,B0,map_records)
        return dict(backend='guaranteed_direct_map',result=M,path_bound=(pa,pb),seconds=perf_counter()-t)
    try:
        X=Bytes(A,automata_states,automata_edges);Y=Bytes(B0,automata_states,automata_edges)
        Q=Compare(X,Y,max_basis_records=span_records,max_rank=max_rank,max_ops=max_ops,max_candidates=max_candidates)
        ar=dict(result=Q.report(),automata=(X.report(),Y.report()))
        if ar['result']['equivalent'] is not None:return dict(backend='weighted_span',result=ar['result'],automata=ar['automata'],path_bound=(pa,pb),seconds=perf_counter()-t)
    except Limit as e:ar=dict(reason=str(e))
    if map_records is not None:
        try:M=map_compare(A,B0,map_records)
        except B.Limit as e:M=dict(equivalent=None,reason=str(e))
    return dict(backend='map_fallback' if M is not None and M['equivalent'] is not None else 'unresolved',
        result=M if M is not None else dict(equivalent=None),attempted_span=ar,path_bound=(pa,pb),seconds=perf_counter()-t)
