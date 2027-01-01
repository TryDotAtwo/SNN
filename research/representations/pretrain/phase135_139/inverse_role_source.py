"""Actual source-only inverse RLC1 role-address proposals.

Uses training's existing compact one-role latest Graph and frozen observed
DGR target packet. No counterpart probability query and no new raw scan.
Every proposed key is causal (trigger event + already completed capture).
Current target bytes are ONLY FIT demand evidence, never key inputs.
All-rate preflight exact for one latest-parent sparse monomial family
under field refinement; demand/Jensen priorities are proposals ONLY.
"""
from array import array
from dataclasses import dataclass
from fractions import Fraction as F
from bisect import bisect_left
from collections import Counter
from latent_role_program import Model,Role,Writer,Selector,Call,Op,target_query_only_box
from pst_structured_memory_model import KeySpec,guard_wire
from pst_memory_bridge import FIELDS
from causal_native_package import u,blob
from predictive_state_operations import Refused,ticks
from semantic_shared_renewal_io import Unresolved
from role_source_acquire import Graph,model as base_model,static_control
from role_binding_inverse import (Writer as WRow,Read as RRow,Plan,Domain,
    solve,Refused as InverseRefused,Impossible)

def ceil(x):return -((-x.numerator)//x.denominator)
def charge(B,n=1,r=0,kind='inverse role source'):
    B.charge(n,r,kind)
def field_values(S,i):
    e=S.A.E[S.atom[i]]
    return tuple(getattr(e,x) for x in FIELDS)

class Budget:
    """Actual shared owner Work / named role records + hard AS preadmit.
    Base/extra are logical retained records, not allocator byte accounting."""
    def __init__(self,G,W,records,extra=0):
        self.G=G;self.S=G.S;self.W=W
        self.cap=min(records,W.rc);self.base=G.S.records+2*G.S.N+extra
        self.charge(0)
    def charge(self,n=1,r=0,kind='actual inverse role source'):
        q=self.base+r
        if q>self.cap:raise Refused('actual inverse role combined records')
        self.W.charge(n,q,kind)
    def phys(self,n=0):self.S.S.phys.admit(n)
    def more(self,r):return Budget(self.G,self.W,self.cap,self.base-self.G.S.records-2*self.G.S.N+r)

class Bridge:
    """Translate actual owner resource refusal to inverse DFS receipt."""
    def __init__(self,B,columns):
        self.B=B;self.steps=0;self.seen=0;self.live=0;self.p=1+2*columns
    def charge(self,n=1):
        try:self.B.charge(n,self.seen*self.p+self.live,'actual inverse key conflict scan')
        except (Refused,Unresolved) as e:raise InverseRefused(str(e))from e
        self.steps+=n
    def visit(self,n):
        self.seen=n;self.live=0
        try:self.B.phys()
        except (Refused,Unresolved) as e:raise InverseRefused(str(e))from e
        self.charge()
    def memory(self,keys,ids):
        self.live=keys+ids;self.charge(0)

def base_plan(G):
    q=G.key;r=G.reader_key
    if G.all or q.content!=r.content or len(q.fields)!=len(r.fields):
        raise ValueError('actual latest-only aligned base role keys')
    return Plan(tuple(zip(q.fields,r.fields)))

def extensions(P,d):
    """Actual possible single aligned field insertions. No fixed lag/menu."""
    A=[];L=(-1,-1)
    for i,R in enumerate(P.columns+((d,d),)):
        for f in range(L[0]+1,R[0]):
            for g in range(L[1]+1,R[1]):
                bit=f*d+g
                A.append((bit,f,g,P.insert(i,(f,g))))
        L=R
    return tuple(A)

class Factory:
    """Exact actual inline RLC1 physical code, minimum sparse one-parent
    coefficient representation +/-1/2. Other coefficient/strength offers
    only increase or equal this physical length in this fixed grammar."""
    def __init__(self,G,pair,sign):
        self.G=G;self.S=G.S;self.old=G.S.S.old_cp;self.pair=tuple(pair)
        self.sign=sign
        if sign not in (-1,1)or len(self.pair)!=2 or self.pair[0]==self.pair[1]:
            raise ValueError('actual role pair and sign')
        self.op=Op.sparse(1,(((0,),F(sign,2)),))
        self.header=b'RLC1'+u(len(self.old))
        self.opwire=u(1)+blob(self.op.wire())+u(1)
    def keys(self,P):
        a,b=P.projections(1)
        return KeySpec(self.G.key.content,a),KeySpec(self.G.key.content,b)
    def role(self,P):
        w,r=self.keys(P);G=self.G
        return Role(self.S.g,self.pair,F(1),Writer(w,G.wp,False),
            Call(0,(Selector(0,r,G.rp,False),)))
    def payload(self,P):
        return len(self.header)+len(self.opwire)+len(blob(self.role(P).wire()))
    def price(self,P):return len(self.old)+self.payload(P)
    def wire(self,P):
        return b''.join((self.header,self.old,self.opwire,blob(self.role(P).wire())))

def _root(D,i):
    j=i;n=0
    while D[j]>=0:j=D[j];n+=1
    while i!=j:
        h=D[i];D[i]=j;i=h;n+=1
    return j,n

def _union(D,i,j):
    a,n=_root(D,i);b,m=_root(D,j)
    if a!=b:
        if D[a]>D[b]:a,b=b,a
        D[a]+=D[b];D[b]=a
    return n+m+1

def component_upper(G,pair,B,coarse=True,means=None):
    """True raw-gain upper ticks for one latest-parent, sign-flip
    invariant monomial. coarse=True includes every earlier writer in the
    current coarsest alias chain, hence ALL aligned field refinements.
    coarse=False is the exact fixed observed forest. No target counterpart.
    """
    S=G.S;n=S.N;s=1<<S.S.bits
    if n>=1<<63 or array('q').itemsize!=8 or array('Q').itemsize!=8:
        raise Refused('actual packed role index ABI')
    # Union parent signed sizes, optional chain-processed byte flags,
    # full uint64 max log per potential component (both size and tariff
    # fit actual packed scale; total accumulated in arbitrary Python int).
    if s>=1<<64:raise Refused('actual packed directed tick ABI')
    B.phys((17 if coarse else 16)*n);B.charge(0,(3 if coarse else 2)*n)
    P=array('q',[-1])*n;done=bytearray(n)if coarse else None
    for i,p in enumerate(G.parent):
        w=1
        if p>=0:
            w+=_union(P,i,p)
            if coarse:
                while p>=0 and not done[p]:
                    done[p]=1;p=G.chain[p];w+=1
                    if p>=0:w+=_union(P,i,p)
        B.charge(w,(3 if coarse else 2)*n,'actual potential role alias component union')
    mx=array('Q',[0])*n;total=debit=0;paired=0
    for i,y in enumerate(S.Y):
        if y not in pair:continue
        d=S.doc[i];j=S.pos[i]-S.S.O[d]
        # 1+|mean| <= min(2,1/p_actual); same packet per-byte
        # directed old NLL upper from actual prefix differences.
        z=S.S.upper(d,j,j+1)
        if type(z)is not int or z<0:raise ValueError('actual directed old target NLL')
        v=min(s,z)
        if means is not None:
            u0=means.up(i)
            if not 0<=u0<=s:raise ValueError('actual paired moment grid upper')
            if u0<s:v=min(v,ticks(1+F(u0,s),S.S.bits)[1])
        r,w=_root(P,i);w+=0 if means is None else means.lookup_work+1;total+=v;paired+=1
        if v>mx[r]:debit+=v-mx[r];mx[r]=v
        B.charge(w+1,(3 if coarse else 2)*n,'actual sign symmetry component upper')
    return min(total-debit,G.called*s),dict(raw_ticks_before_symmetry=total,
        symmetry_debit_ticks=debit,paired_roles=paired,coarsest=coarse)

class Moments:
    """Packed upper-neutral moment magnitudes (dyadic grid) from actual
    observed target endpoints. No counterpart read. Sparse vs dense by
    actual matched support size. Unknown true magnitudes remain zero-to-up.
    """
    def __init__(self,G,pair,B):
        self.S=G.S;self.pair=tuple(pair);S=self.S;self.scale=s=1<<S.S.bits
        if s>=1<<64:raise Refused('actual packed moment grid')
        n=S.N;k=sum(S.Y.count(y)for y in pair)
        self.sparse=2*k<n
        self.records=2*k if self.sparse else n
        # Exact named retained payload; source physical AS separate.
        B.phys(8*self.records);B.charge(2*n,self.records,'actual moment magnitude packet')
        self.I=array('Q')if self.sparse else None
        self.U=array('Q')if self.sparse else array('Q',[0])*n
        R=Role(S.g,pair,F(1))
        for i,y in enumerate(S.Y):
            if y not in pair:continue
            d=S.doc[i];j=S.pos[i]-S.S.O[d]
            a,b=target_query_only_box(R,y,S.S.interval(d,j))
            v=ceil(max(abs(a),abs(b))*s)
            if not 0<=v<=s:raise ValueError('actual moment upper')
            if self.sparse:
                if v:self.I.append(i);self.U.append(v)
            else:self.U[i]=v
            B.charge(1,self.records,'actual target-only role magnitude')
        self.records=len(self.U)+(0 if self.I is None else len(self.I))
        self.lookup_work=1 if not self.sparse else max(1,len(self.I).bit_length())
    def up(self,i):
        if not self.sparse:return self.U[i]
        a=bisect_left(self.I,i)
        return self.U[a]if a<len(self.I)and self.I[a]==i else 0
    def magnitudes(self,i):return 0,self.up(i)

class DemandStore:
    def __init__(self,d):
        self.I=array('Q');self.J=array('Q')
        self.M=array('Q')if d*d<=64 else []
        self.C={}
    @property
    def records(self):return 3*len(self.I)+5*len(self.C)
    def append(self,i,j,mask,v,l,dl,dh):
        self.I.append(i);self.J.append(j);self.M.append(mask)
        m=mask
        while m:
            b=m&-m;m-=b;k=b.bit_length()-1
            n,s,a,b,c=self.C.get(k,(0,0,0,0,0));self.C[k]=(n+1,s+v,a+l,b+dl,c+dh)
    def parent(self,i,bit):
        a=bisect_left(self.I,i)
        if a<len(self.I)and self.I[a]==i and self.M[a]>>bit&1:return self.J[a]
        return None

def demand_clusters(G,M,cols,B):
    """Best optimistic favorable earlier writer on each actual key chain,
    both signs of tied correlation. An actual desired older writer j !=
    head p requires SOME compatible field column preserving j/excluding p;
    group all such source proposals by necessary first-column witness.
    This is not the globally best parent graph or actual gain certificate.
    """
    S=G.S;n=S.N;s=M.scale;d=len(FIELDS)
    B.phys(16*n);B.charge(0,2*n,'actual favorable-prefix index packet')
    plus=array('q');minus=array('q');T={1:DemandStore(d),-1:DemandStore(d)}
    misses=0
    def best(A,p):return -1 if p<0 else A[p]
    for i,y in enumerate(S.Y):
        al,a=M.magnitudes(i);sy=1 if y==M.pair[0]else -1 if y==M.pair[1]else 0
        p=G.parent[i];w=1+M.lookup_work
        if a and p>=0:
            ei=field_values(S,i);ep=field_values(S,p);w+=2*d
            for sign,D in T.items():
                j=best(plus if sy*sign==1 else minus,p)
                if j<0 or j==p:continue
                ej=field_values(S,j);mask=0;w+=d
                for bit,f,g,_ in cols:
                    if ej[f]==ei[g]and ep[f]!=ei[g]:mask|=1<<bit
                    w+=1
                if not mask:misses+=1;continue
                jl,ju=M.magnitudes(j);pl,pu=M.magnitudes(p);w+=2*M.lookup_work
                ps=1 if S.Y[p]==M.pair[0]else -1 if S.Y[p]==M.pair[1]else 0
                if sy*sign*ps<0:pl,pu=-pu,-pl
                elif not ps:pl=pu=0
                delta=(jl-pu,ju-pl)
                cross=(al*delta[0],al*delta[1],a*delta[0],a*delta[1])
                dl=min(cross)//s;dh=-((-max(cross))//s)
                if dh<=0:continue # no positive local contrast proposal; NOT raw exclusion
                v=(a*ju+s-1)//s;l=al*jl//s
                # Source identity chosen only for this FIT demand, not
                # executable target-conditioned address. Actual graph
                # must later realize care and score ALL causal uses.
                B.charge(0,2*n+sum(x.records for x in T.values())+3+5*mask.bit_count(),
                         'actual inverse demand record preadmission')
                D.append(i,j,mask,v,l,dl,dh);w+=mask.bit_count()
        c=G.chain[i];x=best(plus,c);z=best(minus,c)
        if sy==1 and a:
            w+=M.lookup_work
            if x<0 or (al,a)>=M.magnitudes(x):x=i
        if sy==-1 and a:
            w+=M.lookup_work
            if z<0 or (al,a)>=M.magnitudes(z):z=i
        plus.append(x);minus.append(z)
        B.charge(w,2*n+sum(x.records for x in T.values()),
                 'actual chain-optimal favorable role demand')
    return T,misses

def optimistic_selected_jensen(n,d,scale,bits):
    """Upper on best possible E_neutral log factors for THESE demanded
    favorable edges considered alone (correlations through other factors
    NOT bounded). Pure proposal priority, never raw model exclusion."""
    if not n or d<=0:return 0
    if d>n*scale:raise ValueError('actual moment sum bound')
    q=F(d,n*scale)
    if q==1:return n*(1<<bits)
    a=ticks(1+q,bits)[1];b=ticks(1-q,bits)[1]
    return max(0,ceil(n*((1+q)*a+(1-q)*b)/2))

class Rows:
    """Lazy actual compact Scope adapter. Exact positive capture interning
    from Scope.content(), equality only; no inferred spelling."""
    def __init__(self,S,G,write,D=None,bit=None):
        self.S=S;self.G=G;self.write=write;self.D=D;self.bit=bit
    def __len__(self):return self.S.N
    def __getitem__(self,i):
        S=self.S;G=self.G;p=G.wp if self.write else G.rp
        if i<0 or i>=S.N:raise IndexError(i)
        c=None
        if not(p and S.first(i)):
            c=int((S.P if p else S.C)[i])if G.key.content else 1
            if not c:c=None
        v=field_values(S,i);t=int(S.pos[i]);d=int(S.doc[i])
        if self.write:return WRow(t,v,c,d)
        j=self.D.parent(i,self.bit);want=None if j is None else (int(j),)
        return RRow(t,0,v,c,want,d)

@dataclass(frozen=True)
class InverseOffer:
    model:object
    static:object
    base:object
    graph:object
    base_graph:object
    upper_ticks:int
    meta:dict
    def schedule(self,M=None,entry_cap=None):
        Q=self.model if M is None else M
        R=Q.roles[0];base=self.base.roles[0]
        G=self.base_graph if (R.writer is not None and base.writer is not None and
            R.writer.key==base.writer.key and R.call.selectors[0].key==base.call.selectors[0].key)else self.graph
        return G.schedule(Q,entry_cap)

def proposals(G,pair,W,*,threshold_ticks,cp_cap,records,status=None,tight=True,means=None):
    """Lazy actual inverse field-refinement proposals for ONE existing
    Scope/Graph and role pair. Same immutable tape + target packet.
    means=None original target-only path; optional actual MeanPack from
    role_context_evidence for same Scope/pair (no old omission certificate).
    Existing actual guard/pair offer selection is caller's responsibility;
    source no-pass if true all-rate upper cannot cover min physical code.
    Omitted clusters or parent alternatives are unresolved, not exclusions.
    Consumer must independently score actual decoded candidate on ALL raw
    roles/bytes, plus same-scope base/static and strong old control.
    """
    if status is None:status={}
    if type(threshold_ticks)is not int or type(records)is not int or records<0:
        raise ValueError('actual source resource/score contract')
    if cp_cap is not None and(type(cp_cap)is not int or cp_cap<0):raise ValueError('actual CP cap')
    P=base_plan(G);S=G.S;pair=tuple(pair);bits=S.S.bits;scale=1<<bits
    if len(pair)!=2 or pair[0]==pair[1]or bits<2:raise ValueError('actual role pair/directed precision')
    cols=extensions(P,len(FIELDS))
    if not cols:status['no_refinements']=True;return
    F0=Factory(G,pair,1);fee0=F0.payload(P);mf=min(F0.payload(q)for _,_,_,q in cols)
    if cp_cap is not None and len(F0.old)+mf>cp_cap:
        status['minimum_code_excluded']=True;return
    try:
        if means is not None and (means.S is not S or means.pair!=pair or means.scale!=scale):
            raise ValueError('actual same-scope paired mean packet')
        B=Budget(G,W,records,0 if means is None else means.records);B.charge(2*S.N,0,'actual coarsest role pair count')
        U0=min(G.called,sum(S.Y.count(y)for y in pair))*scale
        status['coarse_raw_upper']=U0
        if U0-8*mf*scale<=threshold_ticks:
            status['all_rate_excluded']=True;return
        U,info=component_upper(G,pair,B,True,means);U=min(U,U0)
        status['union_raw_upper']=U;status['union_info']=info
        if U-8*mf*scale<=threshold_ticks:
            status['all_rate_excluded']=True;return
        M=Moments(G,pair,B)if means is None else means
        B1=B.more(M.records)if means is None else B
        T,miss=demand_clusters(G,M,cols,B1);del M
        extra=sum(x.records for x in T.values());B2=B.more(extra)
        status['demand_rows']=sum(len(x.I)for x in T.values());status['unseparable_best']=miss
        index={bit:q for bit,_,_,q in cols};queue=[]
        for sign,D in T.items():
            F1=Factory(G,pair,sign)
            for bit,(n,d,dl,cl,ch) in D.C.items():
                seed=index[bit];fee=F1.payload(seed)
                if (U-8*fee*scale<=threshold_ticks or
                    cp_cap is not None and len(F1.old)+fee>cp_cap):continue
                J=optimistic_selected_jensen(n,d,scale,bits)
                # A conservative acquisition route: selected evidence alone
                # cannot even optimistically pay minimum incremental key
                # code -> defer, NEVER claim actual full-source exclusion.
                if J<=8*(fee-fee0)*scale:
                    status['proxy_deferred']=status.get('proxy_deferred',0)+1;continue
                # First actual robust lower contrast evidence; then
                # optimistic selected physical-code proxy. No priors or
                # claim this is full likelihood order.
                queue.append((max(0,cl),J-8*fee*scale,J,n,sign,bit,dl,cl,ch))
        queue.sort(reverse=True)
        status['clusters_offered']=len(queue);seen=set()
        if G.key.content and S.C is None:raise ValueError('actual source content atlas')
        for _,_,J,n,sign,bit,dl,cl,ch in queue:
            B2.charge();D=T[sign];F1=Factory(G,pair,sign);seed=index[bit]
            W0=Bridge(B2,len(FIELDS))
            try:
                A=Domain(Rows(S,G,True),Rows(S,G,False,D,bit),
                    len(FIELDS),(len(FIELDS),),('latest',),G.key.content,False,W0,
                    capture_ids=True)
                A.check(seed)
                def materialize(P):
                    try:B2.phys(F1.price(P));B2.charge(F1.price(P),0,'actual inverse CP materialize')
                    except (Refused,Unresolved) as e:raise InverseRefused(str(e))from e
                    return F1.wire(P)
                R=solve(A,materialize,cp_cap,F1.price,True,seed)
            except Impossible:
                status['demand_infeasible']=status.get('demand_infeasible',0)+1;continue
            except InverseRefused:
                status['search_partial']=status.get('search_partial',0)+1;continue
            if R.status!='complete':status['search_partial']=status.get('search_partial',0)+1
            # A cluster of optimistic demands can be incompatible. The
            # already source-derived seed is then a separate causal offer,
            # NOT a witness satisfying those demands. Its actual graph
            # must retain sufficient selected support before query admission.
            exact_demands=R.wire is not None
            if not exact_demands:
                if R.status=='complete':status['demand_infeasible']=status.get('demand_infeasible',0)+1
                P1=seed
                try:wire=materialize(P1)
                except InverseRefused:continue
            else:P1=R.plan;wire=R.wire
            sk=(sign,P1.columns)
            if sk in seen:continue
            B2.phys(len(wire))
            Q=Model.read(wire);fee=Q.payload_bytes
            if len(wire)!=F1.price(P1) or fee!=F1.payload(P1):
                raise ArithmeticError('actual decoded inverse role CP tariff')
            a,b=F1.keys(P1);B2.phys(16*S.N)
            G1=Graph(S,a,G.wp,G.rp,False,W,B2.cap-2*S.N-extra,reader_key=b)
            met=0
            for i,j,m in zip(D.I,D.J,D.M):
                if m>>bit&1 and G1.parent[i]==j:met+=1
                B2.charge(1,2*S.N,'actual decoded inverse demand incidence')
            if exact_demands and met!=n:
                raise ArithmeticError('same decoded inverse graph demand witness')
            if not exact_demands:
                if met*scale<=8*(fee-fee0)*scale:
                    status['seed_support_deferred']=status.get('seed_support_deferred',0)+1;continue
                status['seed_fallback']=status.get('seed_fallback',0)+1
            U1=U
            if tight:
                try:U1=min(U1,component_upper(G1,pair,B2.more(2*S.N),False,means)[0])
                except (Refused,Unresolved,MemoryError):
                    status['tight_bound_deferred']=status.get('tight_bound_deferred',0)+1
            paid=U1-8*fee*scale
            if paid<=threshold_ticks:
                seen.add(sk)
                status['candidate_excluded']=status.get('candidate_excluded',0)+1;continue
            theta=F(sign,2)
            control=base_model(G,pair,theta)
            static=static_control(G,pair,theta)
            seen.add(sk);status['offered']=status.get('offered',0)+1
            yield InverseOffer(Q,static,control,G1,G,paid,dict(
                demand_count=n,demands_met=met,exact_demands=exact_demands,
                optimistic_cluster_jensen_ticks=J,paired_evidence=(means is not None),
                selected_magnitude_lower_grid=dl,contrast_improvement_grid=(cl,ch),
                union_raw_upper=U,
                fixed_raw_upper=U1,source_key_fields=len(P1.columns),
                payload_bytes=fee,search_status=R.status,search_visited=R.visited,
                inverse_scope='fixed one-role latest sparse monomial field refinement'))
    except (Refused,Unresolved,InverseRefused,MemoryError)as e:
        status['resource_partial']=str(e)

