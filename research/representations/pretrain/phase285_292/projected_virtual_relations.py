"""Source-born projected virtual relation operations.

Complete raw target event need not be reconstructible from earlier/current
arguments. A learned internal relation retains a shared typed projection
of target ports with actual reusable origins, not a hand-picked ontology
or observed raw span identity. Virtual routes are distinct from raw input
routes. Every actual candidate shape from admitted source witnesses is
enumerated by vertical posting intersections; physical CP price supplied
by owner. No answer labels or runtime future input.
"""
from dataclasses import dataclass
from collections import defaultdict
from causal_native_package import index
from joint_latent_parse import Refused
from latent_rule_provenance import Arena
from persistent_incidence_memory import Spec
from persistent_incidence_rewrite import Port,Shape,Rule,Test,Rewrite
from persistent_graph_program import Program,Template,Step
from recurrent_raw_context import append_templates
from inverse_recurrent_operations import Witness,adjacent_witnesses,_typed
from rooted_pattern_contract import Pattern,Edge

@dataclass(frozen=True,order=True)
class ShapeKey:
    trigger:int
    old:int
    old_port:int
    trigger_port:int
    target:int
    projection:tuple # ordered actual raw target positions retained
    origins:tuple # old/current typed physical port refs, one per projected port

@dataclass(frozen=True)
class Offer:
    key:ShapeKey
    support:int # actual admitted witness occurrence count, priority only
    @property
    def arity(self):return len(self.key.projection)
    def types(self,S):
        R=S.routes[index(self.key.target,len(S.routes))]
        return tuple(R.ports[index(j,len(R.ports))].namespace for j in self.key.projection)
    def construct(self,S,*,spec=None,virtual_route=None):
        """Actual distinct internal relation type and structural operation.
        Default creates one new virtual route after actual raw schema.
        Several offers may share a DECLARED same projection relation
        only when owner supplies same actual derived route/type contract.
        Equal arity/types alone do not silently equate relation symbols.
        """
        k=self.key
        if not k.projection or tuple(sorted(set(k.projection)))!=k.projection or len(k.projection)!=len(k.origins):raise ValueError("actual nonempty ordered target projection")
        base=Spec.from_schema(S);T=self.types(S);n=len(base.ports)
        if spec is None:
            spec=Spec(base.ports+(T,));virtual_route=n
        if spec.ports[:n]!=base.ports or type(virtual_route)is not int or not n<=virtual_route<len(spec.ports)or spec.ports[virtual_route]!=T:
            raise ValueError("actual distinct internal typed relation route")
        old=spec.ports[index(k.old,n)];args=spec.ports[index(k.trigger,n)]
        if old[index(k.old_port,len(old))]!=args[index(k.trigger_port,len(args))]:raise ValueError("actual typed causal link")
        shape=Shape(virtual_route,k.origins);shape.check(spec,old,args)
        identity=Shape(k.old,tuple(Port(0,j)for j in range(len(old))))
        op=Rewrite(args,(Rule(k.old,(Test(k.old_port,0,k.trigger_port),),((identity,1),(shape,1))),))
        op.check(spec)
        # Keep observed raw edge, add hypothesized internal relation,
        # then append currently observed raw event as its own route.
        temp=Template(args,(Step(5,(0,tuple(range(len(args))))),Step(1,(k.trigger,tuple(range(len(args))),1))))
        return Construction(spec,virtual_route,k.trigger,op,temp)
    def match_pattern(self,S,virtual_route,*,query_route=None,links=None,roots=()):
        """Actual derived-vs-observed motif. Default joins the projected
        virtual positions to their ORIGINAL target route ports, so a
        predicted raw-query projection can be tested after query. For
        other actual query routes, owner supplies source-induced typed
        (virtual port,query raw port) links. All compatible rows count;
        no selected source occurrence ID enters this pattern.
        """
        k=self.key;r=k.target if query_route is None else query_route
        raw=S.routes[index(r,len(S.routes))];T=self.types(S);A=tuple((i,j)for i,j in enumerate(k.projection))if links is None else tuple(links)
        if links is None and r!=k.target:raise ValueError("actual explicit learned cross-route links required")
        if any(T[index(i,len(T))]!=raw.ports[index(j,len(raw.ports))].namespace for i,j in A):raise ValueError("actual typed virtual/query motif")
        return Pattern(T,(Edge(virtual_route,tuple((i,i)for i in range(len(T))),None),Edge(r,tuple(sorted(set((j,i)for i,j in A))),None)),tuple(roots))

@dataclass(frozen=True)
class Construction:
    spec:Spec
    virtual_route:int
    trigger:int
    rewrite:Rewrite
    template:Template
    def program(self,S,patterns,modulus=None):
        A=list(append_templates(S));A[index(self.trigger,len(A))]=self.template
        return Program(self.spec,tuple(patterns),(self.rewrite,),tuple(A),modulus)

class Group:
    def __init__(self):self.n=0;self.items={}
    def add(self,O,L,A):
        self.n+=1;bit=1<<(self.n-1);w=(self.n+7)//8
        for j,R in enumerate(O):
            for p in R:
                k=j,p;a=self.items.get(k,0);z=a|bit
                L.charge(max(1,(w+7)//8))
                if not a:A.add(3+w)
                elif (z.bit_length()+7)//8>(a.bit_length()+7)//8:A.add((z.bit_length()+7)//8-(a.bit_length()+7)//8)
                self.items[k]=z

class Catalog:
    """Actual admitted raw projection support. Same graph/time witness
    semantics as inverse_recurrent_operations. Source support is NOT
    deployed activation count after earlier learned edits.
    """
    def __init__(self,S,L,records):
        if type(records)is not int or records<0:raise ValueError("actual catalog record cap")
        self.S=S;self.L=L;self.cap=records;self.A=Arena(L);self.D={};self.records=0;self.witnesses=0;self.complete=False;self.reason=None
    def add(self,w):
        if not isinstance(w,Witness):raise ValueError("actual raw chronological linked witness")
        x,y,z=w.old,w.current,w.outcome;X,Y,Z=_typed(self.S,x),_typed(self.S,y),_typed(self.S,z)
        if tuple(sorted(set(w.links)))!=w.links or any(X[index(i,len(X))]!=Y[index(j,len(Y))]for i,j in w.links):raise ValueError("actual source typed links")
        self.witnesses+=1;P=defaultdict(list)
        for i,k in enumerate(X):P[k].append(Port(0,i))
        for i,k in enumerate(Y):P[k].append(Port(1,i))
        O=tuple(tuple(P[k])for k in Z)
        if not any(O):return
        # One bit per actual occurrence/link witness in each physical
        # guard/target-route group; all compatible origin choices post it.
        for i,j in w.links:
            k=y.route,x.route,i,j,z.route;g=self.D.get(k)
            if g is None:
                if self.records>=self.cap:raise Refused("actual inverse projection records")
                self.A.add(6);self.records+=1;g=Group();self.D[k]=g
            new=sum((u,p)not in g.items for u,R in enumerate(O)for p in R)
            if self.records+new>self.cap:raise Refused("actual inverse projection records")
            self.records+=new;g.add(O,self.L,self.A)
    def consume(self,witnesses):
        try:
            for w in witnesses:self.add(w)
            self.complete=True
        except Refused as e:self.reason=str(e)
        except BaseException:self.close();raise
        finally:
            if hasattr(witnesses,"close"):witnesses.close()
        return self
    def close(self):self.D.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def offers(self,*,max_records,physical_cap=None,price=None,prefix_lower=None):
        """Complete nonempty projection+origin assignment menu within
        admitted raw witnesses and supplied exact physical cap, unless
        named cap/refusal. price(Offer) gives actual full candidate bytes;
        prefix_lower must prove lower bound for ALL extensions of the
        actual partial shape before any exclusion. Without proof no
        arity/support pruning. No source quality claimed.
        """
        if type(max_records)is not int or max_records<0 or(physical_cap is not None and(type(physical_cap)is not int or physical_cap<0))or(physical_cap is not None and price is None):
            raise ValueError("actual finite candidate/physical admission")
        L=self.L;out=[];seen=priced=excluded=0;complete=self.complete;reason=self.reason;A=Arena(L)
        try:
            # Source geometry priority only. Within group, exact projected
            # subsets selected through vertical posting intersections.
            for key,g in sorted(self.D.items(),key=lambda a:(-a[1].n,a[0])):
                T=defaultdict(list)
                for (j,p),m in sorted(g.items.items()):T[j].append((p,m))
                J=tuple(sorted(T));root=(1<<g.n)-1
                def children(a,P,R,mask):
                    for b in range(a,len(J)):
                        j=J[b]
                        for p,m in T[j]:
                            L.charge(max(1,(g.n+63)//64));z=mask&m
                            if z:
                                X=P+(j,);Y=R+(p,)
                                yield b+1,X,Y,z,Offer(ShapeKey(*key,X,Y),z.bit_count())
                stack=[iter(children(0,(),(),root))]
                while stack:
                    try:b,X,Y,z,o=next(stack[-1])
                    except StopIteration:stack.pop();continue
                    seen+=1
                    if prefix_lower is not None and physical_cap is not None and prefix_lower(o)>physical_cap:
                        excluded+=1;continue
                    if price is not None:
                        c=price(o);priced+=1
                        if type(c)is not int or c<0:raise ValueError("actual candidate full physical bytes")
                    else:c=0
                    if physical_cap is None or c<=physical_cap:
                        if len(out)>=max_records:raise Refused("actual projected virtual candidate records")
                        A.add(8+2*len(X));out.append((o,c))
                    else:excluded+=1
                    stack.append(iter(children(b,X,Y,z)))
        except Refused as e:complete=False;reason=reason or str(e)
        finally:A.close()
        out.sort(key=lambda x:(-x[0].support,x[1],x[0].key))
        return dict(offers=tuple(out),complete=complete,reason=reason,source_witnesses=self.witnesses,posting_records=self.records,visited=seen,priced=priced,excluded=excluded)

def acquire(S,frames,L,records):
    return Catalog(S,L,records).consume(adjacent_witnesses(S,frames,L))

