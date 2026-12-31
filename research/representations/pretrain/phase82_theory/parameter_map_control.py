"""Exact scope optimizer source checks, no corpus. One connected local
chain with previous 20-group domain size, plus actual typed J/Z adapter
on the same earlier constructed syntax. Not a performance/quality sweep."""
from fractions import Fraction as F
from math import prod
from time import perf_counter
import json
from latent_capture_factor import uv
from latent_symbolic_decision import Arena
from latent_symbolic_mdl import ScoreCompare
from parameter_map_ve import Work,inspect
from parameter_map_dispatch import solve,from_positive_roots,causal_prefix_factors
from latent_symbolic_factor import Decode
from dataclasses import dataclass
@dataclass(frozen=True)
class ChainModel:
    tickets:tuple
    pairs:tuple
    def wire(self):
        if any(type(v)!=int or v<1 for v in self.tickets)or any(not 0<=i<len(self.tickets)or not 0<=j<len(self.tickets)for i,j in self.pairs):raise ValueError('chain CP')
        return b'MPC1'+uv(len(self.tickets))+uv(len(self.pairs))+b''.join(uv(i)+uv(j)for i,j in self.pairs)+b''.join(map(uv,self.tickets))
    @classmethod
    def read(cls,w):
        if w[:4]!=b'MPC1':raise ValueError('chain CP')
        D=Decode(w,4);n,m=D.count(),D.count();R=tuple((D.u(),D.u())for _ in range(m));M=cls(tuple(D.u()for _ in range(n)),R)
        if D.i!=len(w)or M.wire()!=w:raise ValueError('canonical chain code')
        return M
    def mass(self,j,y,prefix=False):
        if prefix and not y:return F(1)
        i,k=self.pairs[j];a,b=self.tickets[i],self.tickets[k]
        return F(a if y==b'a' else b if y==b'b' else 0,a+b)
from latent_independence_compare import Compare
def mass(powers):
    z=F(1)
    for n,e in powers:z*=F(n)**e
    return z
def run():
    t0=perf_counter();n=20
    # Previous finite domain used 20 binary shared rows. The ticket
    # options here use first ULEB width boundary, not tuned by results.
    options=(1,128);A=Arena((2,)*n);D=tuple(A.leaf(i,options)for i in range(n))
    roots=[];pairs=tuple((i,i+1)for i in range(n-1))
    for i,j in pairs:
        z=A.add(D[i],D[j]);p=A.div(D[i]if i%2==0 else D[j],z);roots.append((p,1))
    # Actual portable structure frame for conditional a/b law: group
    # count and explicit frame pair map. Per group one integer ticket.
    header=b'MPC1'+uv(n)+uv(len(pairs))+b''.join(uv(i)+uv(j)for i,j in pairs)
    fees=tuple(tuple(len(uv(x))for x in options)for _ in range(n))
    source_event_stats=A.report();result=solve(A,roots,fees,len(header));z=result['result'];assert z['certified']and z['route']=='VE'
    d=z['assignment'];cp=header+b''.join(uv(options[x])for x in d);assert len(cp)==z['fee_bytes']
    M0=ChainModel.read(cp);assert M0.wire()==cp and all(M0.mass(i,b'a'if i%2==0 else b'b')==A.eval(r,d)for i,(r,n0)in enumerate(roots))
    # Strong independent chain forward max-product DP, exact rational
    # score and actual code. Not naive full-domain enumeration.
    C=ScoreCompare();V=[(F(1),fees[0][j],(j,))for j in range(2)]
    for i,j in pairs:
        Q=[]
        for b,v in enumerate(options):
            best=None
            for a,u in enumerate(options):
                p=F(u if i%2==0 else v,u+v);r=V[a];x=(r[0]*p,r[1]+fees[j][b],r[2]+(b,))
                c=1 if best is None else C.cmp(x[0],x[1],best[0],best[1])
                if c>0 or c==0 and(x[1],x[2])<(best[1],best[2]):best=x
            Q.append(best)
        V=Q
    v=V[0];c=C.cmp(V[1][0],V[1][1],v[0],v[1])
    if c>0 or c==0 and(V[1][1],V[1][2])<(v[1],v[2]):v=V[1]
    assert v[2]==d and v[1]+len(header)==len(cp)and v[0]==mass(z['powers'])
    checks=4
    # Actual causal ratio adapter (on already-available prefix roots),
    # not multiplication of overlapping prefix masses. First three
    # same functions suffice for this algebraic branch.
    Q=[A.one]
    for r,n0 in roots[:3]:Q.append(A.mul(Q[-1],r))
    assert causal_prefix_factors(A,Q)==tuple(roots[:3]);checks+=1
    Z=Arena((2,));h=Z.leaf(0,(0,1));assert causal_prefix_factors(Z,(Z.one,h,h))==((h,1),(Z.one,1));checks+=1
    # Exact paid tie at first ULEB extra-byte boundary: probability
    # ratio 256 exactly offsets one byte. Cheaper code wins.
    h=Z.leaf(0,(F(1,256),F(1)));u=solve(Z,((h,1),),(fees[0],),route='VE')['result'];assert u['certified']and u['assignment']==(0,);checks+=1
    # Actual raw typed grammar J/Z with support changes, same earlier
    # constructed six-rule syntax (no corpus). All observations are
    # independent complete/prefix frames by construction.
    from phase75_sync_grammar import Rule,Model
    from phase75_sync_inside import Inside
    from typed_interface_bank import Shape
    from typed_interface_forest import Learn,Observation
    rules=tuple(sorted((Rule((b"x",),(b"a",)),Rule((b"x",),(b"b",)),Rule((b"xx",),(b"c",)),
        Rule((b"(",0,b")"),(0,0)),
        Rule((b"[",0,1,2,b"]"),(2,b"|",0,1,2)),
        Rule((b"{",*range(7),b"}"),(6,b".",0,3,6))),key=Rule.wire))
    G=Model(b'UNIFORM257',b'\n',tuple(r.wire()for r in rules),(1,1));gw=G.wire();prefix=b'STY1'+uv(len(gw))+gw
    sh=Shape(1,1,tuple(r.arity for r in rules));R=[[(1,)]for w in sh.widths]
    for j,r in enumerate(rules):
        if r.Y in ((b'a',),(b'b',)):R[sh.start(j,0)]=[(0,),(1,)]
    O=(Observation(b'x',b'a',False,F(1,257**2),F(1,2)),Observation(b'(x)',b'a',True,F(1,257),F(1,2)),
       Observation(b'z',b'a',False,F(1,257**2),F(1,2)))
    P=Inside(rules,(1,)*len(rules),32*1024*1024,60);L=Learn(P,sh,R,O)
    choices=(tuple(map(len,L.options)),{k:(k[0],tuple(v[k[1]]for v in L.options[k[0]]))for k in L.C.vars})
    B,E=from_positive_roots(L.C,choices,L.O,L.roots);fixed=len(prefix)+len(sh.header())
    # Same actual row-code fee and raw event roots, direct global ADD
    # and local VE exact on this small domain; no retuning observations.
    a=solve(B,E,L.fees,fixed,route='VE')['result']
    b=solve(B,E,L.fees,fixed,route='global_ADD')['result']
    assert a['certified']and b['certified']and a['assignment']==b['assignment']and a['fee_bytes']==b['fee_bytes']and mass(a['powers'])==b['mass'];checks+=1
    w=prefix+L.wire(a['assignment']);V,_=L.evaluate(a['assignment']);assert len(w)==a['fee_bytes']and L.mass(V)==mass(a['powers']);checks+=1
    # Zero global objective cannot use positive local tie witnesses.
    # Exact cheapest lex assignment regardless prior factors.
    c=solve(B,tuple(E)+((B.zero,1),),L.fees,fixed,route='VE')['result']
    cheap=tuple(min(range(len(v)),key=lambda j:(v[j],j))for v in L.fees)
    assert c['certified']and not c['positive']and c['assignment']==cheap;checks+=1
    # Capped local preparation uses global exact fallback when admitted.
    f=solve(B,E,L.fees,fixed,work=Work(max_initial_cells=0));assert f['result']['certified']and f['result']['route']=='global_ADD';checks+=1
    u=solve(B,E,L.fees,fixed,route='VE',work=Work(max_initial_cells=0));assert not u['result']['certified']and u['result']['assignment']==cheap;checks+=1
    # Global DD clone has room only for mandatory constants, next
    # nonconstant refuses; exact local fallback keeps same law.
    back=solve(B,E,L.fees,fixed,max_global_nodes=2);assert len(back['attempts'])==2 and back['result']['route']=='VE'and back['result']['certified']and back['result']['assignment']==a['assignment'];checks+=1
    print(json.dumps(dict(checks=checks,scope="source-only exact parameter-map controls; no corpus",
      chain_groups=n,chain_complete_cp_bytes=len(cp),chain_source_event_ADD=source_event_stats,chain_after_causal_adapter=A.report(),chain= result,
      chain_independent_forward_comparison=C.report(),typed_event_ADD=B.report(),typed_local=a,typed_global=b,typed_cp_bytes=len(w),
      support_zero_cheapest=c,admitted_fallback=f,refusal=u,global_cap_fallback=back,seconds=perf_counter()-t0),default=str))
if __name__=='__main__':run()
