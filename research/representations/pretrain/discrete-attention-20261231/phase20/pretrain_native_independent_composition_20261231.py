"""General finite weighted compiler for two INDEPENDENT latent strings.
Supports reversal of either child, arbitrary independent PAD-before/after,
unbounded lengths, early EOS. Shared latent aliases are not independent.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import time
import pretrain_native_fst_shared_deploy_20261231 as N
import pretrain_native_length_composition_20261231 as C

@dataclass(frozen=True)
class Operand:
    W:C.WA
    reverse:bool # True iff W emits reversed raw string
    @classmethod
    def fixed(cls,raw):
        assert all(a in N.ABC[:-1] for a in raw)
        n=len(raw)+1
        return cls(C.WA((F(1),)+(F(0),)*(n-1),
            tuple(((a,i+1,F(1)),) for i,a in enumerate(raw))+((),),
            (F(0),)*(n-1)+(F(1),)),False)
    @classmethod
    def native(cls,provider,a,b):
        return cls(C.from_native(provider,a,b),bool(provider.orientation&4))
    @classmethod
    def compiled(cls,composite):
        return cls(composite.W,composite.reverse)
    def orient(self,reverse,limit=None,max_states=None):
        W=self.W if reverse==self.reverse else self.W.reverse()
        if limit is not None:W=W.restriction(limit,max_states)
        W=W.trim()
        assert all(a in N.ABC[:-1] for R in W.edges for a,j,w in R)
        return W

def align_pair(A,B,preA,preB,pair,max_states=None):
    """Each pair of independent accepted producer paths has exactly one
    aligned input path. A shorter/equal, or B strictly shorter.
    """
    P=(A,B);pre=(preA,preB);PAD=N.PAD
    ini=[]
    for branch in (0,1):
        S,G=P[branch],P[1-branch]
        phase='lead0' if pre[branch] else 'paired'
        ini.extend(((branch,phase,p,q),a*b)
            for p,a in enumerate(S.alpha) if a
            for q,b in enumerate(G.alpha) if b)
    def expand(s):
        branch,phase,p,q=s;S,G=P[branch],P[1-branch]
        strict=branch==1;R=[];f=F(0)
        def col(a,b):return pair(a,b) if branch==0 else pair(b,a)
        def paired():
            return [(col(a,b),(branch,'paired',j,k),u*v)
                    for a,j,u in S.edges[p] for b,k,v in G.edges[q]]
        if pre[branch]:
            if phase in ('lead0','lead1'):
                # One or more leading columns required for strict branch.
                # To start short, consume both; empty short ends here.
                R.extend((col(PAD,b),(branch,'lead1',p,k),v) for b,k,v in G.edges[q])
                if not strict or phase=='lead1':
                    R.extend(paired());f=S.final[p]*G.final[q]
            elif phase=='paired':
                R.extend(paired());f=S.final[p]*G.final[q]
            else:raise ValueError(phase)
        else:
            if phase=='paired':
                R.extend(paired())
                # Equal-length completion is admitted by A-short branch only.
                if not strict:f=S.final[p]*G.final[q]
                # Stop shorter while longer consumes >=1 remaining symbol.
                if S.final[p]:
                    R.extend((col(PAD,b),(branch,'tail',-1,k),S.final[p]*v)
                        for b,k,v in G.edges[q])
            elif phase=='tail':
                R.extend((col(PAD,b),(branch,'tail',-1,k),v) for b,k,v in G.edges[q])
                f=G.final[q]
            else:raise ValueError(phase)
        return R,f
    return C.build(ini,expand,max_states)

def compose_pair(A,B,consumer,*,max_states=None,max_scc=None,limits=(None,None)):
    """A,B are independent Operand draws. Exact composed raw conditional.
    A length limit explicitly restricts that child; submass never normalized
    to one. The caller may use missing 1-mass as event bounds. No outer gates.
    """
    t=time.perf_counter();ra=bool(consumer.orientation&1);rb=bool(consumer.orientation&2)
    preA=bool(consumer.orientation&8);preB=bool(consumer.orientation&16)
    X=A.orient(ra,limits[0],max_states);Y=B.orient(rb,limits[1],max_states)
    pair=lambda a,b:N.AI[a]*N.N+N.AI[b]
    U=align_pair(X,Y,preA,preB,pair,max_states);I,hd=U.normalize(max_scc)
    ma=X.total(max_scc);mb=Y.total(max_scc)
    assert 0<=ma<=1 and 0<=mb<=1 and sum(I.alpha)==ma*mb
    W=C.consume_native(I,consumer,max_states)
    out=C.Composite(W,bool(consumer.orientation&4),consumer.marker,max_scc)
    assert out.mass==ma*mb
    return out,I,dict(operands=[X.stats(),Y.stats()],orientation=[ra,rb],prepad=[preA,preB],
        input_pretrim=U.stats(),input=I.stats(),output=W.stats(),completion=hd,
        operand_masses=[str(ma),str(mb)],mass=str(out.mass),build_s=time.perf_counter()-t)
