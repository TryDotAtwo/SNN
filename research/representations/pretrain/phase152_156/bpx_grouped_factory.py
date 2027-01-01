"""Exact physical BPX1 library offer on actual old ROP semantic recipes.
No new model or wire format. Ordinary BPX1 decoder remains authority.
Grouped keys are actual canonical positive recipe IDs, not source strata.
"""
from collections import Counter
from fractions import Fraction as F
from causal_native_package import u,blob
from broad_provider_overlay import Model,Call,Port,LATEST
from persistent_broad_roles import Bank,Program
from latent_role_program import Op
import role_operator_library as RLL
from role_old_law import old_definition


def row(op):
    if not isinstance(op,Op) or op.n!=1 or op.kappa>=1:raise ValueError("actual strict unary operation")
    return op.eval((1,)),op.eval((-1,))


def direct(r,offered=()):
    a,b=r
    C=Op.table(1,r),Op.sparse(1,(((),(a+b)/2),((0,),(a-b)/2)))
    return min(tuple(offered)+C,key=lambda q:(len(q.wire()),q.wire()))


def add_bank(rows):
    """Every unary row exactly, shared rational leaves (no limb expansion)."""
    N=[];I={}
    def put(x):
        if x not in I:I[x]=len(N);N.append(x)
        return I[x]
    P=[]
    for a,b in rows:
        i,j=put((0,a)),put((0,b))
        r=i if i==j else put((1,0,i,j))
        P.append(RLL.Function(1,1,r))
    return RLL.FunctionBank(tuple(N),tuple(P))


def c(i):return u(0 if i is None else i+1)


def policy(A,n):
    """A: all legal positive recipe IDs -> call or neutral None.
    Prefix-free canonical ULEB keys. Dynamic exact min payload over
    all trie-prefix rules/defaults, for fixed call IDs. Ties prefer
    fewer rules. Count framing physically priced separately.
    """
    N=[{}];V={}
    for k,v in sorted(A.items()):
        i=0
        for b in u(k):
            j=N[i].get(b)
            if j is None:j=len(N);N[i][b]=j;N.append({})
            i=j
        if N[i] or i in V:raise AssertionError("actual prefix-free recipe code")
        V[i]=v
    # Labels NOT occurring below a node have identical child
    # requirements. Compute that single default cost instead of
    # domain x bank product; total local labels <= sum leaf depths.
    cost={};other={};choice={};fallback={}
    def go(i,p):
        C=tuple(sorted(N[i].items()))
        for b,j in C:go(j,p+bytes((b,)))
        if i in V:
            raw={V[i]:(0,0)};z=None
        else:
            z=(sum(other[j][0]for _,j in C),sum(other[j][1]for _,j in C))
            D={}
            for _,j in C:
                a=other[j]
                for v,x in cost[j].items():
                    q=D.get(v,(0,0));D[v]=(q[0]+x[0]-a[0],q[1]+x[1]-a[1])
            raw={v:(z[0]+x[0],z[1]+x[1])for v,x in D.items()}
        if not i:
            cost[i]=raw;other[i]=z;return
        # Selecting a label absent from subtree cannot improve
        # descendants versus passing any other absent label.
        B=min(((x[0]+len(blob(p))+len(c(v)),x[1]+1),c(v),v)for v,x in raw.items())
        q,_,v=B;cost[i]={};choice[i]={}
        for h,x in raw.items():
            changed=q<x
            cost[i][h]=q if changed else x;choice[i][h]=(True,v)if changed else(False,None)
        changed=z is None or q<z
        other[i]=q if changed else z;fallback[i]=(True,v)if changed else(False,None)
    go(0,b"")
    def default_key(h):
        z=cost[0].get(h,other[0])
        return (len(c(h))+z[0],z[1],c(h))
    d=min(tuple(cost[0])+(None,),key=default_key);rules=[]
    def materialize(i,p,h):
        if i:
            change,v=choice[i].get(h,fallback[i])
            if change:rules.append((p,v));h=v
        for b,j in sorted(N[i].items()):materialize(j,p+bytes((b,)),h)
    materialize(0,b"",d)
    return d,tuple(sorted(rules)),len(N)


class Factory:
    """Decode the immutable old provider ONCE for repeated proposals.
    All returned bytes are ordinary BPX1, validated by ordinary
    Model.read on chosen replay. No reconstructed private source.
    """
    def __init__(self,old):
        if type(old)is not bytes:raise ValueError("actual old portable CP")
        D=old_definition(old)
        if D.kind!="rop" or D.model.wire()!=old or D.model.channel.K!=2:raise ValueError("actual installed binary ROP semantics")
        self.old=old;self.ids=tuple(sorted({int(i)for i in D.model.ids if i}))
        if any(i<=0 for i in self.ids):raise ValueError("actual positive recipe IDs")
        self.domain=set(self.ids)
    def wire(self,B,rows,d,A,mode):
        n=len(rows);P=tuple(Program(1,0,(RLL.New(i,(RLL.Ref(0,0),)),))for i in range(n))
        C=tuple(Call(i,(Port(LATEST),))for i in range(n))
        return b"BPX1"+blob(self.old)+bytes((mode,0))+blob(Bank(B).wire())+u(n)+b"".join(blob(x.wire())for x in P)+u(n)+b"".join(blob(x.wire())for x in C)+c(d)+u(len(A))+b"".join(blob(k)+c(i)for k,i in A)
    def __call__(self,ops,shared,mode=0):
        if type(shared)is not bool or type(mode)is not int or mode not in(0,1,2)or not ops:raise ValueError("actual semantic recipe offer")
        if shared and len(ops)!=1:raise ValueError("actual one globally shared row")
        if not shared and any(type(i)is not int or i not in self.domain for i in ops):raise ValueError("actual old semantic recipe identity")
        by={};assign={}
        for i,op in ops.items():
            r=row(op)
            if r==(0,0):continue # independent neutral target
            by.setdefault(r,[]).append(op);assign[i]=r
        if not by or not self.ids:return self.old # exact neutral deletion
        if shared:
            A={i:next(iter(by))for i in self.ids}
        else:A={i:assign.get(i)for i in self.ids}
        cnt=Counter(A.values());best=None
        # Exact alternative layouts: row occupancy order and lex row
        # order. No claim optimal physical pointer allocation.
        orders={tuple(sorted(by)),tuple(sorted(by,key=lambda r:(-cnt[r],r)))}
        for rows in sorted(orders):
            I={r:i for i,r in enumerate(rows)}
            # Recipe0 has no actual LATEST, hence any call falls back
            # to independent neutral; exact dispatch need only cover
            # the complete positive recipe domain.
            d,P,_=policy({i:I.get(r)for i,r in A.items()},len(rows))
            B=RLL.FunctionBank((),tuple(RLL.Function(1,0,direct(r,by[r]))for r in rows))
            for B0 in (B,add_bank(rows)):
                w=self.wire(B0,rows,d,P,mode)
                if best is None or (len(w),w)<(len(best),best):best=w
        return best

