"""NGD1 adapter to general exact multivalued normalized-ticket optimizer."""
from normalized_ticket_lattice import *
from neutral_donor_grid import Plan,Grid

def problem(P,X,marks,cells):
    P.check(X);C=set(cells)
    if any(type(c)is not int or not 0<=c<X.size for c in C):raise ValueError('offered grid cells')
    current={c:X.tickets(c)for c in sorted(C)};J={c:marks.grid.get(c,0)for c in C}
    t0=X.default;fixed_ex=tuple((c,v)for c,v in X.changes if c not in C);n0=len(fixed_ex)
    sm=Mode(len(X.prefix())+1+sum(ul(i)+ul(v)for i,v in fixed_ex),
            lambda c,v:0 if v==t0 else ul(c)+ul(v),
            lambda V:ul(n0+sum(v!=t0 for v in V.values())),
            lambda M:ul(n0+sum(t0 not in v for v in M.values())),
            'physical sparse')
    dm=Mode(X.price(1)-sum(ul(v)for v in current.values()),
            lambda c,v:ul(v),lambda V:0,lambda M:0,'physical dense')
    rows=[];Z,A=P.index(X);qcells=defaultdict(list)
    for c in C:q,k=divmod(c,P.nk);qcells[q].append((c,k))
    for j,W in enumerate(marks.launch):
        D=P.L.D[j]
        for i,m in enumerate(W):
            if not m:continue
            q=P.q[D.pr[i]]
            H={c:a for c,k in qcells[q]if(a:=P.count(j,i,k))}
            d=P.denominator(j,i,A)-sum(current[c]*a for c,a in H.items())
            assert d>0
            rows.append((d,H,m));P.B.charge('grid adapted exposures',len(qcells[q])+1)
    return Problem(current,J,rows,(sm,dm),len(X.wire()),P.B)

def fit(P,X,menus,byte_cap=None,boxes=None,route='auto'):
    L=P.L;old=L.old;B=P.B;cap=L.cap(byte_cap)
    if cap<len(old.wire()):raise ValueError('cap excludes OFF')
    Q=P.posterior(X);E=problem(P,X,Q,menus);base_raw=P.raw(X);best=old;score=L.oldpaid
    if len(X.wire())<=cap:
        v=fee(base_raw,len(X.wire()))
        if cmp(v,score,B)>0:best,score=X,v
    trials=0
    def trial(V):
        nonlocal best,score,trials
        Y=Grid.read(X.replace(V).wire(),old)
        assert len(Y.wire())==min(M.price(V)for M in E.modes)<=cap
        q=P.auxiliary(X,Y,Q);assert q is not None
        assert cmp(E.cost(V),bag_add(constant(8*(len(Y.wire())-len(X.wire()))),minus(q)),B)==0
        x=fee(P.raw(Y),len(Y.wire()));trials+=1
        if cmp(x,score,B)>0:best,score=Y,x
    V,S=minimize(E,menus,cap,boxes,route,trial)
    aux=None if V is None else X.replace(V)
    return best,aux,dict(S,actual_raw_trials=trials,paid_raw_gain=tuple(map(str,enclosure(bag_add(score,minus(L.oldpaid))))),cap=cap)
