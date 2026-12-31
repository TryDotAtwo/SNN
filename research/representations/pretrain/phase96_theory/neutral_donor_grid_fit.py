"""Code-aware exact simultaneous binary ticket block after neutral lift.
All ticket choices arbitrary nonnegative integers. Positive-mark zero
choices forbidden only in component auxiliary (not impossible raw law).
Choose each variable as higher ticket to get nonnegative denominator
increments: submodular concave log subset penalty. Exact chord mincut,
separate actual wire modes and branch at binding count/header/cap.
"""
from neutral_donor_grid import *
from donor_role_aux import Term,chord_graph,constant,scale

class Block:
    def __init__(self,P,X,marks,offers,mode):
        self.P=P;self.B=P.B;self.X=X;self.marks=marks;self.mode=mode
        self.offers=tuple(offers)
        lo={i:a for i,a,b in self.offers};self.low=X.replace(lo)
        self.groups=tuple(i for i,a,b in self.offers if a<b)
        self.M={i:(a,b)for i,a,b in self.offers};self.terms=[]
        low=dict(self.low.changes);current=dict(X.changes);t0=X.default
        fixed=self.low.price(mode)
        n0=len(low);nmin=n0;nmax=n0
        def cellfee(i,v):return (0 if v==t0 else ul(i)+ul(v))if mode==0 else ul(v)
        if mode==0:
            for i,a,b in self.offers:
                nmin-=int(a!=t0 and b==t0 and a!=b);nmax+=int(a==t0 and b!=t0 and a!=b)
            fixed+=ul(nmin)-ul(n0)
        self.min_count=nmin;self.max_count=nmax
        self.fixedfee=fixed
        self.deltafee={i:cellfee(i,b)-cellfee(i,a)for i,a,b in self.offers if a<b}
        self.min_fee=fixed+sum(min(0,v)for v in self.deltafee.values())
        # Relative to current exact raw law and current canonical wire.
        self.C=constant(8*(fixed-len(X.wire())))
        self.U=[]
        for i,a,b in self.offers:
            m=marks.grid.get(i,F(0));x=current.get(i,t0)
            if m:
                assert a>0 and x>0
                atom(self.C,F(x,a),m)
            if a<b:
                v=constant(8*self.deltafee[i])
                if m:atom(v,F(a,b),m)
                self.U.append(v)
        C,A=P.index(X);D,Z=P.index(self.low);T=Counter();G=defaultdict(list)
        for i in self.groups:
            q,k=divmod(i,P.nk);a,b=self.M[i];G[q].append((i,k,b-a))
        for j,Q in enumerate(marks.launch):
            d=P.L.D[j]
            for i,m in enumerate(Q):
                if not m:continue
                q=P.q[d.pr[i]]
                u=P.denominator(j,i,A);v=P.denominator(j,i,Z);atom(self.C,F(v,u),m)
                self.B.charge('grid binary denominator terms',len(G.get(q,()))+1)
                count=tuple((c,z*a)for c,k,z in G.get(q,())if(a:=P.count(j,i,k)))
                if count:
                    g=gcd(v,*(a for c,a in count));key=v//g,tuple((c,a//g)for c,a in count);T[key]+=m
        self.terms=tuple(Term(a,v,m)for(v,a),m in T.items())
        self.B.retain(len(self.groups)+sum(len(t.counts)for t in self.terms))
    def model(self,S):
        return self.low.replace({i:self.M[i][1]for i in S})
    def relaxed_fee(self,S):return self.fixedfee+sum(self.deltafee[i]for i in S)
    def cost(self,S):
        R=bag_add(self.C,*(self.U[j]for j,i in enumerate(self.groups)if i in S))
        for t in self.terms:R=bag_add(R,t.knot(t.x(S),1))
        return R
    def trivial_lower(self):
        # Every nonlinear penalty >=0; independently minimize each modular
        # variable exactly. Valid even if cut refuses.
        R=self.C
        for q in self.U:
            if cmp(q,Counter(),self.B)<0:R=bag_add(R,q)
        return R
    def solve(self,on_candidate=None):
        B=self.B;K=[{0,t.top}for t in self.terms];lower=self.trivial_lower();best=set();v=self.cost(best);steps=0
        try:
            if not self.groups:
                if on_candidate:on_candidate(best)
                return best,v,v,True,dict(cuts=0,knots=sum(map(len,K)))
            while True:
                z,S,log=chord_graph(self.groups,self.U,self.terms,K,1,self.C,B);steps+=1
                if cmp(z,lower,B)>0:lower=z
                q=self.cost(S)
                if cmp(q,v,B)<0:best,v=S,q
                if on_candidate:on_candidate(S)
                if cmp(z,q,B)>0:raise ArithmeticError('negative chord gap')
                if cmp(z,q,B)==0:return S,q,z,True,dict(cuts=steps,knots=sum(map(len,K)))
                n=0
                for t,V in zip(self.terms,K):
                    x=t.x(S)
                    if x not in V:V.add(x);n+=1
                if not n:raise ArithmeticError('missing integer knot')
                B.charge('grid chord refinement',n)
        except (Refuse,RecursionError,MemoryError):
            return best,v,lower,False,dict(cuts=steps,knots=sum(map(len,K)))

def normalize(X,marks,offers):
    Q=[]
    for c,ab in sorted(offers.items()):
        a,b=sorted(ab)
        if type(a)is not int or type(b)is not int or not 0<=c<X.size or a<0:raise ValueError('binary ticket choices')
        # Old positive component posterior means candidate zero gives
        # -∞ auxiliary. Raw possibility not rejected globally.
        if a==0 and marks.grid.get(c,0):
            if not b:raise ValueError('all choices have zero component auxiliary mass')
            a=b
        Q.append((c,a,b))
    return tuple(Q)

def fit_block(P,X,offers,byte_cap=None,boxes=None):
    """Global paid AUXILIARY optimum over explicit finite binary ticket
    choices, with current model separately feasible. Full exact raw
    candidate acceptance; no claim raw-global optimality.
    If starting X neutral and paid worse than OFF, OFF separately usable.
    """
    P.check(X);B=P.B;L=P.L
    # Empirical strict payable cap relative to strongest reference old.
    # Arbitrary hard cap can narrow it. Current X may be neutral code
    # above cap; OFF remains feasible.
    cap=L.cap(byte_cap);old=L.old
    if cap<len(old.wire()):raise ValueError('cap excludes OFF')
    marks=P.posterior(X);A=normalize(X,marks,offers);base_raw=P.raw(X)
    current_paid=fee(base_raw,len(X.wire()));best=old;paid=L.oldpaid
    if len(X.wire())<=cap and cmp(current_paid,paid,B)>0:best,paid=X,current_paid
    # Auxiliary loss relative current paid. Current is included if it fits;
    # otherwise retain only feasible candidates and absolute valid bounds.
    auxbest=Counter()if len(X.wire())<=cap else None;auxmodel=X if auxbest is not None else None
    # If X neutral, OFF has same raw and avoids actual grid wire.
    if cmp(base_raw,L.oldraw,B)==0:
        off=constant(8*(len(old.wire())-len(X.wire())))
        if auxbest is None or cmp(off,auxbest,B)<0:auxbest=off;auxmodel=old
    Q=[(0,A),(1,A)];pop=cuts=knots=pruned=0;complete=True;lower_pending=[];rawtests=0
    seen=set()
    def trial(M):
        nonlocal paid,best,auxbest,auxmodel,rawtests
        Z=Grid.read(M.wire(),old)
        if len(Z.wire())>cap:return
        z=P.auxiliary(X,Z,marks)
        if z is not None:
            q=bag_add(constant(8*(len(Z.wire())-len(X.wire()))),minus(z))
            if auxbest is None or cmp(q,auxbest,B)<0:auxbest=q;auxmodel=Z
        key=Z.wire()
        if key in seen:return
        seen.add(key);rawtests+=1;v=fee(P.raw(Z),len(key))
        if cmp(v,paid,B)>0:best,paid=Z,v
    try:
        while Q:
            if boxes is not None and pop>=boxes:complete=False;break
            mode,E=Q.pop();pop+=1;B.charge('grid binary boxes')
            Z=Block(P,X,marks,E,mode)
            if Z.min_fee>cap:pruned+=1;continue
            def candidate(S):trial(Z.model(S))
            S,v,l,done,meta=Z.solve(candidate);cuts+=meta['cuts'];knots+=meta['knots']
            if not done:
                lower_pending.append(l);complete=False;break
            if auxbest is not None and cmp(l,auxbest,B)>=0:pruned+=1;continue
            M=Z.model(S);mf=M.price(mode);rel=Z.relaxed_fee(S);assert mf>=rel
            if mf==rel and mf<=cap:
                # Exact cut achieved actual nominal price and hard cap.
                # Canonical min mode can only improve incumbent further.
                assert auxbest is not None and cmp(auxbest,l,B)<=0
                continue
            I=[j for j,(i,a,b)in enumerate(E)if a<b]
            if not I:
                if mf<=cap:raise ArithmeticError('leaf physical price disagrees')
                continue
            # Prefer a support-changing decision when exception count
            # ULEB width is the only relaxation. Otherwise actual byte
            # changes first, exact complete fallback if no such cell.
            j=max(I,key=lambda j:(int((E[j][1]==X.default)!=(E[j][2]==X.default)),abs(Z.deltafee[E[j][0]]),E[j][2]-E[j][1],-j))
            i,a,b=E[j]
            Q.append((mode,E[:j]+((i,b,b),)+E[j+1:]));Q.append((mode,E[:j]+((i,a,a),)+E[j+1:]))
            B.retain(len(Q)+len(seen))
    except (Refuse,RecursionError,MemoryError):complete=False
    # All unexplored boxes have a conservative universal raw-oracle lower
    # on the auxiliary objective (Jensen), with minimum checkpoint fee0.
    # Current relative objective = negative gain vs current_paid.
    if not complete or Q:
        O=bag_add(current_paid,minus(L.oracle()))
        lower_pending.append(O)
    lo=auxbest
    for z in lower_pending:
        # For resource refusal, avoid additional budgeted exact comparison:
        # choose most conservative numeric lower if unresolved.
        if lo is None or enclosure(z)[0]<enclosure(lo)[0]:lo=z
    return best,auxmodel,dict(complete=complete and not Q,boxes=pop,cut_calls=cuts,knots=knots,pruned=pruned,raw_tests=rawtests,positive_mark_cells=sum(m>0 for m in marks.grid.values()),actual_paid_gain=tuple(map(str,enclosure(bag_add(paid,minus(L.oldpaid))))),auxiliary_cost=None if auxbest is None else tuple(map(str,enclosure(auxbest))),auxiliary_lower=None if lo is None else str(enclosure(lo)[0]),cap=cap,**B.report())
