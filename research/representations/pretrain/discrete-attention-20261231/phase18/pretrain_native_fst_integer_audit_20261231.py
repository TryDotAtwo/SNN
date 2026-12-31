"""Evaluator ONLY after NFTR/NFM1 freeze. Does not fit or fill table.
Integer local addition reference, actual learned modal law and observed cells.
"""
from collections import defaultdict,Counter,deque
import json,hashlib
import pretrain_native_fst_shared_deploy_20261231 as V
import pretrain_native_fst_20261231 as T
import pretrain_native_fst_constraints_20261231 as C

D=tuple(range(48,58));U=D+(V.PAD,)

def reference(c,a,b):
    if a==b==V.PAD:return (0,V.EOS if c==0 else 49)
    n=(0 if a==V.PAD else a-48)+(0 if b==V.PAD else b-48)+c
    return n//10,48+n%10

def table(N,counts):
    assert N.orientation==7 and N.kind=='M' and len(N.cells)==2
    rows=[];tot=Counter()
    for s in range(2): # root=carry0 is required by reference, other=carry1
        for a in U:
            for b in U:
                u=V.AI[a]*V.N+V.AI[b];d,y=N.mode_cell(s,u);e,z=reference(s,a,b)
                # Destination after EOS is semantically irrelevant to terminated law.
                ok=y==z and (z==V.EOS or d==e)
                h=counts.get((s,u),{});n=sum(h.values());observed=n>0
                fallback=(N.cells[s][u]%(V.N+1))==V.N
                r=dict(state=s,input=[None if a==V.PAD else a-48,None if b==V.PAD else b-48],
                       observed=observed,observations=n,fallback=fallback,pred_output=None if y==V.EOS else chr(y),
                       pred_state=d,ref_output=None if z==V.EOS else chr(z),ref_state=e,match=ok,
                       output_match=y==z,transition_match=(z==V.EOS or d==e))
                rows.append(r);tot['cells']+=1;tot['matching']+=int(ok);tot['observed']+=int(observed)
                tot['observed_matching']+=int(observed and ok);tot['unseen']+=int(not observed);tot['unseen_matching']+=int(not observed and ok)
                tot['fallback']+=int(fallback);tot['observations']+=n;tot['matching_observations']+=n*int(ok)
    return rows,dict(tot)

def choose_next(flag):
    # flag=(count class 0/1/2+, last zero, ended)
    n,z,e=flag
    if e:return ((V.PAD,flag),)
    out=[(a,(min(2,n+1),a==48,False)) for a in D]
    if n and (n==1 or not z):out.append((V.PAD,(n,z,True)))
    return tuple(out)

def complete(A,B,fa,fb):
    # Minimal deterministic legal continuation; no target-based choice.
    a=list(A);b=list(B)
    if not fa[2] and (fa[0]==0 or fa[0]>1 and fa[1]):a.append(49 if fa[0] else 48)
    if not fb[2] and (fb[0]==0 or fb[0]>1 and fb[1]):b.append(49 if fb[0] else 48)
    return bytes(reversed(a)),bytes(reversed(b))

def counterexample(N):
    # Finite reachable-state exploration while reference/learned outputs
    # agree on each consumed nonterminal digit. Exact state pair (s,c) and
    # canonical operand-end histories retained. Any actual mismatch is
    # verified by independent integer arithmetic after constructed input.
    start=(0,0,(0,False,False),(0,False,False));Q=deque([(start,(),())]);seen={start}
    while Q:
        (s,c,fa,fb),A,B=Q.popleft()
        for a,na in choose_next(fa):
            for b,nb in choose_next(fb):
                aa=A+(() if a==V.PAD else (a,));bb=B+(() if b==V.PAD else (b,))
                u=V.AI[a]*V.N+V.AI[b];d,y=N.mode_cell(s,u);e,z=reference(c,a,b)
                if a==b==V.PAD or y!=z:
                    x,w=complete(aa,bb,na,nb);assert x and w
                    pred=N.greedy(x,w);ref=str(int(x)+int(w)).encode()
                    if pred!=ref:return dict(a=x.decode(),b=w.decode(),prediction=None if pred is None else pred.decode(),reference=ref.decode(),
                         matched_prefix_states=len(seen))
                    # Full PP continuation already checked; if mismatch
                    # accidentally yields same raw result, keep searching.
                    if a==b==V.PAD:continue
                if y==V.EOS:continue # premature EOS would already mismatch
                k=(d,e,na,nb)
                if k not in seen:seen.add(k);Q.append((k,aa,bb))
    return None

def run(w,color):
    N=V.Native.load(w);assert N.wire_sha256=='71dcaa0f52b6b9e48c27a97559403ef8e373d21d7878638747ecbd2dd112a50f'
    Docs,h=T.read_docs('gsm8k_train.jsonl');E=[e for e in T.events(Docs,N.op,N.bound,N.left) if C.inner_fit(e)];S=T.trie(E,N.orientation)
    assert len(color)==len(S);counts=defaultdict(Counter)
    for p,R in enumerate(S):
        for u,(c,q) in R.items():counts[color[p],u].update(c)
    rows,summary=table(N,counts);example=counterexample(N)
    return dict(checkpoint_sha256=N.wire_sha256,scope='FROZEN evaluator only; all local nonnegative integer digit/PAD cells, actual learned argmax; no fills or retraining, no decimal universal claim',
        summary=summary,counterexample=example,global_exact_integer_addition=all(r['match'] for r in rows),cell_audit=rows)
