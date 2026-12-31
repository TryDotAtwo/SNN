from random import Random
from collections import Counter
from itertools import product
from math import comb
from fractions import Fraction as F
from pathlib import Path
import hashlib,time,json,struct
from bank_layout_codec import Codec,rank_subset,unrank_subset,rank_comp,unrank_comp,width,var
from bank_layout_arena import Arena,Store,Capacity,Option,Point,plan,nondominated
from bank_layout_slab import Slab,TicketPool,ticket_pool_plan,largest_payload

def sample_comp(R,D,J):
    a=(0,)+tuple(sorted(R.sample(range(1,D),J-1)))+(D,)
    return tuple(y-x for x,y in zip(a,a[1:]))
def controls():
    R=Random(20261231);c=Counter()
    for _ in range(200):
        A=R.randrange(1,65);J=R.randrange(1,9);D=J+R.randrange(0,30);prior=sample_comp(R,D,J);C=Codec(A,D,prior)
        h=Counter({y:R.choice([1,2,127,128,255,256,R.randrange(1,1<<18)])for y in R.sample(range(A),R.randrange(A+1))})
        W=sample_comp(R,D,J);sizes=C.sizes(h,W)
        for k,b in C.options(h,W).items():
            a,z=C.decode(b);assert a==h and z==W and C.ticket(b)==W and len(b)==sizes[k]
            c['codec']+=1
            for y in range(A):assert C.point(b,y)==(sum(h.values()),h[y]);c['points']+=1
        if h:
            H=R.randrange(1,8);h1=h.copy()
            for x in range(H):h1[R.randrange(A)]+=1
            z=sample_comp(R,D,J)
            for k in sizes:
                m,t=k;r=C.future_upper_bytes(h,W,H,m,t)
                choices=C.sizes(h1,z);valid=[sz for (m0,t0),sz in choices.items()if m0==m and (t0==t or t=='prior' or t0=='prior')]
                assert valid and max(valid)<=r;c['horizon_certificates']+=1
    for A in range(1,12):
        for k in range(A+1):
            for z in range(comb(A,k)):
                S=unrank_subset(A,k,z);assert rank_subset(S)==z;c['subset_ids']+=1
    for D in range(1,13):
        for J in range(1,D+1):
            for z in range(comb(D-1,J-1)):
                W=unrank_comp(D,J,z);assert rank_comp(W)==z;c['composition_ids']+=1
    # Arbitrary mixed left/right bulk relocations and slab fragmentation,
    # with strict capacity refusal leaving all logical old rows intact.
    for kind in ('compact','slab'):
        for _ in range(40):
            K=R.randrange(1,25);cap=R.randrange(50,260);A=Arena(K,cap)if kind=='compact'else Slab(K,cap);V=[b'']*K
            for t in range(50):
                I=R.sample(range(K),R.randrange(1,min(K,5)+1));U={i:bytes(R.randrange(256)for _ in range(R.randrange(0,30)))for i in I};Z=V.copy()
                for i,z in U.items():Z[i]=z
                ok=sum(map(len,Z))<=cap
                try:
                    if len(U)==1:
                        i=I[0];A.replace(i,U[i])if kind=='compact'else A.replace(i,U[i],len(U[i])+R.randrange(0,12))
                    elif kind=='slab':A.bulk_replace(U,{i:len(z)+R.randrange(0,12)for i,z in U.items()})
                    else:A.bulk_replace(U)
                    assert ok;V=Z
                except Capacity:assert not ok
                assert A.used()==sum(map(len,V)) and [A.read(i)for i in range(K)]==V
                if kind=='slab':
                    z=A.intervals();assert all(a[1]<=b[0]for a,b in zip(z,z[1:])) and A.reserved()<=cap
                c['arena_'+kind]+=1
    # Exact multi-resource DP versus all combinations.
    for _ in range(100):
        rows=[]
        for i in range(R.randrange(1,6)):
            rows.append(tuple(Option((i,j),bytes(R.randrange(0,8)),(R.randrange(0,8),R.randrange(0,8)))for j in range(R.randrange(1,5))))
        cap=R.randrange(0,20);wc=(R.randrange(0,20),R.randrange(0,20));feas=[]
        for q in product(*rows):
            m=sum(len(o.blob)for o in q);w=tuple(sum(o.work[j]for o in q)for j in range(2))
            if m<=cap and all(x<=y for x,y in zip(w,wc)):feas.append(Point(m,w,q))
        a=plan(rows,cap,wc);b=nondominated(feas);assert a['resolved'] and {(x.memory,x.work)for x in a['frontier']}=={(x.memory,x.work)for x in b};c['planner_optima']+=1
        cut=plan(rows,cap,wc,max_states=1)
        if not cut['resolved']:c['planner_unresolved']+=1
    # Exact ticket interning: equal rows may share a slot, one row update
    # never modifies another. Full pool refusal must preserve semantics.
    for _ in range(50):
        K=R.randrange(2,25);J=R.randrange(2,6);D=J+R.randrange(0,15);P=sample_comp(R,D,J);cap=R.randrange(0,K+1);T=TicketPool(K,D,P,cap);V=[P]*K
        for t in range(60):
            i=R.randrange(K);w=R.choice(V)if R.randrange(3)==0 else sample_comp(R,D,J)
            Z=V.copy();Z[i]=w
            ok=len(set(Z)-{P})<=cap
            try:T.update(i,w);assert ok;V=Z
            except Capacity:assert not ok
            assert [T.get(i)for i in range(K)]==V
            assert len(T.book)==len(set(V)-{P});c['cow']+=1
    # Hot-layout preference followed by exact capacity compression, no
    # approximation of counts or tickets.
    for kind in ('compact','slab'):
        for _ in range(10):
            A=32;D=16;J=3;P=(8,6,2);C=Codec(A,D,P);K=8;cap=R.randrange(70,200)
            # A declared consumer prefers dense point lookup, then actual
            # encoded bytes; no claim about measured wall time.
            S=Store(C,K,cap,preference=lambda k,n:(k[0]!='dense',n),kind=kind,reserve_visits=1 if kind=='slab'else 0)
            V=[(Counter(),P)for i in range(K)]
            for t in range(50):
                i=R.randrange(K);y=R.randrange(A);w=sample_comp(R,D,J);h=V[i][0].copy();h[y]+=1;Z=V.copy();Z[i]=(h,w)
                ok=sum(min(C.sizes(a,b).values())for a,b in Z)<=cap
                try:S.update(i,y,w);assert ok;V=Z
                except Capacity:assert not ok
                assert [S.state(i)for i in range(K)]==V;c['store_'+kind]+=1
            c['recompressed_'+kind]+=S.stat['recompressed_rows']
    return dict(counts=c,status='PASS')

def actual(root):
    from bank_layout_deploy import Decoder,record_horizon_upper
    from bank_partition_deploy import Decoder as Ref
    cp=(root/'warpeace_scale_program_mix_q8_prior_full.bin').read_bytes()
    P=Ref(cp);K=P.bank_count;raw=(b'alpha beta alpha 17. 3+5=8; beta!\n'*3);H=len(raw)+16;B=record_horizon_upper(256,P.D,P.prior,H)
    out={}
    models=[]
    for kind in ('compact','slab'):
        n=K+1 if kind=='compact'else 3*K;total=B+n*width(B);m=Decoder(cp,total,kind=kind,reserve_visits=1 if kind=='slab'else 0,required_min_payload=B)
        models.append((kind,m))
    # Actual separate observed scalar path, occasional complete vector
    # checks, then own greedy, all exact original APQ law.
    st=time.perf_counter();N=0;gg=[]
    for i,y in enumerate(raw):
        for n,m in models:
            if i in (0,7,31,len(raw)-1):assert m.exact()==P.exact()
        q=P.observe(y)
        for n,m in models:assert m.observe(y)==q
        N+=1
    for i in range(16):
        y,q=P.greedy();gg.append(y)
        for n,m in models:assert m.greedy()==(y,q)
        N+=1
    elapsed=time.perf_counter()-st
    for n,m in models:
        assert not any(hasattr(m,k)for k in ('N','C','W'))
        out[n]=m.ledger()
    # One manufactured actual ABK wire control, separate statistical law.
    # Exact frozen ABK extension from bank_partition_wire JSON; no FIT read.
    ext=bytes.fromhex('0434011b0ed1e15fd44e1931779f7e1ca240d6b166dc67287046e6ebc71e2208251b6efb64cba06631abfef2cc9e7467a96d61fdf5d717a2a32dddbdefbdfe799e6fdbe4c9')
    wire=b'ABK1'+struct.pack('<I',len(cp))+cp+ext
    assert hashlib.sha256(wire).hexdigest()=='dad443a809294b69b46039b7b6b884365b8e7a756941e5412ea42feb4cab87b4'
    M=Ref(wire);H2=26;B2=record_horizon_upper(256,M.D,M.prior,H2);m=Decoder(wire,B2+(M.bank_count+1)*width(B2),kind='compact')
    for y in raw[:H2]:assert M.observe(y)==m.observe(y)
    return dict(cp_sha=hashlib.sha256(cp).hexdigest(),raw_bytes=len(raw),generated=16,horizon=H,record_payload_bound=B,generated_sha=hashlib.sha256(bytes(gg)).hexdigest(),exact_checks=N,combined_validation_seconds=elapsed,layouts=out,abk_control=dict(wire_sha=hashlib.sha256(wire).hexdigest(),bytes=H2,ledger=m.ledger()),scope='manufactured source-only, no FIT/DEV/raw data loader',status='PASS')

def sparse_controls():
    from bank_layout_sparse import SparseArena,largest_sparse_payload
    R=Random(20261231);c=Counter()
    for _ in range(40):
        K=R.randrange(1,41);cap=R.randrange(60,300);H=R.randrange(0,K+1);A=SparseArena(K,cap,H);V=[b'']*K
        for t in range(50):
            U={i:bytes(R.randrange(256)for _ in range(R.randrange(0,30)))for i in R.sample(range(K),R.randrange(1,min(K,6)+1))};Z=V.copy()
            for i,z in U.items():Z[i]=z
            ok=sum(map(len,Z))<=cap and sum(bool(z)for z in Z)<=H
            try:A.bulk_replace(U);assert ok;V=Z
            except Capacity:assert not ok
            assert A.used()==sum(map(len,V)) and [A.read(i)for i in range(K)]==V
            assert A.active()==[i for i,z in enumerate(V)if z];c['sparse_relocations']+=1
    for K in range(1,25):
        H=R.randrange(K+1)
        for total in range(0,100):
            z=largest_sparse_payload(K,H,total)
            f=[x for x in range(total+1)if x+(K+7)//8+(H+1)*width(x)<=total]
            assert (z is None and not f)or (z is not None and z[0]==max(f));c['directory_cap']+=1
    return dict(counts=c,status='PASS')
def sparse_actual(root):
    from bank_layout_deploy import Decoder,record_horizon_upper
    from bank_partition_deploy import Decoder as Ref
    cp=(root/'warpeace_scale_program_mix_q8_prior_full.bin').read_bytes();B=Ref(cp);K=B.bank_count
    raw=b'alpha beta alpha 17. 3+5=8; beta!\n'*3;H=len(raw)+16;P=record_horizon_upper(256,B.D,B.prior,H)
    total=P+(K+7)//8+(min(K,H)+1)*width(P)
    D=Decoder(cp,total,kind='auto',max_active=H,required_min_payload=P)
    assert D.kind=='sparse'
    for y in raw:assert D.observe(y)==B.observe(y)
    out=[]
    for i in range(16):
        y,q=B.greedy();assert D.greedy()==(y,q);out.append(y)
    return dict(cp_sha=hashlib.sha256(cp).hexdigest(),raw_bytes=len(raw),generated=16,horizon=H,allocated_local_cap=total,generated_sha=hashlib.sha256(bytes(out)).hexdigest(),ledger=D.ledger(),status='PASS')
