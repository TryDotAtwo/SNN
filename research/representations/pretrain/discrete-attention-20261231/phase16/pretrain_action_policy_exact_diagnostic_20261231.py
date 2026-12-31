"""Frozen root actual opcode-head exact edit benchmark; FIT only, no fit.
Requires immutable root gsm_action_head_op.json and raw TRAIN caches.
"""
import time,json,hashlib,struct,resource,math
from collections import defaultdict,Counter
from fractions import Fraction as F
import gsm_action_planner as R
import pretrain_tied_categorical_subset_20261231 as S

def load():
    t=time.perf_counter()
    W=open('gsm_action_head_op.json','rb').read();head=json.loads(W);W0={bytes.fromhex(k):v for k,v in head['weights']}
    D=[d for d in R.read_docs('gsm_qtrace.json.gz','gsm8k_train.jsonl') if R.split(d[1])!=0]
    fit=[d for d in D if R.newsplit(d[1])!=0]
    rows,p,o,l,m,meta=R.build(fit);rs=rows['op']
    assert head['result']['rows']==len(rs) and head['result']['accepted']==len(W0)
    raw_s=time.perf_counter()-t
    t=time.perf_counter();posts=defaultdict(list)
    accepted=[frozenset(i for i,a in enumerate(row[5]) if a in row[6]) for row in rs]
    T=[[0]*len(row[5]) for row in rs]
    pool={};pool_s=0.
    for i,row in enumerate(rs):
        rm=R.rowmap(row)
        t0=time.perf_counter();good=accepted[i];n=len(row[5])
        for k,aa in rm.items():
            a=sum(j in good for j in aa);bad=len(aa)-a
            plus=int(a>0 and n-len(good)-bad>0)
            minus=int(len(good)-a>0 and bad>0)
            v=pool.setdefault(k,[0,0,0]);v[0]+=1;v[1]+=plus;v[2]+=minus
        pool_s+=time.perf_counter()-t0
        for k,aa in rm.items():
            if k not in W0:continue
            posts[k].append((i,aa));w=W0[k]
            for a in aa:T[i][a]+=w
    assert set(posts)==set(W0)
    keys=sorted(W0)
    # Selected nonzero coordinate legal alternatives under {-1,0,+1}.
    # Deletion uses negative declared trit+key wire price, flip same price.
    # This is not a claim about compressed gzip marginal bytes.
    cases={k:[(-W0[k],-8*(len(R.field(k))+1)),(-2*W0[k],0)] for k in keys}
    prep_s=time.perf_counter()-t-pool_s
    t0=time.perf_counter();total=orig=plus=minus=uni=0
    for k,(n,p,m) in pool.items():
        cost=8*(len(R.field(k))+1);total+=1
        orig+=int(n>cost);plus+=int(p>cost);minus+=int(m>cost);uni+=int(max(p,m)>cost)
        assert p<=n and m<=n
    pool_s+=time.perf_counter()-t0
    assert all(pool[k][1 if W0[k]>0 else 2]>8*(len(R.field(k))+1) for k in keys)
    assert total==head['result']['raw_features'] and orig==head['result']['eligible']
    assert sum(8*(len(R.field(k))+1) for k in keys)==head['result']['code_bits']
    return T,accepted,keys,posts,cases,dict(fit_docs=len(fit),rows=len(rs),selected=len(keys),
            code_bits=sum(8*(len(R.field(k))+1) for k in keys),
            head_file_bytes=len(W),head_sha256=hashlib.sha256(W).hexdigest(),
            raw_build_s=raw_s,common_incidence_prepare_s=prep_s,
            static_sign_pool_s=pool_s,raw_features=total,total_touch_eligible_features=orig,
            sign_specific_eligible_plus=plus,sign_specific_eligible_minus=minus,sign_specific_eligible_union=uni,
            total_touch_eligible_candidate_signs=2*orig,sign_specific_eligible_candidate_signs=plus+minus,
            actual_head_base_sums=(sum(map(len,T)),sum(map(len,accepted))),
            scope='actual frozen FIT op head selected coordinate deletions and sign flips; no model mutation, no fit/test')

def direct_feature(T,C,L,cases,cached=None,use_balanced=False):
    # Independent root learn_head direct exact ratio, generalized ±2 and
    # negative price. Recompute weights per touched row unless stronger cache
    # supplied. Compute both alternatives in one pass, as root does ±1.
    F=[([],[]) for _ in cases]
    width=0
    for i,aa in L:
        if cached is None:
            e=T[i];m=min(e);P=[1<<(x-m) for x in e];Z=sum(P);M=sum(P[j] for j in C[i])
        else:
            row=cached[i];P=row.weights;Z=row.Z;M=row.M
        z=sum(P[j] for j in aa);m=sum(P[j] for j in aa if j in C[i])
        for (d,b),(num,den) in zip(cases,F):
            if d>=0:
                M1=M-m+(m<<d);Z1=Z-z+(z<<d)
            else:
                M1=((M-m)<<-d)+m;Z1=((Z-z)<<-d)+z
            n=M1*Z;q=Z1*M;width=max(width,n.bit_length(),q.bit_length())
            g=math.gcd(n,q);num.append(n//g);den.append(q//g)
    V=[]
    for (_,b),(num,den) in zip(cases,F):
        if use_balanced:n=S.balanced(num);d=S.balanced(den)
        else:n=math.prod(num);d=math.prod(den)
        if b>=0:x,y=n,d<<b
        else:x,y=n<<-b,d
        V.append((n,d,(x>y)-(x<y)))
    return V,width

def run():
    T,C,keys,posts,cases,out=load();w=8*struct.calcsize('P') # actual process word
    t=time.perf_counter();direct={};mw=0
    for k in keys:
        direct[k],s=direct_feature(T,C,posts[k],cases[k]);mw=max(mw,s)
    td=time.perf_counter()-t
    t=time.perf_counter();H=S.Head(zip(T,C));hp=time.perf_counter()-t
    # Stronger comparator caches incumbent row masses and uses balanced
    # exact products, but no grouping or bounded-mantissa cert.
    t=time.perf_counter();cache={}
    for k in keys:cache[k],_=direct_feature(T,C,posts[k],cases[k],H.rows,True)
    tc=time.perf_counter()-t
    t=time.perf_counter();ed={k:H.compile((i,j) for i,aa in posts[k] for j in aa) for k in keys}
    compile_s=time.perf_counter()-t
    t=time.perf_counter();ld={k:[ed[k].ledger(d) for d,b in cases[k]] for k in keys}
    ledger_s=time.perf_counter()-t
    t=time.perf_counter();cert={k:[S.certificate(L,b,(w//2,w)) for L,(_,b) in zip(ld[k],cases[k])] for k in keys}
    cert_s=time.perf_counter()-t
    # Every candidate exact full ratio checked, outside timed backend paths.
    t=time.perf_counter()
    for k in keys:
        for L,(_,b),a,c,v in zip(ld[k],cases[k],direct[k],cache[k],cert[k]):
            assert F(a[0],a[1])==F(c[0],c[1])==L.fraction()
            assert a[2]==c[2]==L.exact(b)==v['sign']
    verify_s=time.perf_counter()-t
    bk=Counter(v['backend'] for vv in cert.values() for v in vv)
    signs=Counter(v['sign'] for vv in cert.values() for v in vv)
    base=out['raw_build_s']+out['common_incidence_prepare_s']
    out.update(direct_root_incremental_s=td,cached_balanced_incremental_s=hp+tc,
      optimized_incremental_s=hp+compile_s+ledger_s+cert_s,
      root_end_to_end_s=base+td,cached_balanced_end_to_end_s=base+hp+tc,
      optimized_end_to_end_s=base+hp+compile_s+ledger_s+cert_s,
      head_prep_s=hp,sparse_compile_s=compile_s,ledger_s=ledger_s,certificate_s=cert_s,
      verification_s=verify_s,exact_width_max=mw,actual_process_word_bits=w,
      row_mass_bits_max=max(r.Z.bit_length() for r in H.rows),
      initial_width_bound=max(S.initial_width(r.e) for r in H.rows),
      incidence_pairs=sum(E.incidences for E in ed.values()),touched_rows_sum=sum(E.touched_rows for E in ed.values()),
      invariant_rows_sum=sum(E.invariant_rows for E in ed.values()),
      unique_histograms_sum=sum(len(E.hist) for E in ed.values()),
      odd_factor_records_sum=sum(len(L.factors) for vv in ld.values() for L in vv),
      max_odd_product_bit_bound=max(max(1,*L.bit_bounds()[1]) for vv in ld.values() for L in vv),
      exact_comparisons=len(keys)*2,certificate_backends=dict(bk),price_signs=dict(signs),
      all_exact_ratios_and_price_signs_equal=True,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return out
if __name__=='__main__':print(json.dumps(run()))
