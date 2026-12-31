"""FIT-only exact conjunction-key selection above the actual frozen OH1 roles.
Original base/fit/codec source imports restricted to approved named .py files.
No reserve. Existing writer source/value and all other head rows frozen.
"""
from pathlib import Path
from collections import defaultdict
import base64,gzip,json,hashlib,time,math,sys
import pretrain_native_record_key_basis_20261231 as K
import pretrain_native_record_key_exact_20261231 as X

FIT_SHA='10801bf7f97832346f2166d22415e9b9657dbb6f2d2afcb5fa249a8009364ab1'
CP_SHA='df12dd73e832de5f97829e6d828dd4408a71a9fd3eb76fba6b336f7b41cebf35'
def load(path):
    w=(path/'record_train_docs.json.gz').read_bytes();c=(path/'record_offer.bin').read_bytes()
    if hashlib.sha256(w).hexdigest()!=FIT_SHA or hashlib.sha256(c).hexdigest()!=CP_SHA:raise ValueError('wrong frozen FIT or head')
    D=[base64.b64decode(z,validate=True) for z in json.loads(gzip.decompress(w))]
    if len(D)!=30 or sum(map(len,D))!=149052:raise ValueError('wrong corpus frame')
    sys.path.insert(0,str(path));sys.path.insert(0,str(path/'critic_record_eval'))
    from pretrain_record_objects_offer import Offer
    from pretrain_record_objects_base import BG
    from pretrain_record_objects_codec import pack
    O=Offer(c);g=BG.fit(D,O.sep)
    if g.tags!=O.tags or g.wb.order!=4:raise ValueError('base role law does not match original')
    return D,c,O,g,pack(g)

def vi(n):
    r=[]
    while n>=128:r.append((n&127)|128);n>>=7
    return bytes(r+[n])
def row(ctx,s,j,S,mode,rate):
    if not rate:return b''
    if S!=tuple(sorted(set(S))):raise ValueError('noncanonical feature key')
    if not S:p=(1+mode,s,j)
    elif len(S)==1:
        a,b=S[0];p=(3+mode,s,a,j,b)
    else:p=(6+mode,s,j,len(S))+tuple(z for f in S for z in f)
    return vi(ctx[0])+vi(ctx[1])+bytes([p[0]])+b''.join(vi(x) for x in p[1:])+bytes([rate])
def oldrow(ctx,p,j):
    return vi(ctx[0])+vi(ctx[1])+bytes([p[0]])+b''.join(vi(x) for x in p[1:])+bytes([j])

def prepare(D,g,A,O):
    from pretrain_record_objects_offer import Offer
    C=defaultdict(dict);origH=defaultdict(int);origM=defaultdict(int);mass=defaultdict(list);orig_log=0.;orig_float=0.;err=0.;nfield=0
    for k,d in enumerate(D):
        H=Offer(O)
        direct=list(g.events(d))
        for v,z in zip(X.events(g,d,A),direct,strict=True):
            a,b,ctx,prefix,y,cl,p=v;c,x,Y,closed,lp,de=z
            assert (ctx,prefix,y,cl)==(c,x,Y,closed)
            i=len(mass[ctx]);mass[ctx].append(p);C[ctx][k,a]=i;nfield+=1
            lo,hi=A.log(p);err=max(err,abs((lo+hi)/2-lp))
            offer=H.offer()
            assert offer is not None
            atom,j,_=offer
            if atom is not None:
                hit=atom==y if cl else atom.startswith(y)
                if hit:origH[ctx]|=1<<i
                else:origM[ctx]+=1
                if j:
                    # Only diagnostic original float objective, matched exact mass law above.
                    if hit:
                        q=math.log(j/256)-lp;r=math.log1p(-j/256);m=max(q,r);orig_float+=m+math.log(math.exp(q-m)+math.exp(r-m))
                    else:orig_float+=math.log1p(-j/256)
            for c in d[a:b]:H.observe(c)
    return C,mass,origH,origM,dict(fields=nfield,original_float_gain=orig_float,max_absolute_log_diagnostic_delta=err)

def score_site(T,ctx,p,j,A,M,ids,OH,OM):
    S=X.Score(A,M);cl=K.closure(T)
    if not cl['complete']:raise RuntimeError('incomplete key menu')
    # local query order is the original within-context event order.
    assert all(K.feature_price(f)==2 for f in T.features), 'actual equal-width feature projection indices required for reported family comparator'
    assert tuple(ids[q.doc,q.start] for q in T.queries)==tuple(range(len(T.queries)))
    orig_key=((p[2],p[4]),);orig_pred=T.signature(T.masks[orig_key[0]],p[0]-3)
    assert (orig_pred[0],orig_pred[1])==(OH,OM)
    ow=oldrow(ctx,p,j);orig=(OH,OM,j,len(ow))
    # Same score signature for fixed gate and code length => exactly same
    # observed likelihood forever on this FIT tape (not future equality).
    menus={0:{},1:{}}
    for E,T0 in cl['variants'].items():
        key=min(T0,key=lambda q:(K.keywire_len(q),q))
        for mode in (0,1):
            h,m,available=T.signature(E,mode)
            family=int(len(key)>=2);w=row(ctx,p[1],p[3],key,mode,1);z=menus[family].get((h,m))
            cand=(len(w),w,key,mode,available)
            if z is None or cand[:2]<z[:2]:menus[family][h,m]=cand
    # Include OFF in single/old family and original current rate explicitly.
    best=[((0,0,0,0),b'',(),0,0),None];unresolved=[];gates={};records=[]
    for family in (0,1):
        for (h,m),(cost,_,key,mode,av) in menus[family].items():
            if (h,m) not in gates:gates[h,m]=S.gate(h,m)
            rate,ok=gates[h,m]
            if not ok:unresolved.append(('gate',family,key,mode,rate));continue
            if not rate:continue
            w=row(ctx,p[1],p[3],key,mode,rate);q=(h,m,rate,len(w))
            cand=(q,w,key,mode,av);b=best[family]
            if b is None:best[family]=cand
            else:
                v=S.compare(q,b[0])
                if v is None:unresolved.append(('rank',family,key,mode,rate))
                elif v>0 or v==0 and (len(w),w)<(len(b[1]),b[1]):best[family]=cand
            raw=A.log(S.raw(h,m,rate));records.append((family,key,mode,rate,h.bit_count(),m,av,len(w),raw))
    # Original head part is a legal old-family choice even if original
    # predicate representative differs. Ensure at least as good as original.
    oc=(orig,ow,orig_key,p[0]-3,orig[0].bit_count()+orig[1])
    v=S.compare(oc[0],best[0][0])
    if v is None:unresolved.append(('incumbent',))
    elif v>0:best[0]=oc
    b=best[0]
    if best[1] is not None:
        cmp=S.compare(best[1][0],best[0][0])
        if cmp is None:unresolved.append(('multi_vs_single',))
        elif cmp>0:b=best[1]
    def meta(c):
        if c is None:return None
        q,w,k,mo,av=c;h,m,j,price=q;raw=A.log(S.raw(h,m,j));net=tuple(v-8*price*math.log(2) for v in raw)
        return dict(key=k,mode=mo,gate=j,available=av,hits=h.bit_count(),misses=m,row_bytes=price,row_hex=w.hex(),raw_log_bounds=raw,net_log_bounds=net)
    return dict(site=ctx,original=meta(oc),best_single=meta(best[0]),best_multi=meta(best[1]),selected=meta(b),
                globally_certified=not unresolved,unresolved=unresolved,features=len(T.features),unique_features=cl['features'],
                distinct_match_intersections=len(cl['variants']),closure_attempts=cl['attempts'],closure_seconds=cl['seconds'],
                signatures=(len(menus[0]),len(menus[1])),base_pair_count=T.pair_count,packed_incidence_bytes=T.nbytes,
                comparisons=S.comparisons,unique_gate_fits=len(gates),cached_hit_factors=len(S.factors),records=records)

def run(path,precision=None):
    t=time.perf_counter();D,W,O,g,B=load(path);load_s=time.perf_counter()-t
    if precision is None:precision=X.initial_precision(sum(map(len,D)))
    A=X.Arithmetic(precision);t=time.perf_counter()
    C,M,H,Miss,info=prepare(D,g,A,W);prep_s=time.perf_counter()-t
    # Original full head exact interval, all 13 rows (verify against historical report).
    z=A.one
    for ctx,(p,j) in O.head.items():
        S=X.Score(A,M[ctx]);z=A.mul(z,S.raw(H[ctx],Miss[ctx],j))
    info['original_exact_gain_log_bounds']=A.log(z)
    t=time.perf_counter();sites=[]
    for ctx,(p,j) in O.head.items():
        if p[0] not in (3,4):continue
        T=K.compile_record(D,O.sep,O.tags,ctx,p[1],p[3])
        q=score_site(T,ctx,p,j,A,M[ctx],C[ctx],H[ctx],Miss[ctx]);sites.append(q)
    fit_s=time.perf_counter()-t
    return dict(precision=precision,load_s=load_s,base_prepare_s=prep_s,fit_s=fit_s,base_bytes=len(B),base_sha=hashlib.sha256(B).hexdigest(),
                original_wire_bytes=len(W),original_sha=hashlib.sha256(W).hexdigest(),info=info,sites=sites,
                all_globally_certified=all(x['globally_certified'] for x in sites))
if __name__=='__main__':print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
