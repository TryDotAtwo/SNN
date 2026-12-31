"""FIT-only RF1 causal fresh lexical acquisition. All observed fields and
base fallback preserved; no heldout. Conditional all-use event objective
through both source word probabilities and finite old-name normalizers.
"""
from collections import defaultdict,Counter
from dataclasses import dataclass
from fractions import Fraction as F
from math import log,log1p,exp,fsum
from time import perf_counter
import hashlib,json
import pretrain_native_record_key_exact_20261231 as X
import pretrain_native_record_key_fit_20261231 as Old
import pretrain_native_record_fresh_deploy_20261231 as R

@dataclass(frozen=True)
class Event:
    word:bytes
    closed:bool
    mass:object
    scope:tuple
    direct:tuple # conditional Q / Q ratios per scope, None if not allowed

def prepare(D,g,head,A,return_wb=False):
    M=defaultdict(list);W=R.WBMass(g);stats=Counter();t=perf_counter()
    for d in D:
        B=R.FieldBase(g,head,A,W);start=0
        for end in range(len(d)+1):
            if end<len(d) and d[end] not in g.S:continue
            cl=end<len(d)
            if not cl and start==end:continue
            y=d[start:end];a=B.mass(y,cl);sc=[()]
            sc.append(B.scope(1))
            op=B.o.head.get(B.ctx)
            sc.append(B.scope(2) if op is not None and op[0][0] not in (0,5) else None)
            direct=[A.one]
            for k in (1,2):
                E=sc[k]
                if E is None:direct.append(None);continue
                if not E:direct.append(A.one);continue
                Z=B.normalizer(k)
                # Q has strictly positive WB law; finite excluded set.
                if not Z[0][0]:raise ArithmeticError('insufficient positive normalizer precision')
                if cl:direct.append(A.zero if y in E else A.div(A.one,Z))
                else:direct.append(A.div(A.div(B.mass(y,False,E),Z),a))
            M[B.key].append(Event(y,cl,a,tuple(sc),tuple(direct)))
            stats['fields']+=1;stats['censored']+=not cl
            if cl:B.finish(y,d[end]);start=end+1
        for k,v in B.peak().items():stats['peak_'+k]=max(stats['peak_'+k],v)
    stats['wb_probability_records']=len(W.cache);stats['wb_word_records']=len(W.wordcache)
    stats['dyadic_input_cache_records']=len(A.cached);stats['prepare_seconds']=perf_counter()-t
    return (dict(M),dict(stats),W) if return_wb else (dict(M),dict(stats))

def topology(C,k):
    def key(w):
        if k==0:return ()
        if k==1:return len(w)
        if k==2:return -1 if not w else w[-1]
        if k==3:return len(w),-1 if not w else w[-1]
        if k==4:return w
        raise ValueError('partition')
    state={key(b''):0};rows=[{}]
    def stateid(x):
        if x not in state:state[x]=len(rows);rows.append({})
        return state[x]
    for w,c in sorted(C.items()):
        i=0
        for p,b in enumerate(w):
            j=stateid(key(w[:p+1]));z=rows[i].get(b)
            if z is None:rows[i][b]=j,c
            else:
                if z[0]!=j:raise AssertionError('not unifilar congruence')
                rows[i][b]=j,z[1]+c
            i=j
        rows[i][None]=rows[i].get(None,0)+c
    return R.rows_wire(rows)

def source_menu(E):
    C=Counter(x.word for x in E if x.closed)
    if not C:return ()
    D={R.category(C):'full_table'}
    for i,k in enumerate(('iid','position','prev_byte','position+prev_byte','prefix_tree')):
        w=topology(C,i);D.setdefault(w,k)
    # Full prefix trie and literal count table are exactly same complete
    # finite law (count telescopes on each prefix). Keep cheaper wire.
    a=R.category(C);b=topology(C,4)
    if a!=b:D.pop(max((a,b),key=lambda x:(len(x),x)),None)
    return tuple((k,w) for w,k in sorted(D.items(),key=lambda x:(len(x[0]),x[0])))

def raw_score(A,R0,j):
    if not j:return A.one
    T=Counter(R0);a=A.point(F(256-j,256));b=A.point(F(j,256));p=A.one
    for r,c in T.items():
        f=A.add(a,A.mul(b,r));p=A.mul(p,A.power(f,c))
    return p

def gatefit(A,R0):
    # Floating-point proposal only; neighboring exact directed product proves
    # maximum of concave log product whenever strict inequalities resolve.
    if all(r==A.one for r in R0):return 0,A.one,True,0
    D=Counter(R0);logs=[]
    for r,c in D.items():
        if not r[1][0]:h=float('-inf')
        elif not r[0][0]:h=A.log(r)[1]
        else:h=sum(A.log(r))/2
        logs.append((h,c))
    def objective(j):
        if not j:return 0.
        a=log1p(-j/256);b=log(j/256);o=[]
        for r,c in logs:
            q=b+r;m=max(a,q);o.append(c*(m+log1p(exp(-abs(a-q)))))
        return fsum(o)
    l=0;r=255
    while l<r:
        j=(l+r)//2
        if objective(j+1)>objective(j):l=j+1
        else:r=j
    j=l;v=raw_score(A,R0,j);checked=1;ok=True
    for k in (j-1,j+1):
        if not 0<=k<=255:continue
        z=raw_score(A,R0,k);checked+=1
        cmp=A.compare(v,z)
        if cmp is None or cmp<0:ok=False
    return j,v,ok,checked

def source_ratios(A,E,q,scope):
    out=[];norm={};cache={};forbidden=0;nword=0
    for x in E:
        S=x.scope[scope]
        if S is None:raise ValueError('scope')
        if S not in norm:norm[S]=q.normalizer(S)
        Z=norm[S]
        if not Z:out.append(A.one);continue
        if Z<0:raise ArithmeticError('negative normalizer')
        k=S,x.word,x.closed
        if k not in cache:cache[k]=q.mass(x.word,x.closed,S)/Z
        n=cache[k];out.append(A.div(A.point(n),x.mass) if n else A.zero)
        if x.closed and x.word in S:forbidden+=1
    return tuple(out),dict(unique_normalizers=len(norm),unique_events=len(cache),forbidden_observed=forbidden,lexical_word_records=len(q.cache),zero_normalizers=sum(z==0 for z in norm.values()))

def candidate(A,key,E,scope,qwire,name):
    w=R.row_wire(key,scope,1,qwire);meta={}
    # Pointwise native <=1, or exact ZERO on already-seen stopped strings
    # if native Z>0. With possible zero Z fallback, still always <=1/Q.
    # Bound before constructing all products; no assumed likelihood gain.
    # Actual normalized ratios used for gate and ranking below.
    if qwire:
        q=R.Names(qwire);rat,meta=source_ratios(A,E,q,scope)
        meta.update(states=q.states,source_records=q.row_records,source_payload=q.payload_bytes)
    else:rat=tuple(x.direct[scope] for x in E)
    gate,z,ok,checked=gatefit(A,rat)
    price=len(w);net=A.shift(z,-8*price) if gate else A.one
    return dict(key=key,scope=scope,gate=gate,source=qwire,name=name,wire_bytes=price if gate else 0,
                raw=z,net=net,gate_certified=ok,product_checks=checked,meta=meta)

def off(A,key):
    return dict(key=key,scope=0,gate=0,source=b'',name='OFF',wire_bytes=0,raw=A.one,net=A.one,gate_certified=True,product_checks=0,meta={})
def best(A,key,candidates):
    # A proven strictly improving feasible witness. Compare outward
    # upper against chosen lower, unresolved contenders explicitly retained.
    z=off(A,key)
    for x in candidates:
        if not x['gate']:continue
        if X.cmp(x['net'][0],z['net'][0])>0:z=x
    unresolved=[x for x in candidates if x is not z and x['gate'] and X.cmp(x['net'][1],z['net'][0])>0]
    return z,len(unresolved)

def fit(A,head,rows):
    arms={k:{} for k in ('base_conditioned','lex_unconditioned','direct_combined','fresh_all')}
    allcand={};t=perf_counter();stats=Counter()
    for key,E in sorted(rows.items()):
        C=[];sc=[0,1]+([2] if E[0].scope[2] is not None else [])
        for s in sc[1:]:
            C.append(candidate(A,key,E,s,b'','incumbent_conditioned'));stats['candidates']+=1
        U={}
        for s in sc:
            z=A.one
            for x in E:
                if x.closed and x.word in x.scope[s]:continue
                z=A.mul(z,A.div(A.one,x.mass))
            U[s]=z
        for name,q in source_menu(E):
            for s in sc:
                w=R.row_wire(key,s,1,q)
                if X.cmp(A.shift(U[s],-8*len(w))[1],A.one[0])<=0:
                    stats['safe_code_pruned']+=1;continue
                C.append(candidate(A,key,E,s,q,name));stats['candidates']+=1
        allcand[key]=C
        for k,M in arms.items():
            if k=='base_conditioned':Q=[x for x in C if not x['source']]
            elif k=='lex_unconditioned':Q=[x for x in C if not x['scope']]
            elif k=='direct_combined':Q=[x for x in C if not x['source'] or not x['scope']]
            else:Q=C
            v,u=best(A,key,Q);M[key]=v;stats[k+'_unresolved_ranks']+=u
        stats['unresolved_gates']+=sum(not x['gate_certified'] for x in C)
        stats['product_checks']+=sum(x['product_checks'] for x in C)
    stats['fit_seconds']=perf_counter()-t
    return arms,allcand,dict(stats)

def finalize(A,head,M):
    D={k:(x['scope'],x['gate'],x['source']) for k,x in M.items() if x['gate']}
    z=A.one
    for x in M.values():z=A.mul(z,x['raw'])
    w=R.pack(head,D);assert R.unpack(w)==(head,D)
    net=A.shift(z,-8*(len(w)-len(head)))
    if X.cmp(net[0],A.one[1])<=0:
        return head,A.one,A.one,{}
    return w,z,net,{k:x for k,x in M.items() if x['gate']}

def meta(A,x):
    return {k:v for k,v in x.items() if k not in ('source','raw','net')}|dict(source_bytes=len(x['source']),raw_log_diagnostic=A.log(x['raw']),net_log_diagnostic=A.log(x['net']))

def summary(A,head,v):
    w,z,net,M=finalize(A,head,v)
    return dict(wire_bytes=len(w),sha=hashlib.sha256(w).hexdigest(),wire_hex=w.hex(),raw=z,net=net,raw_log_diagnostic=A.log(z),net_log_diagnostic=A.log(net),
                selected=[meta(A,x) for x in M.values()])
