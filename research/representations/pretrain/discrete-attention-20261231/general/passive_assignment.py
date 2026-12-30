"""Exact global passive assignment + operation fitting and forced-choice certificates.
Integer costs and locally independent fixed features/operations; no end-to-end gradient claim.
Python >=3.10, NumPy, SciPy; one external read-only public dataset download.
"""
from collections import Counter
from itertools import permutations, product
import hashlib, io, json, re, resource, tarfile, time, urllib.request
import numpy as np
from scipy.optimize import linear_sum_assignment

def certificate(costs):
    # costs[j,i,b] integer, finite; local orientation/operation b may differ by edge.
    J,K,F=costs.shape
    if J>K: raise ValueError('Injective class infeasible: more active reads than candidate writers')
    C=np.zeros((K,K),dtype=np.int64);C[:J]=np.min(costs,axis=2)
    row,p=linear_sum_assignment(C)
    assert np.array_equal(row,np.arange(K))
    chosen=C[row,p]; delta=C[:,p]-chosen[:,None] # row j takes the column of row k
    D=delta.copy()
    for k in range(K): D=np.minimum(D,D[:,k,None]+D[None,k,:])
    assert np.all(np.diag(D)==0), 'Integer certificate: negative cycle would refute optimality'
    inv=np.argsort(p)
    gap=costs-chosen[:J,None,None]+D[inv,:J].T[:,:,None]
    assert np.min(gap)==0 and np.all(gap>=0)
    return int(chosen.sum()),p[:J],gap

def micro():
    # Complete all possible 2x2 assignment matrices with 2 ops and 0/1 local losses;
    # plus every 3x3 binary matrix forcing entire alternating cycles (no op choice).
    checked=0
    for K,F in ((2,2),(3,1)):
        for flat in product(range(2),repeat=K*K*F):
            C=np.array(flat,dtype=np.int64).reshape(K,K,F)
            opt,_,gap=certificate(C)
            brute=np.full(C.shape,int(C.max())*K+1,dtype=np.int64)
            for pi in permutations(range(K)):
                for bs in product(range(F),repeat=K):
                    val=sum(C[j,i,bs[j]] for j,i in enumerate(pi))
                    for j,i in enumerate(pi): brute[j,i,bs[j]]=min(brute[j,i,bs[j]],val)
            assert np.array_equal(opt+gap,brute)
            checked+=C.size
    return checked

def parse(blob):
    examples=[]; bags=[];sizes=[];reports=0
    for ln in blob.decode('utf-8').splitlines():
        n,text=ln.split(' ',1)
        if int(n)==1: state={};last=()
        if '\t' not in text:
            sent=tuple(re.findall(r"[a-z]+",text.lower()))
            for k in set(sent): state[k]=sent
            last=sent;bags.append(sent);sizes.append(len(sent))
        else:
            # Discard all supplied supporting-sentence labels, never expose a gold answer
            # to future features, whether that answer was from training or evaluation.
            parts=text.split('\t');q=tuple(re.findall(r"[a-z]+",parts[0].lower()))
            examples.append((q,state.copy(),last,parts[1].strip().lower()))
    return examples,bags

def ops(sent,opspec):
    n=len(sent)
    return tuple((sent[a] if -n<=a<n else '') if typ=='pos' else a for typ,a in opspec)
def check(test, qs,keys,opspec,active,candidates,fixed,lastop,common,local,major):
    qi={q:i for i,q in enumerate(qs)}
    counts=Counter();certified=0;cert_correct=0;unseen=0
    for q,state,last,y in test:
        if q not in qi:
            unseen+=1
            for n in ('opt','lexical','recent','majority','independent'): counts[n]+=common==y
            continue
        j=qi[q]
        def pred(move):
            i,b=move
            return ops(state.get(keys[i],()),opspec)[b]
        counts['opt']+=pred(active[j])==y
        counts['lexical']+=(pred(fixed[j]) if fixed[j] is not None else major[j])==y
        counts['recent']+=ops(last,opspec)[lastop[j]]==y
        counts['majority']+=major[j]==y
        counts['independent']+=pred(local[j])==y
        possible={pred(z) for z in candidates[j]}
        if len(possible)==1:
            certified+=1;cert_correct+=next(iter(possible))==y
    return dict(examples=len(test),correct=dict(counts),all_ERM_agree=certified,
                unanimous_correct=cert_correct,unknown_query=unseen)

def main():
    t0=time.perf_counter();tiny=micro()
    url='https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz'
    with urllib.request.urlopen(url,timeout=60) as f: blob=f.read()
    with tarfile.open(fileobj=io.BytesIO(blob),mode='r:gz') as tar:
        def content(task,sp):
            name='qa1_single-supporting-fact' if task==1 else 'qa2_two-supporting-facts'
            path=f'tasks_1-20_v1-2/en/{name}_{sp}.txt'
            return tar.extractfile(path).read()
        trainparts=[content(t,'train') for t in (1,2)]
        # Only train members parsed to fit. Selecting (1,2) etc is predeclared.
        pieces=[parse(s) for s in trainparts]
        train=sum((x[0] for x in pieces),[]);sents=sum((x[1] for x in pieces),[])
        qs=sorted({q for q,s,last,y in train})
        freq=Counter(w for st in sents for w in set(st));keys=sorted(freq)
        labels=sorted({y for q,s,last,y in train});qi={q:i for i,q in enumerate(qs)}
        L=max(map(len,sents))
        spec=[('pos',k) for k in list(range(L))+list(range(-1,-L-1,-1))]+[('const',y) for y in labels]
        J,K,F=len(qs),len(keys),len(spec)
        C=np.zeros((J,K,F),dtype=np.int64);recent=np.zeros((J,F),dtype=np.int64)
        total=Counter();yj=[Counter() for _ in qs]
        # Cache the pure sentence->candidate tuple map (shared across all possible routings).
        from functools import lru_cache
        @lru_cache(None)
        def opcache(st): return ops(st,spec)
        for q,state,last,y in train:
            j=qi[q];total[y]+=1;yj[j][y]+=1
            for i,key in enumerate(keys):
                C[j,i]+=np.fromiter((z!=y for z in opcache(state.get(key,()))),dtype=np.int64,count=F)
            recent[j]+=np.fromiter((z!=y for z in opcache(last)),dtype=np.int64,count=F)
        opt,p,gap=certificate(C);cities=[keys[i] for i in p]
        action=[(int(i),int(np.argmin(C[j,i]))) for j,i in enumerate(p)]
        allowed=[list(map(tuple,np.argwhere(gap[j]==0).tolist())) for j in range(J)]
        lexical=[];local=[];maj=[]
        for j,q in enumerate(qs):
            common_words=set(q)&set(keys)
            k=min(common_words,key=lambda w:(freq[w],w)) if common_words else None
            lexical.append(None if k is None else (keys.index(k),int(np.argmin(C[j,keys.index(k)]))))
            local.append(tuple(map(int,np.unravel_index(np.argmin(C[j]),C[j].shape))))
            maj.append(min(yj[j],key=lambda y:(-yj[j][y],y)))
        lastop=np.argmin(recent,axis=1).tolist();common=min(total,key=lambda y:(-total[y],y))
        fit_end=time.perf_counter()
        evaluate=lambda examples:check(examples,qs,keys,spec,action,allowed,lexical,lastop,common,local,maj)
        tr=evaluate(train)
        assert tr['examples']-tr['correct']['opt']==opt
        results={};digests={}
        for t in (1,2):
            raw=content(t,'test')
            results[t]=evaluate(parse(raw)[0])
            digests[t]=dict(train=hashlib.sha256(trainparts[t-1]).hexdigest(),test=hashlib.sha256(raw).hexdigest())
    print(json.dumps(dict(certificate_micro_forced_values=tiny,K=K,J=J,F=F,url=url,
        archive_sha256=hashlib.sha256(blob).hexdigest(),member_sha256=digests,
        train=tr,test=results,pool_training_errors=opt,
        selected_routings={str(' '.join(qs[j])):[keys[i],spec[b]] for j,(i,b) in enumerate(action)},
        all_optimal_edgeop_counts=[len(a) for a in allowed],
        wall_s_through_fit_including_download=fit_end-t0, total_wall_s=time.perf_counter()-t0,
        max_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2))
if __name__=='__main__':main()
