"""WikiText-2: does the latest successor add information to a trained bigram reader?
Exploratory train/validation only, no test. pyarrow and numpy, no output file required.
"""
import collections, hashlib, json, platform, resource, time, urllib.request
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq

REV='b08601e04326c79dfdd32d625aee71d232d685c3'
A=256 # byte alphabet
WINDOW=256 # branch protocol
# These are results of the preceding TRAIN-only topology fit; validation did not set them.
FROZEN_SPLIT_KEY=32
def load(split):
    u=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV}/wikitext-2-raw-v1/{split}-00000-of-00001.parquet'
    with urllib.request.urlopen(u,timeout=60) as f: rows=pq.read_table(pa.BufferReader(f.read()),columns=['text']).column(0).to_pylist()
    raw=''.join(rows).encode()
    return np.frombuffer(raw,dtype=np.uint8),hashlib.sha256(raw).hexdigest()
def views(raw):
    n=(len(raw)-1)//WINDOW*WINDOW
    x,y=raw[:n].reshape(-1,WINDOW),raw[1:n+1].reshape(-1,WINDOW)
    c=x.astype(np.uint32)
    c[:,0]+=A # every model knows the within-window beginning; no advantage from reset metadata.
    return x,y,c
def cache(x,mode,default):
    # Independent windows vectorized; every observed predecessor→current byte is committed
    # BEFORE current-byte query, never before observing the pair's second member.
    n,t=x.shape
    rows=np.arange(n)
    value=np.full((n,A if mode=='full' else 2 if mode=='joint' else 1),
                  default, dtype=np.uint8)
    read=np.empty_like(x)
    if mode=="adjacent":
        read[:,0]=default
        read[:,1:]=x[:,:-1]
        return read
    for j in range(t):
        q=x[:,j]
        if j:
            p=x[:,j-1]
            w=p if mode=='full' else (p==FROZEN_SPLIT_KEY).astype(np.uint8) if mode=='joint' else 0
            value[rows,w]=q
        r=q if mode=='full' else (q==FROZEN_SPLIT_KEY).astype(np.uint8) if mode=='joint' else 0
        read[:,j]=value[rows,r]
    return read
def ring_literal(x,mode,d):
    read=[]
    for row in x:
        if mode=='adjacent':
            read.extend([d]+row[:-1].tolist())
            continue
        bank=[d]*({'full':A,'joint':2,'collapsed':1}[mode])
        for j,q in enumerate(row):
            address=lambda k:int(k) if mode=='full' else int(k==FROZEN_SPLIT_KEY) if mode=='joint' else 0
            if j: bank[address(row[j-1])]=q
            read.append(bank[address(q)])
    return np.array(read,dtype=np.uint8).reshape(x.shape)
def fit(ids,y):
    key=ids.ravel()*np.uint32(A)+y.ravel()
    keys,counts=np.unique(key,return_counts=True)
    # np.unique produces lexicographically sorted context/target pairs.
    counts=counts.astype(np.uint32)
    ctx=keys//A; size=int(np.max(ctx,initial=0))+1
    ns=np.bincount(ctx,weights=counts,minlength=size)
    kinds=np.bincount(ctx,minlength=size)
    pred=np.zeros(size,dtype=np.uint16);best=np.zeros(size,dtype=np.uint32)
    np.maximum.at(best,ctx,counts)
    winners=counts==best[ctx]; ix=ctx[winners]; vals=keys[winners]%A
    unique,first=np.unique(ix,return_index=True)
    pred[unique]=vals[first]
    return dict(keys=keys,counts=counts,n=ns,d=kinds,pred=pred)
def stat(tab,ctx_id,y):
    """Lookup only batch-sized arrays. n,d = 0 for unseen contexts."""
    h=ctx_id.ravel(); y=y.ravel();k=(np.uint32(A)*h+y)
    i=np.searchsorted(tab['keys'],k)
    i=np.minimum(i,len(tab['keys'])-1)
    count=np.where(tab['keys'][i]==k,tab['counts'][i],0)
    j=np.minimum(h,len(tab['n'])-1)
    valid=h<len(tab['n'])
    return (np.where(valid,tab['n'][j],0),np.where(valid,tab['d'][j],0),
            count,tab['pred'][j])
def wb(n,d,count,u):
    # Interpolated Witten-Bell: n is the number of events, d is number of distinct outcomes;
    # in empty contexts use suffix distribution. No parameter is fitted on validation.
    return np.where(n>0,(count+d*u)/np.where(n+d>0,n+d,1),u)
def evaluate(base,ext,branches,corpus,read,globprob,globmode):
    x,y,c=corpus
    # Blocks bound temporary memory; block size is a cost/implementation detail, not a training parameter.
    correct=0; nll=0.; unseen=0; skipped_single=0; nobs=0
    for lo in range(0,len(x),WINDOW):
        sl=slice(lo,lo+WINDOW);ctx=c[sl].ravel();tgt=y[sl].ravel()
        n,d,count,top=stat(base,ctx,tgt)
        prob=wb(n,d,count,globprob[tgt]);pred=np.where(n>0,top,globmode)
        if ext is not None:
            e=ctx*np.uint32(A)+read[sl].ravel()
            m,k,num,top2=stat(ext,e,tgt)
            # If data exhibit no variation for the parent context, the memory feature is
            # redundant there. Do not smooth twice on identical sufficient statistics.
            branching=branches[ctx]>1
            pred=np.where(branching & (m>0),top2,pred)
            prob=np.where(branching,wb(m,k,num,prob),prob)
            unseen+=int(np.count_nonzero(branching & (m==0)))
            skipped_single+=int(np.count_nonzero(~branching))
        correct+=np.count_nonzero(pred==tgt);nll+=float(-np.log2(prob).sum());nobs+=len(tgt)
    return dict(targets=nobs,correct=int(correct),top1=float(correct/nobs),bpb=nll/nobs,
                fallback_unseen_branch_child=unseen,single_or_unseen_parent=skipped_single)
def main():
    t0=time.perf_counter()
    ta,th=load('train');va,vh=load('validation');tload=time.perf_counter()
    train=views(ta);val=views(va);x,y,c=train
    freq=np.bincount(y.ravel(),minlength=A);d=np.count_nonzero(freq);ng=np.sum(freq)
    globprob=(freq+d/A)/(ng+d); default=int(np.argmax(freq))
    base=fit(c,y)
    common=evaluate(base,None,None,val,None,globprob,default)
    results={}
    for mode in ('collapsed','joint','full','adjacent'):
        t=time.perf_counter()
        rv=cache(val[0],mode,default);rt=cache(x,mode,default)
        # Includes the shortest/longest probe windows independent of corpus text or labels.
        for sl in (slice(0,1),slice(-1,None)):
            assert np.array_equal(rv[sl],ring_literal(val[0][sl],mode,default))
        e=c*np.uint32(A)+rt
        ext=fit(e,y)
        ctx=ext['keys']//A
        parent_children=np.unique(ctx)//A
        branches=np.bincount(parent_children,minlength=2*A)
        # Validate independence from re-smoothing on deterministic memory.
        metrics=evaluate(base,ext,branches,val,rv,globprob,default)
        if mode=='collapsed':
            assert (metrics['correct'],metrics['bpb'])==(common['correct'],common['bpb'])
        # Only branching children affect a prediction under the specified policy.
        effective=int(
            np.count_nonzero(branches[ctx//A]>1))
        results[mode]=dict(validation=metrics, empirically_distinct_parent_child_target_counts=len(ext['keys']),
            nonredundant_parent_child_target_counts=effective, extra_histogram_payload_bytes=8*effective,
            seconds=time.perf_counter()-t)
        del ext,e,rt,rv
    print(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,arrow=pa.__version__,
        dataset_revision=REV,train_utf8_sha256=th,validation_utf8_sha256=vh,window=WINDOW,
        train_targets=len(y.ravel()),seed_or_tuning='none',default_byte=default,
        base_validation=common, base_histogram_payload_bytes=len(base['keys'])*8,
        memory_results=results, process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        load_seconds=tload-t0, end_to_end_seconds=time.perf_counter()-t0),indent=2))
if __name__=='__main__':main()
