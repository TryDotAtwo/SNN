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
def compact_fit(ids,y):
    # r can exceed the 32-bit packed triplet bound; use uint64 before multiplication.
    key=ids.ravel().astype(np.uint64)*np.uint64(A)+y.ravel()
    keys,counts=np.unique(key,return_counts=True);cnt=counts.astype(np.uint32)
    ctx=keys//A
    unique,starts=np.unique(ctx,return_index=True)
    ns=np.add.reduceat(cnt,starts);distinct=np.diff(np.append(starts,len(cnt)))
    mx=np.maximum.reduceat(cnt,starts)
    w=cnt==np.repeat(mx,distinct)
    _,first=np.unique(ctx[w],return_index=True)
    pred=(keys[w][first]%A).astype(np.uint8)
    return dict(keys=keys,counts=cnt,ids=unique,n=ns,d=distinct,pred=pred)
def compact_stat(table,ctx,target):
    k=ctx.astype(np.uint64)*np.uint64(A)+target
    i=np.minimum(np.searchsorted(table['keys'],k),len(table['keys'])-1)
    cnt=np.where(table['keys'][i]==k,table['counts'][i],0)
    j=np.minimum(np.searchsorted(table['ids'],ctx),len(table['ids'])-1)
    ok=table['ids'][j]==ctx
    return np.where(ok,table['n'][j],0),np.where(ok,table['d'][j],0),cnt,table['pred'][j]
def main():
    begin=time.perf_counter()
    raw,th=load('train');vraw,vh=load('validation')
    x,y,c=views(raw); vx,vy,vc=views(vraw)
    f=np.bincount(y.ravel(),minlength=A);nd=np.count_nonzero(f)
    unip=(f+nd/A)/(np.sum(f)+nd);default=int(np.argmax(f))
    base=fit(c,y);prev=cache(x,'adjacent',default)
    h=c*np.uint32(A)+prev
    tri=fit(h,y);nh=np.bincount(np.unique(tri['keys']//A)//A,minlength=2*A)
    vhctx=vc*np.uint32(A)+cache(vx,'adjacent',default)
    output={}
    for mode in ('collapsed','joint','full'):
        ts=time.perf_counter()
        k=h*np.uint32(A)+cache(x,mode,default)
        ext=compact_fit(k,y); vk=vhctx*np.uint32(A)+cache(vx,mode,default)
        child_per_parent=np.bincount((ext['ids']//A).astype(np.int64),minlength=2*A*A)
        correct0=correct1=0;b0=b1=0.;unseen=single=0
        # Use the same summation blocks as the independently completed reader experiment.
        for lo in range(0,len(vx),WINDOW):
            sl=slice(lo,lo+WINDOW);cc=vc[sl].ravel(); tt=vy[sl].ravel()
            hh=vhctx[sl].ravel(); kk=vk[sl].ravel()
            n,d,z,p=stat(base,cc,tt)
            prob=wb(n,d,z,unip[tt]);pred=np.where(n>0,p,default)
            n,d,z,p=stat(tri,hh,tt); ok=nh[cc]>1
            prob=np.where(ok,wb(n,d,z,prob),prob);pred=np.where(ok & (n>0),p,pred)
            correct0+=np.count_nonzero(pred==tt);b0-=np.log2(prob).sum()
            n,d,z,p=compact_stat(ext,kk,tt);ok=child_per_parent[hh]>1
            prob=np.where(ok,wb(n,d,z,prob),prob);pred=np.where(ok & (n>0),p,pred)
            correct1+=np.count_nonzero(pred==tt);b1-=np.log2(prob).sum()
            unseen+=np.count_nonzero(ok&(n==0));single+=np.count_nonzero(~ok)
        num=vy.size
        nonredundant=int(np.count_nonzero(child_per_parent[(ext['keys']//A)//A]>1))
        if mode=='collapsed': assert (correct0,b0)==(correct1,b1)
        output[mode]=dict(trigram_correct=int(correct0),memory_correct=int(correct1),
            trigram_bpb=float(b0/num),memory_bpb=float(b1/num),extra_correct=int(correct1-correct0),
            mean_saved_bits_per_byte=float((b0-b1)/num),conditional_nonredundant_records=nonredundant,
            extra_histogram_payload_uint64_uint32_bytes=12*nonredundant,unseen_condition=int(unseen),
            no_splitting_context=int(single),elapsed_s=time.perf_counter()-ts)
        del k,ext,vk
    print(json.dumps(dict(revision=REV,train_sha256=th,validation_sha256=vh,
        train_examples=y.size,validation_examples=vy.size,results=output,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        end_to_end_s=time.perf_counter()-begin),indent=2))
if __name__=='__main__':main()
