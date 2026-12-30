"""One matched routing-proposal step in a byte last-successor cache on pinned WikiText-2.
stdlib + pyarrow; no file writes. Run python3 wiki_route_split.py. Figures are top-1, not NLL.
"""
import hashlib, itertools, json, platform, time, urllib.request
from collections import Counter
import pyarrow as pa, pyarrow.parquet as pq

REV='b08601e04326c79dfdd32d625aee71d232d685c3'
WINDOW=256 # Existing branch's predeclared WikiText protocol.
A=256 # Cardinality of the byte alphabet.
def data(split):
    url=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV}/wikitext-2-raw-v1/{split}-00000-of-00001.parquet'
    with urllib.request.urlopen(url,timeout=60) as r: b=r.read()
    rows=pq.read_table(pa.BufferReader(b),columns=['text']).column(0).to_pylist()
    return ''.join(rows).encode('utf8')
def windows(raw,window):
    n=(len(raw)-1)//window*window
    for lo in range(0,n,window): yield lo,lo+window
def score(raw,default,window=WINDOW,alphabet=A):
    # W/R/J increase in correct count for moving just W, just R, or both, to a fresh slot.
    gains=[[0]*alphabet for _ in range(3)]
    W,R,J=gains
    base=uncollided=0
    for lo,hi in windows(raw,window):
        cache=[default]*alphabet
        prev_key=None
        before_run=slot=default
        for i in range(lo,hi):
            q,y=raw[i],raw[i+1]
            if i!=lo:
                p=raw[i-1]
                if p!=prev_key: before_run,prev_key=slot,p
                cache[p]=slot=q
            old=int(slot==y)
            base+=old
            hit=int(cache[q]==y)
            uncollided+=hit
            R[q]+=(default==y)-old
            J[q]+=hit-old
            if i!=lo:
                dw=(before_run==y)-old
                W[p]+=dw
                if p!=q: J[p]+=dw
    return base,uncollided,gains
def literal(raw,default,mode,a,window=WINDOW):
    # Literal full trajectory recomputation with all occurrences rerouted, no delta identities.
    correct=0
    for lo,hi in windows(raw,window):
        slots=[default,default]
        for i in range(lo,hi):
            if i>lo:
                w=(mode in ('W','J') and raw[i-1]==a)
                slots[int(w)]=raw[i]
            r=(mode in ('R','J') and raw[i]==a)
            correct+=(slots[int(r)]==raw[i+1])
    return correct
def tiny():
    # All 3-symbol strings of length four: enough for a repeated writer, a writer change,
    # an uninitialized cell, and the last-symbol target of the third read.
    checks=0
    for xs in itertools.product(range(3),repeat=4):
        for default in range(3):
            raw=bytes(xs)
            b,_,g=score(raw,default,3,3)
            for j,m in enumerate('WRJ'):
                for a in range(3):
                    assert b+g[j][a]==literal(raw,default,m,a,3)
                    checks+=1
    return checks
def bigram(train,valid,default):
    n=(len(train)-1)//WINDOW*WINDOW
    ct=Counter(zip(train[:n],train[1:n+1]))
    # No validation optimization; break equal counts by smallest byte code.
    pred=[max(range(A),key=lambda y:ct[(x,y)]) if any((x,y) in ct for y in range(A))
          else default for x in range(A)]
    m=(len(valid)-1)//WINDOW*WINDOW
    return {'train_correct':sum(v for (x,y),v in ct.items() if pred[x]==y),
            'validation_correct':sum(int(pred[x]==y) for x,y in zip(memoryview(valid)[:m],memoryview(valid)[1:m+1]))}
def main():
    t0=time.perf_counter()
    checks=tiny()
    train,valid=data('train'),data('validation')
    tn,vn=[(len(raw)-1)//WINDOW*WINDOW for raw in (train,valid)]
    frequency=Counter(memoryview(train)[1:tn+1])
    default=min(k for k,v in frequency.items() if v==max(frequency.values()))
    download_end=time.perf_counter()
    tb,tu,tg=score(train,default)
    train_end=time.perf_counter()
    winners=[[a for a,g in enumerate(d) if g==max(d)] if max(d)>0 else [] for d in tg]
    # Choices are fixed before inspecting validation and prediction receives no future byte.
    vb,vu,vg=score(valid,default)
    valid_end=time.perf_counter()
    result=[]
    for j,m in enumerate('WRJ'):
        rows=[] if winners[j] else [dict(key=None,train_correct=tb,train_increase=0,validation_correct=vb,validation_increase=0)]
        for a in winners[j]:
            vt=literal(valid,default,m,a)
            tt=literal(train,default,m,a)
            assert (tt,vt)==(tb+tg[j][a],vb+vg[j][a])
            rows.append(dict(key=a,train_correct=tt,train_increase=tg[j][a],
                             validation_correct=vt,validation_increase=vg[j][a]))
        result.append(dict(mode=m,winners=rows))
    literal_end=time.perf_counter()
    bg=bigram(train,valid,default)
    e=time.perf_counter()
    print(json.dumps(dict(protocol='single-step; joint versus W-only/R-only; frozen splits, no test',
      python=platform.python_version(),arrow=pa.__version__,dataset_revision=REV,
      joined_utf8_sha256={s:hashlib.sha256(x).hexdigest() for s,x in [('train',train),('validation',valid)]},
      all_small_checks=checks,window=WINDOW,default_byte_from_train=default,train_targets=tn,validation_targets=vn,
      collapsed={'train_correct':tb,'validation_correct':vb},
      unigram={'train_correct':frequency[default],'validation_correct':valid.count(bytes([default]),1,vn+1)},
      unconstrained_one_slot_per_byte={'train_correct':tu,'validation_correct':vu},
      bigram_train_mle=bg,comparisons=result,timing_seconds={
        'loading_plus_small_test_and_default':download_end-t0,'all_train_proposals':train_end-download_end,
        'all_validation_proposals':valid_end-train_end,'literal_replay_winners_both_splits':literal_end-valid_end,
        'bigram_control':e-literal_end}),indent=2))
if __name__=='__main__': main()
