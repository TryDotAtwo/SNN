import time,hashlib,json,urllib.request
import pyarrow as pa,pyarrow.parquet as pq
import affix_edges as A
import source_role as R
def at_budget(seq,budget):
    docs=[];tot=0
    for s in sorted(set(seq),key=lambda s:hashlib.sha256(s).digest()):
        if not s.strip():continue
        docs.append(s);tot+=len(s)
        if tot>=budget:break
    return docs
def wiki_refit(transfer):
    rev='b08601e04326c79dfdd32d625aee71d232d685c3'
    url=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{rev}/wikitext-2-raw-v1/train-00000-of-00001.parquet'
    with urllib.request.urlopen(url,timeout=60) as f:raw=f.read()
    seq=[r.encode('utf8') for r in pq.read_table(pa.BufferReader(raw),columns=['text']).column(0).to_pylist()]
    sep=len(seq)//2;tr=at_budget(seq[:sep],33108);seen=set(tr);te=at_budget((s for s in seq[sep:] if s not in seen),28974)
    B=A.baserows(tr);aff=transfer['affix'];ro=transfer['head'];out={}
    fake={'mask':aff['mask'],'identity_gate':0,'layers':[]}
    q,ac,_=A.trace(tr,B,aff['mask'],[A.ID]);ix=ac[0];dd=q[0,ix]-1
    import numpy as np,math
    g=max(range(256),key=lambda z:float(np.log1p(z/256*dd).sum()))
    simple=dict(fake,identity_gate=g)
    for name,m in [('transport_affix',aff),('fitted_id_only',simple)]:
        X=R.links(tr,B,m);Y=R.links(te,B,m);h,d=R.fit(X);v=R.score(X,h);w=R.score(Y,h)
        base=A.score(m,B,tr)[-1];evbase=A.score(m,B,te)[-1]
        out[name]=dict(model=m,head=h,train_fixed_gain=base,train_role_gain=float(v.sum()),test_fixed_gain=evbase,test_refit_role_gain=float(w.sum()),test_role_whole=float(w.sum())+evbase,diagnostics=d)
    return out
