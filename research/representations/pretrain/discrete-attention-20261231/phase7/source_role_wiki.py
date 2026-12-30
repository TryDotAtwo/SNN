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
def wiki(transfer):
    rev='b08601e04326c79dfdd32d625aee71d232d685c3'
    url=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{rev}/wikitext-2-raw-v1/train-00000-of-00001.parquet'
    with urllib.request.urlopen(url,timeout=60) as f:raw=f.read()
    seq=[r.encode('utf8') for r in pq.read_table(pa.BufferReader(raw),columns=['text']).column(0).to_pylist()]
    sep=len(seq)//2;tr=at_budget(seq[:sep],33108);seen=set(tr);te=at_budget((s for s in seq[sep:] if s not in seen),28974)
    B=A.baserows(tr);aff=transfer['affix'];ro=transfer['head'];e=A.score(aff,B,te);X=R.links(te,B,aff);g=R.score(X,ro)
    dig=lambda ds:hashlib.sha256(b''.join(len(s).to_bytes(8,'big')+s for s in ds)).hexdigest()
    return dict(revision=rev,train_rows=len(tr),test_rows=len(te),train_raw=sum(map(len,tr)),test_raw=sum(map(len,te)),train_digest=dig(tr),test_digest=dig(te),wiki_splits_opened=['train'],raw_gain_nats={'identity_over_B':e[0],'affix_over_B':e[-1],'role_over_affix':float(g.sum()),'joint_over_B':float(g.sum())+e[-1]},eligible_target_rule_components=len(X[1]))
