"""Reconstruct previously defined train-only internal WikiText row split, pinned revision."""
import hashlib,base64,json,urllib.request,sys
import pyarrow as pa,pyarrow.parquet as pq
REV='b08601e04326c79dfdd32d625aee71d232d685c3'
def at_budget(seq,budget):
    rows=[];n=0
    for s in sorted(set(seq),key=lambda s:hashlib.sha256(s).digest()):
        if not s.strip():continue
        rows.append(s);n+=len(s)
        if n>=budget:break
    return rows
def main():
    url=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV}/wikitext-2-raw-v1/train-00000-of-00001.parquet'
    with urllib.request.urlopen(url,timeout=60) as f:raw=f.read()
    seq=[r.encode('utf8') for r in pq.read_table(pa.BufferReader(raw),columns=['text']).column(0).to_pylist()]
    p=len(seq)//2;tr=at_budget(seq[:p],33108);S=set(tr);dv=at_budget((s for s in seq[p:] if s not in S),28974)
    for name,ds in [('train',tr),('used',dv)]:
        dig=hashlib.sha256(b''.join(len(s).to_bytes(8,'big')+s for s in ds)).hexdigest()
        print(name,len(ds),sum(map(len,ds)),dig,file=sys.stderr)
        json.dump({'docs_base64':[base64.b64encode(x).decode() for x in ds],'digest':dig,'revision':REV},open('wiki_internal_'+name+'.json','w'))
if __name__=='__main__':main()
