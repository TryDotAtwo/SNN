import time,hashlib,json,urllib.request
import pyarrow as pa,pyarrow.parquet as pq
from raw_orbit_pointer import selectmask
import joint_salience as J
def take(items,k):
    out=[];n=0
    for s in items:
        out.append(s);n+=len(s)
        if n>=k:break
    return out
def data():
 rev='b08601e04326c79dfdd32d625aee71d232d685c3';url=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{rev}/wikitext-2-raw-v1/train-00000-of-00001.parquet'
 with urllib.request.urlopen(url,timeout=60) as r:a=r.read()
 seq=[s.encode() for s in pq.read_table(pa.BufferReader(a),columns=['text']).column(0).to_pylist()];m=len(seq)//2
 sort=lambda xs:sorted({s for s in xs if s.strip()},key=lambda s:hashlib.sha256(s).digest())
 l=sort(seq[:m]);r=sort(seq[m:]);oldtr=take(l,33108);seen=set(oldtr);oldte=take((s for s in r if s not in seen),28974);seen.update(oldte)
 tr=take((s for s in l if s not in seen),33108);seen.update(tr)
 te=take((s for s in r if s not in seen),28974)
 return tr,te
def main():
 tr,te=data();B=J.baserows(tr);D=selectmask(tr);t=time.perf_counter();C,Y,r,b=J.backbone(J.raw_rows(tr,B,D),B)
 h,z=J.fit(C,Y);X,V,k,e=J.backbone(J.raw_rows(te,B,D),B,r);dg=lambda ss:hashlib.sha256(b''.join(len(s).to_bytes(8,'big')+s for s in ss)).hexdigest()
 return dict(training_docs=len(tr),eval_docs=len(te),train_hash=dg(tr),eval_hash=dg(te),mask=list(D),rates=r,train=b,eval=e,train_joint_diagnostics=z,selected=h,eval_increment_nats=J.score(X,V,h),seconds_after_mask=time.perf_counter()-t)
if __name__=='__main__':print(json.dumps(main()),flush=True)
