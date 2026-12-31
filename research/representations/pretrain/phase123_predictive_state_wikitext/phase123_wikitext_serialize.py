"""Pinned WikiText-2 raw-v1 stored text row serializer, no model or test labels."""
from pathlib import Path
import argparse,re,json,hashlib,time
import pyarrow.parquet as pq
TOP=re.compile(r'^ = [^=\n]+ = \n$')
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--parquet',required=True);p.add_argument('--out',required=True);p.add_argument('--split',choices=('train','validation'),required=True);p.add_argument('--freeze-sha');a=p.parse_args();t=time.monotonic()
 if a.split=='validation' and not (a.freeze_sha and re.fullmatch(r'[0-9a-f]{64}',a.freeze_sha)):raise ValueError('prospective validation requires actual model freeze SHA256')
 path=Path(a.parquet);T=pq.read_table(path,columns=['text']);R=T.column('text').to_pylist()
 B=bytearray();O=[0];heads=0;empty=0;pre=0
 for s in R:
  if not isinstance(s,str):raise ValueError('stored text row')
  if not s:empty+=1
  if TOP.fullmatch(s):
   if len(B)>O[-1]:O.append(len(B))
   heads+=1
  elif heads==0:pre+=len(s.encode('utf-8'))
  B.extend(s.encode('utf-8'))
 if len(B)>O[-1]:O.append(len(B))
 if pre or len(O)-1!=heads:raise ValueError('unmapped nonempty preamble or empty heading document')
 out=Path(a.out+'.raw');meta=Path(a.out+'_meta.json');assert not out.exists()and not meta.exists()
 out.write_bytes(B)
 M={'scope':'pinned official stored WikiText-2 raw-v1 strings UTF-8 concatenated exactly, zero-byte rows add nothing; heading-defined document resets from supplied top-level markup; not unprocessed Wikipedia','repo':'Salesforce/wikitext','revision':'b08601e04326c79dfdd32d625aee71d232d685c3','split':a.split,'parquet_bytes':path.stat().st_size,'parquet_sha256':sha(path.read_bytes()),'stored_rows':len(R),'zero_byte_rows':empty,'heading_defined_docs':heads,'historical_paper_train_articles_approx':600,'bytes':len(B),'docs':len(O)-1,'offsets':O,'sha':sha(B),'sha256':sha(B),'document_sha256':[sha(B[x:y])for x,y in zip(O,O[1:])],'model_freeze_sha':a.freeze_sha,'freeze_sha256':a.freeze_sha,'seconds':time.monotonic()-t}
 meta.write_text(json.dumps(M,separators=(',',':')))
 print({k:v for k,v in M.items()if k not in ('offsets','document_sha256')})
if __name__=='__main__':main()
