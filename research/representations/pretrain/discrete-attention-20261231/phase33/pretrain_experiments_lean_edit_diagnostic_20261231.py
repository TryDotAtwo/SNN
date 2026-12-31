"""Predeclared one-use file-disjoint internal TRAIN diagnostic for frozen Lean raw models.
This command requires an explicit approval flag + freeze manifest; does not read official test.
No raw states, tactics, theorem names, or generated content written to result.
"""
import sys,json,time,collections,hashlib,math,struct,resource
from pathlib import Path
from fractions import Fraction as F
import pyarrow as pa,pyarrow.compute as pc,pyarrow.parquet as pq
import lean_fit as L
import lean_decode as D
import edit_fit as E
R=Path(__file__).resolve().parent
def split():
 f=R/'train.parquet';assert hashlib.file_digest(f.open('rb'),'sha256').hexdigest()==L.SHA
 P=pq.ParquetFile(f);meta=P.read(columns=['url','commit','file_path','full_name']).to_pylist()
 keys=[];ordinals=[];counts=collections.Counter();allowed=[];fitfiles=set()
 for v in meta:
  k=tuple(v[x]for x in ('url','commit','file_path'));assert k[1]==L.COMMIT
  a=k+(v['full_name'],);i=counts[a];counts[a]+=1;keys.append(a);ordinals.append(i)
  g=L.group(k)==0;allowed.append(g)
  if not g:fitfiles.add(k)
 old=json.loads((R/'fit_manifest.json').read_text());oldids={v['row']for v in old}
 C=[];offset=0
 for j in range(P.metadata.num_row_groups):
  n=P.metadata.row_group(j).num_rows;idx=[i for i in range(n)if allowed[offset+i]]
  if idx:
   a=P.read_row_group(j,columns=['state','target_state']).take(pa.array(idx,pa.int64()))
   x=pc.binary_length(pc.cast(a['state'],pa.binary())).to_pylist();y=pc.binary_length(pc.cast(a['target_state'],pa.binary())).to_pylist()
   for ii,m,k in zip(idx,x,y):
    rr=offset+ii;assert rr not in oldids and keys[rr][:3]not in fitfiles
    h=L.digest(b'lean-proof-pair-v1',*keys[rr],str(ordinals[rr]));C.append((h,rr,m+k+2,m,k))
  offset+=n
 C.sort();wins={};N=0
 for h,rr,w,m,k in C:
  if N+w>L.CAP:continue
  wins[rr]=(h,w,m,k);N+=w
  if N==L.CAP:break
 out=[];offset=0
 for j in range(P.metadata.num_row_groups):
  n=P.metadata.row_group(j).num_rows;idx=[i for i in range(n)if offset+i in wins]
  if idx:
   a=P.read_row_group(j,columns=['state','target_state']).take(pa.array(idx,pa.int64())).to_pylist()
   for i,v in zip(idx,a):
    rr=offset+i;h,w,m,k=wins[rr];x=v['state'].encode('utf8');y=v['target_state'].encode('utf8')
    assert len(x)==m and len(y)==k and b'\xff'not in x+y and b'\xfe'not in x+y
    out.append((h,rr,x,y+b'\xfe'))
  offset+=n
 out.sort();assert len(out)==len(wins)and sum(len(x)+len(y)+1 for _,_,x,y in out)==N
 return out,dict(rows=len(out),files=len({keys[rr][:3]for _,rr,_,_ in out}),theorems=len({keys[rr]for _,rr,_,_ in out}),raw_bytes=N,
  length_delimited_sha256=L.docsha([x+b'\xff'+y for _,_,x,y in out]),row_sha256=hashlib.sha256(b''.join(h for h,_,_,_ in out)).hexdigest(),
  first_ranked_greedy_rows_sha256=hashlib.sha256(b''.join(h for h,_,_,_ in out[:26])).hexdigest())
def pprod(a):return F(math.prod(v.numerator for v in a),math.prod(v.denominator for v in a))
def score(name,cp,A,cap,n):
 st=time.perf_counter();m=D.Decoder(cp);ct=time.perf_counter()-st
 raw=E.Q.Score();target=E.Q.Score();strata={s:E.Q.Score()for s in ('terminal','nonterminal')};by=collections.defaultdict(collections.Counter);t=time.perf_counter()
 for _,_,x,y in A:
  m.reset();p=pprod([m.observe(b)for b in x+b'\xff']);q=pprod([m.observe(b)for b in y]);assert m.phase==2
  raw.N+=len(x)+1+len(y);target.N+=len(y);E.factor(raw,p*q);E.factor(target,q)
  key='terminal'if y==b'no goals\xfe'else'nonterminal';s=strata[key];s.N+=len(y);E.factor(s,q);by[key]['rows']+=1;by[key]['source_bytes_incl_FF']+=len(x)+1
 scorewall=time.perf_counter()-t
 gen=collections.defaultdict(collections.Counter);prefill=decode=0.;hashes=hashlib.sha256()
 for _,_,x,y in A[:n]:
  m.reset();key='terminal'if y==b'no goals\xfe'else'nonterminal'
  t=time.perf_counter()
  for b in x+b'\xff':m.observe(b)
  prefill+=time.perf_counter()-t;t=time.perf_counter();out=bytearray()
  for i in range(cap):
   b=m.greedy();out.append(b);m.observe(b)
   if b==254:break
  decode+=time.perf_counter()-t
  hashes.update(struct.pack('<I',len(out)));hashes.update(out)
  for k in (key,'all'):
   g=gen[k];g['rows']+=1;g['bytes_generated']+=len(out);g['terminated']+=bool(out and out[-1]==254);g['exact_recorded_target']+=bytes(out)==y;g['reference_longer_than_cap']+=len(y)>cap
   g['capped_without_FE']+=len(out)==cap and out[-1]!=254
 result=dict(arm=name,wire=len(cp),sha256=E.sha(cp),raw_bits=raw.bits(),raw_bpb=raw.bits()/raw.N,conditional_target_bits=target.bits(),conditional_target_bpb=target.bits()/target.N,
  target_bytes=target.N,source_bytes_incl_FF=raw.N-target.N,strata={k:dict(by[k],bits=v.bits(),target_bytes=v.N,bpb=v.bits()/v.N)for k,v in strata.items()if v.N},
  greedy={k:dict(v)for k,v in gen.items()},generated_sha256=hashes.hexdigest(),compile_sec=ct,teacher_score_sec=scorewall,greedy_prefill_sec=prefill,greedy_decode_sec=decode,
  total_sec=time.perf_counter()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 print(json.dumps(result),flush=True);return result,raw,target
def main():
 assert sys.argv[1:]==['--approved-file-disjoint'];freeze=json.loads((R/'diagnostic_freeze.json').read_text())
 assert freeze['cap']==262144 and freeze['greedy_rows']==26 and freeze['greedy_cap']==2476
 cp=[]
 for a in freeze['arms']:
  p=R/a['path'];b=p.read_bytes();assert E.sha(b)==a['sha256'] and len(b)==a['wire'];cp.append((a['name'],b))
 assert len(cp)==3 and [a for a,b in cp]==['raw_full','joint_global','joint_tree']
 assert freeze['joint_tree_fit_paid']<freeze['joint_global_fit_paid']
 # Exclusive marker prevents accidental repeated heldout evaluations.
 marker=R/'diagnostic.started'
 with marker.open('x')as f:f.write(json.dumps(freeze))
 t=time.perf_counter();A,meta=split();load=time.perf_counter()-t
 print(json.dumps(dict(kind='DATA',meta=meta,wall=load)),flush=True)
 res=[];scores=[]
 for a,b in cp:
  r,p,q=score(a,b,A,freeze['greedy_cap'],freeze['greedy_rows']);res.append(r);scores.append((p,q))
 cmp={}
 for i in range(len(cp)):
  for j in range(i):
   key=cp[i][0]+'_vs_'+cp[j][0]
   cmp[key]={'raw_sign':E.Q.cmp(scores[i][0],scores[j][0]),'target_sign':E.Q.cmp(scores[i][1],scores[j][1])}
 out=dict(freeze=freeze,data=meta,load_wall=load,arms=res,exact_likelihood_signs=cmp,total_sec=time.perf_counter()-t,official_test_opened=False)
 (R/'diagnostic_result.json').write_text(json.dumps(out));print(json.dumps(dict(kind='FINAL',signs=cmp,total_sec=out['total_sec'])),flush=True)
if __name__=='__main__':main()

