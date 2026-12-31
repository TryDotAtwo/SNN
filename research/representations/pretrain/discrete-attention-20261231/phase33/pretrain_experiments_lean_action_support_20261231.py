"""Fresh file-disjoint LeanDojo observed-action FIT support only. No model fit/diagnostic."""
import sys,hashlib,math,json,collections,struct,time,bisect,resource
from pathlib import Path
import pyarrow as pa,pyarrow.compute as pc,pyarrow.parquet as pq
sys.path.insert(0,'/tmp/asta_lean.aNtKbv3w')
import lean_fit as L
OLD=Path('/tmp/asta_lean.aNtKbv3w')
CAP=262144
def digest(tag,*s):return L.digest(tag,*s)
def gnew(k):return int.from_bytes(digest(b'lean-proof-action-file-v1',*k),'big')%5
def uleb(x):
 a=bytearray()
 while x>=128:a.append((x&127)|128);x>>=7
 a.append(x);return bytes(a)
def boundary(s):
 # All offered generic relative/raw-occurrence positions, prefix-free tags.
 loc=collections.defaultdict(list)
 for i,b in enumerate(s):loc[b].append(i)
 out=[]
 for p in range(len(s)+1):
  a=[b'\0'+uleb(p),b'\1'+uleb(len(s)-p)]
  if p<len(s):
   b=s[p];i=bisect.bisect_left(loc[b],p);assert loc[b][i]==p
   a.extend((bytes([2,b])+uleb(i),bytes([3,b])+uleb(len(loc[b])-1-i)))
  if p:
   b=s[p-1];i=bisect.bisect_left(loc[b],p-1);assert loc[b][i]==p-1
   a.extend((bytes([4,b])+uleb(i),bytes([5,b])+uleb(len(loc[b])-1-i)))
  out.append(tuple(a))
 return out
def residual(x,y):
 p=0
 while p<min(len(x),len(y))and x[p]==y[p]:p+=1
 q=0
 while q<min(len(x),len(y))-p and x[-1-q]==y[-1-q]:q+=1
 t=y[p:len(y)-q];end=len(x)-q
 assert x[:p]+t+x[end:]==y
 return p,end,t
def iter_occ(s,r):
 i=s.find(r)
 while i>=0:
  yield i;i=s.find(r,i+1)
def bits(m):
 while m:
  a=m&-m;yield a.bit_length()-1;m-=a
def entropy(c):
 n=sum(c);return n*math.log2(n)-sum(v*math.log2(v)for v in c if v)if n else 0.
def fitload(root):
 p=OLD/'train.parquet'
 assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==L.SHA
 P=pq.ParquetFile(p);m=P.read(columns=['url','commit','file_path','full_name']).to_pylist()
 keys=[];ordinals=[];cnt=collections.Counter();files=set()
 for z in m:
  k=tuple(z[x]for x in ('url','commit','file_path'));assert k[1]==L.COMMIT;keys.append(k+(z['full_name'],));ordinals.append(cnt[keys[-1]]);cnt[keys[-1]]+=1;files.add(k)
 oldids={z['row']for z in json.loads((OLD/'fit_manifest.json').read_text())}
 oldfiles={keys[r][:3]for r in oldids};assert len(oldfiles)==322 and all(L.group(k)!=0 for k in oldfiles)
 eligible={k for k in files if L.group(k)!=0 and k not in oldfiles};newfit={k for k in eligible if gnew(k)!=0};reserve=eligible-newfit
 assert not newfit&oldfiles and not reserve&oldfiles and all(L.group(k)!=0 for k in eligible)
 C=[];offset=0;newfit_rows=0;res_rows=sum(keys[i][:3]in reserve for i in range(len(keys)))
 for j in range(P.metadata.num_row_groups):
  n=P.metadata.row_group(j).num_rows;ix=[i for i in range(n)if keys[offset+i][:3]in newfit]
  newfit_rows+=len(ix)
  if ix:
   t=P.read_row_group(j,columns=['state','tactic','target_state']).take(pa.array(ix,pa.int64()))
   v=[pc.binary_length(pc.cast(t[k],pa.binary())).to_pylist()for k in ('state','tactic','target_state')]
   for ii,a,b,c in zip(ix,*v):
    assert all(z is not None for z in (a,b,c));r=offset+ii
    C.append((digest(b'lean-proof-action-pair-v1',*keys[r],str(ordinals[r])),r,a+b+c+3,a,b,c))
  offset+=n
 C.sort();N=0;W={}
 for h,r,w,a,b,c in C:
  if N+w>CAP:continue
  W[r]=(h,a,b,c);N+=w
  if N==CAP:break
 out=[];offset=0
 for j in range(P.metadata.num_row_groups):
  n=P.metadata.row_group(j).num_rows;ix=[i for i in range(n)if offset+i in W]
  if ix:
   t=P.read_row_group(j,columns=['state','tactic','target_state']).take(pa.array(ix,pa.int64())).to_pylist()
   for ii,z in zip(ix,t):
    r=offset+ii;h,a,b,c=W[r];x=z['state'].encode('utf8');act=z['tactic'].encode('utf8');y=z['target_state'].encode('utf8')
    assert (len(x),len(act),len(y))==(a,b,c) and all(k not in x+act+y for k in (253,254,255))
    out.append((h,r,x,act,y))
  offset+=n
 out.sort();assert len(out)==len(W)
 docs=[x+b'\xfd'+a+b'\xff'+y+b'\xfe'for h,r,x,a,y in out];assert sum(map(len,docs))==N
 root.mkdir(exist_ok=True)
 (root/'train.bin').write_bytes(b''.join(docs));(root/'raw_train.bin').write_bytes(b''.join(docs));(root/'lengths.json').write_text(json.dumps(list(map(len,docs))))
 (root/'source_lengths.json').write_text(json.dumps([len(x)+len(a)+1for h,r,x,a,y in out]))
 (root/'before_lengths.json').write_text(json.dumps([len(x)for h,r,x,a,y in out]))
 (root/'positions.bin').write_bytes(b''.join(bytes(min(255,i)for i in range(len(d)))for d in docs))
 (root/'fit_manifest.json').write_text(json.dumps([dict(row=r,id_sha=h.hex(),doc_sha=hashlib.sha256(d).hexdigest())for (h,r,*_),d in zip(out,docs)]))
 meta=dict(archive_sha=L.SHA,source_commit=L.COMMIT,old_selected_fit_files=len(oldfiles),old_reserved_all_files=sum(L.group(k)==0 for k in files),
  eligible_files=len(eligible),newfit_files=len(newfit),newfit_rows=newfit_rows,newsealed_files=len(reserve),newsealed_rows=res_rows,selected_rows=len(out),
  selected_files=len({keys[r][:3]for h,r,*_ in out}),selected_theorems=len({keys[r]for h,r,*_ in out}),raw_bytes=N,raw_sha=hashlib.sha256(b''.join(docs)).hexdigest(),doc_sha=L.docsha(docs))
 return out,meta
def support(D):
 by=collections.defaultdict(collections.Counter);exact=collections.defaultdict(collections.Counter);actions=collections.defaultdict(collections.Counter);a_term=collections.defaultdict(collections.Counter)
 changed=[];aids={};rep_index={};desc_cells=0;copy_occurrences=0
 for h,r,x,a,y in D:
  key='terminal'if y==b'no goals'else'nonterminal';exact[(x,a)][y]+=1;actions[a][y]+=1;a_term[a][key]+=1
  p,q,t=residual(x,y);sx=set(x);sa=set(a);n=len(y);b0=sum(b in sx for b in y);b1=sum(b in sx or b in sa for b in y);f,sp,lit,mx=L.factors(x+b'\xfd'+a,y)
  S=dict(rows=1,before_bytes=len(x),action_bytes=len(a),target_bytes=n,identical=int(x==y),monotone_source_lcs_bytes=L.lcs(x,y),source_copy_bytes=b0,combined_copy_bytes=b1,combined_new_bytes=n-b1,
   source_substring=int(y in x),action_substring=int(y in a),source_action_dictionary_spans=sp,unchanged_prefix_suffix_bytes=p+len(x)-q,
   canonical_splice_delete_only=int(not t and x!=y),canonical_splice_copy_source=int(bool(t)and t in x),canonical_splice_copy_action=int(bool(t)and t in a),
   canonical_splice_copy_or_delete=int(x!=y and(not t or t in x or t in a)),canonical_splice_literal_bytes=len(t),canonical_splice_deleted_bytes=q-p)
  by[key].update(S);by['all'].update(S)
  if key=='terminal'or x==y:continue
  B=boundary(x);A=boundary(a);idx=len(changed);bit=1<<idx
  aid=aids.setdefault(a,len(aids));changed.append((B[p],B[q],aid))
  keys={b'\0'+uleb(len(t))+t}
  if t:
   for field,s,bnd in ((0,x,B),(1,a,A)):
    for i in iter_occ(s,t):
     copy_occurrences+=1
     for u in bnd[i]:
      for v in bnd[i+len(t)]:keys.add(bytes([1,field])+u+v)
  desc_cells+=len(keys)
  for k in keys:rep_index[k]=rep_index.get(k,0)|bit
 # Actual exact support of offered shared programs, implicit Cartesian factor join per replacement key.
 repeated=0;unique_repeated_programs=0;coverage=0;same_action=0;copy_action=0;copy_source=0;literal=0;maxsupport=0;minwire=None;maxsupport_same=0;action_masks=collections.defaultdict(int)
 for i,(_,_,aid)in enumerate(changed):action_masks[aid]|=1<<i
 for key,mask in rep_index.items():
  if mask.bit_count()<2:continue
  repeated+=1;X={}
  for i in bits(mask):
   aa,bb,_=changed[i];v=1<<i
   for a in aa:
    for b in bb:
     k=a+b;X[k]=X.get(k,0)|v # each boundary is prefix-free; concatenation unambiguous
  for k,m in X.items():
   n=m.bit_count()
   if n<2:continue
   unique_repeated_programs+=1;coverage|=m;maxsupport=max(maxsupport,n);w=1+len(k)+len(key)
   minwire=w if minwire is None else min(minwire,w)
   if key[0]==0:literal|=m
   elif key[1]==0:copy_source|=m
   else:copy_action|=m
   for aid in {changed[i][2]for i in bits(m)}:
    s=m&action_masks[aid];u=s.bit_count()
    if u>=2:same_action|=s;maxsupport_same=max(maxsupport_same,u)
 arows=sum(sum(c.values())for c in actions.values()if sum(c.values())>=2)
 anterm=sum(v for k,c in actions.items()if sum(c.values())>=2 for y,v in c.items()if y!=b'no goals')
 duplicate_inputs=sum(sum(c.values())for c in exact.values()if sum(c.values())>1)
 ambiguous=sum(sum(c.values())for c in exact.values()if len(c)>1)
 max_exact=sum(max(c.values())for c in exact.values());modal_action=sum(max(c.values())for c in actions.values())
 modal_nonterminal=sum(max((v for y,v in c.items()if y!=b'no goals'),default=0)for c in actions.values())
 H0=entropy([by['terminal']['rows'],by['nonterminal']['rows']]);H1=sum(entropy(c.values())for c in a_term.values())
 return dict(counts={k:dict(v)for k,v in by.items()},input_ambiguity=dict(unique=len(exact),duplicated_observations=duplicate_inputs,ambiguous_observations=ambiguous,empirical_modal_correct=max_exact),
  actions=dict(distinct=len(actions),repeated_action_rows=arows,repeated_action_nonterminal_rows=anterm,maximum_action_count=max(sum(c.values())for c in actions.values()),
   action_modal_complete_exact_ceiling=modal_action,action_modal_nonterminal_exact_ceiling=modal_nonterminal,terminal_unconditioned_entropy_bits=H0,terminal_full_action_empirical_entropy_bits=H1),
  canonical_programs=dict(changed_nonterminal_rows=len(changed),replacement_cell_count=desc_cells,copy_occurrences=copy_occurrences,distinct_replacement_codes=len(rep_index),
    repeated_replacement_codes=repeated,repeated_program_codes=unique_repeated_programs,covered_repeated_program_rows=coverage.bit_count(),covered_same_action_rows=same_action.bit_count(),
    covered_action_copy_rows=copy_action.bit_count(),covered_source_copy_rows=copy_source.bit_count(),covered_literal_rows=literal.bit_count(),maximum_support=maxsupport,
    maximum_same_action_support=maxsupport_same,minimum_repeated_program_payload_bytes=minwire),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
 root=Path(sys.argv[1]);st=time.perf_counter();D,M=fitload(root);tt=time.perf_counter();S=support(D);S['metadata']=M;S['load_wall']=tt-st;S['support_wall']=time.perf_counter()-tt
 (root/'support.json').write_text(json.dumps(S));print(json.dumps(S),flush=True)

