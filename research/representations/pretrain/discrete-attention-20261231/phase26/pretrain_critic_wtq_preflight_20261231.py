"""Independent TRAIN-only metadata/support preflight for official WikiTableQuestions 1.0.2.
No heldout TSV or heldout table body opened. No fit and no raw content emitted.
All CSV/TSV structure calculations are evaluator-side support diagnostics only.
"""
from urllib.request import Request,urlopen
from urllib.parse import urlparse
from zipfile import ZipFile
from io import BytesIO
from pathlib import PurePosixPath
from hashlib import sha256
from collections import Counter,defaultdict
import json,re,time,math,statistics
URL='https://github.com/ppasupat/WikiTableQuestions/releases/download/v1.0.2/WikiTableQuestions-1.0.2-compact.zip'
HOSTS={'github.com','release-assets.githubusercontent.com','objects.githubusercontent.com','github-releases.githubusercontent.com'}
def sha(b):return sha256(b).hexdigest()
def quantile(a,p):
 a=sorted(a);return a[min(len(a)-1,math.floor(p*(len(a)-1)))]if a else None
def unescape(x):
 # Published TSV escapes; no tokenization/NER/output semantics.
 s=x.decode('utf-8','strict')
 return re.sub(r'\\([np\\])',lambda m:{'n':'\n','p':'|','\\':'\\'}[m[1]],s)
def mention(s,q):
 # Conservative exact lexical-phrase boundary after casefold/space collapse.
 # Empty not a mention; punctuation context counted transparently.
 s=' '.join(s.casefold().split());q=' '.join(q.casefold().split())
 if not s:return False
 a=0
 while True:
  p=q.find(s,a)
  if p<0:return False
  e=p+len(s)
  if (not s[0].isalnum() or p==0 or not q[p-1].isalnum()) and (not s[-1].isalnum() or e==len(q) or not q[e].isalnum()):return True
  a=p+1
def main():
 t=time.perf_counter();req=Request(URL,headers={'User-Agent':'Research corpus reproducibility (TRAIN-only support preflight)'})
 with urlopen(req,timeout=90)as r:w=r.read();resolved=r.geturl()
 assert urlparse(resolved).scheme=='https' and urlparse(resolved).hostname in HOSTS
 z=ZipFile(BytesIO(w));infos={i.filename:i for i in z.infolist()if not i.is_dir()}
 tr=[x for x in infos if x.endswith('/data/training.tsv')or x=='data/training.tsv'];assert len(tr)==1
 train=tr[0];prefix=train[:-len('data/training.tsv')]
 held=[x for x in infos if x.endswith('/data/pristine-unseen-tables.tsv')or x=='data/pristine-unseen-tables.tsv'];assert len(held)==1
 # Isolate official training TSV before opening any table.
 raw=z.read(infos[train]);lines=raw.splitlines();assert lines[0].split(b'\t')==[b'id',b'utterance',b'context',b'targetValue']
 R=[];tables={};opened=set()
 for line in lines[1:]:
  a=line.split(b'\t');assert len(a)==4
  i,q,path,y=a
  rel=PurePosixPath(path.decode());assert not rel.is_absolute() and '..'not in rel.parts and rel.parts[0]=='csv' and rel.suffix=='.csv'
  key=prefix+str(rel.with_suffix('.tsv'))
  assert key in infos
  R.append((i,q,key,y))
  if key not in tables:
   d=z.read(infos[key]);opened.add(key);rr=[tuple(line.split(b'\t'))for line in d.splitlines()]
   assert rr
   # Preserve raw escaped cells; all support compares exact raw output tokens.
   tables[key]=(d,rr)
 assert len({r[0]for r in R})==len(R)
 assert opened=={r[2]for r in R}
 assert len(R)==14152
 # License metadata only, plus exact SHA. Never open other example files or tagged annotations.
 lic=[x for x in infos if x==prefix+'LICENSE'];license_origin=lic[0] if lic else 'https://raw.githubusercontent.com/ppasupat/WikiTableQuestions/master/LICENSE'
 if lic:
  assert len(lic)==1;license=z.read(infos[lic[0]])
 else:
  # Compact asset may omit notice metadata. The official author repository
  # (current README still version1.0.2) declares CC-BY-SA-4.0.
  with urlopen(Request(license_origin,headers={'User-Agent':'Research license metadata'}),timeout=30)as r:license=r.read();assert urlparse(r.geturl()).hostname=='raw.githubusercontent.com'
 assert b'Creative Commons' in license
 c=Counter();N=Counter();per_table=Counter(r[2]for r in R);shape=Counter();qt=defaultdict(set);raw_sizes=[];queries=[];targets=[];cellsizes=[];maxrows=[];maxcols=[]
 table_hashes=Counter(sha(d)for d,_ in tables.values())
 table_manifest=[]
 for key,(d,rr)in sorted(tables.items()):
  nr=len(rr);nc=max(map(len,rr));shape['tables']+=1;shape['rows_including_header']+=nr;shape['raw_cells']+=sum(map(len,rr));shape['ragged_tables']+=int(any(len(row)!=len(rr[0])for row in rr));shape['empty_cells']+=sum(x==b''for row in rr for x in row)
  maxrows.append(nr);maxcols.append(nc);cellsizes.extend(len(x)for row in rr for x in row)
  table_manifest.append(dict(path=key[len(prefix):],bytes=len(d),sha=sha(d),queries=per_table[key]))
 for _,q,k,y in R:
  d,rr=tables[k];a=y.split(b'|');vals=set(x for row in rr for x in row);body=set(x for row in rr[1:]for x in row)
  c['examples']+=1;c['answer_items']+=len(a);c['single_answer']+=int(len(a)==1);c['empty_answer_items']+=sum(x==b''for x in a);c['empty_queries']+=int(not q);c['duplicate_answer_items']+=len(a)-len(set(a))
  c['all_exact_table_cells']+=int(all(x in vals for x in a))
  c['all_exact_body_cells']+=int(all(x in body for x in a))
  c['items_exact_table_cells']+=sum(x in vals for x in a)
  c['single_exact_cell']+=int(len(a)==1 and a[0]in vals)
  if len(a)==1:
   c['single_answer_occurs_multiple_cells']+=int(sum(x==a[0]for row in rr for x in row)>1)
  query=unescape(q)
  qm={x:mention(unescape(x),query)for x in vals}
  rset={i for i,row in enumerate(rr[1:],1)if any(x and qm[x]for x in row)}
  cset={j for j,x in enumerate(rr[0])if x and qm[x]}
  pool_rows={x for i in rset for x in rr[i]if x}
  pool_cols={x for row in rr[1:]for j,x in enumerate(row)if j in cset and x}
  pool_cross={x for i in rset for j,x in enumerate(rr[i])if j in cset and x}
  hist=Counter(x for row in rr[1:]for x in row if x)
  mode=min(hist,key=lambda x:(-hist[x],x))if hist else None
  qp={x for x in vals if qm[x]and x}
  c['literal_body_majority_single_exact']+=int(len(a)==1 and a[0]==mode)
  c['all_answer_items_mentioned_in_query']+=int(all(x in qp for x in a))
  for tag,pool in [('row_mention',pool_rows),('header_mention',pool_cols),('row_header_intersection',pool_cross),('query_literal',qp)]:
   c[tag+'_offered']+=int(bool(pool));c[tag+'_candidate_values']+=len(pool)
   c[tag+'_covers_all_answers']+=int(set(a)<=pool)
   c[tag+'_singleton_correct']+=int(len(pool)==1 and len(a)==1 and a[0]in pool)
   c[tag+'_exact_answer_set']+=int(bool(pool) and set(a)==pool and len(set(a))==len(a))
  # Input-only support of exact question recurrence across distinct tables.
  qt[' '.join(query.casefold().split())].add(k)
  # Fixed, explicitly supplied train serialization for cost analysis only:
  # original TSV table then an extra LF then escaped q<TAB>answer<LF>.
  # Raw table source bytes repeated per query, no gold table IDs/input tags.
  raw_sizes.append(len(d)+1+len(q)+1+len(y)+1);queries.append(len(q));targets.append(len(y))
 c['exact_question_repeated_across_tables']=sum(len(v)>=2 for v in qt.values())
 c['examples_with_exact_question_seen_across_tables']=sum(len(qt[' '.join(unescape(q).casefold().split())])>=2 for _,q,_,_ in R)
 source=dict(url=URL,resolved_host=urlparse(resolved).hostname,archive_sha=sha(w),archive_bytes=len(w),release='v1.0.2',train_member=train,train_tsv_sha=sha(raw),train_tsv_bytes=len(raw),
  heldout_member=held[0],heldout_member_bytes=infos[held[0]].file_size,heldout_crc32=format(infos[held[0]].CRC,'08x'),
  license_path=license_origin,embedded_license=bool(lic),license_sha=sha(license),train_tables=len(tables),unique_train_table_contents=len(table_hashes),
  distinct_table_bytes=sum(len(t[0])for t in tables.values()),train_reads_only=['training.tsv','LICENSE','only TRAIN-referenced TSV tables'],
  official_table_disjoint='publisher declares; actual heldout ID/content overlap not inspected')
 out=dict(source=source,counts=dict(c),shape=dict(shape),
  widths={k:dict(min=min(v),median=quantile(v,.5),p90=quantile(v,.9),p99=quantile(v,.99),max=max(v))for k,v in [('table_rows',maxrows),('table_cols',maxcols),('cell_raw_bytes',cellsizes),('query_raw_bytes',queries),('answer_raw_bytes',targets),('raw_doc_bytes',raw_sizes),('queries_per_table',list(per_table.values()))]},
  serialization_bytes=dict(per_query=sum(raw_sizes),grouped_table_once=sum(len(d)+1 for d,rr in tables.values())+sum(len(q)+1+len(y)+1 for _,q,_,y in R)),
  table_manifest=table_manifest,seconds=time.perf_counter()-t,scope='TRAIN-only evaluator-side lexical/cell support; no model fit, no test/data labels or table bodies opened, no tagged features or semantic parser')
 print(json.dumps(out,separators=(',',':')))
if __name__=='__main__':main()
