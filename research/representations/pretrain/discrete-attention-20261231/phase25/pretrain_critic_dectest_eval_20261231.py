"""Independent one-shot NVT evaluation, after externally authorized frozen hashes.
Requires persisted evaluator-only quote scanner and actual frozen deploy module.
No model fit, no reserve files written. All raw input/result bodies remain private.
"""
import base64,gzip,hashlib,io,json,math,time,resource,sys,os
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import lru_cache
from urllib.request import Request,urlopen
from urllib.parse import urlparse
from zipfile import ZipFile
from dectest_eval_parser import records,novelty_keys,match,scan
from nvt_deploy import Terminal,Base,TOK,H,W,V
ROOT=Path.cwd()
URL='https://speleotrove.com/decimal/dectest.zip'
ARCHIVE_SHA='b70a224cd52e82b7a8150aedac5efa2d0cb3941696fd829bdbe674f9f65c3926'
TRAIN_SHA='15dd1224d3ad865ca960dedade36e650311e287b80dd8166535274aa0db50109'
ARMS=('off','constant','tuple','context','capture','position','native')
CAP=4002

def sha(x):return hashlib.sha256(x).hexdigest()
def uv(n):
 out=bytearray()
 while n>=128:out.append((n&127)|128);n>>=7
 out.append(n);return bytes(out)
def framed(components):
 return (b'NVP1'+uv(len(components))+b''.join(uv(len(x))+x for x in components)) if components else b''
def lf(p):return math.log(p.numerator)-math.log(p.denominator)

class EvalBase:
 def __init__(self,wire):
  self.b=Base(wire);self.order=self.b.order;self.mode_calls=0;self.active_vecs=0
 def p(self,h,y):return self.b(h[-self.order:],y)
 def row(self,h):
  k=len(h);h=int.from_bytes(h,'big') if h else 0;n,z,C=self.b.B[0,0]
  D=2*n+256;N=[2*C.get(y,0)+1 for y in range(256)]
  for j in range(1,k+1):
   row=self.b.B.get((j,h&((1<<(8*j))-1)))
   if row:
    n,z,C=row;N=[C.get(y,0)*D+z*v for y,v in enumerate(N)];D*=n+z
  assert sum(N)==D
  return N,D
 @lru_cache(None)
 def mode(self,h):
  self.mode_calls+=1;N,D=self.row(h);return max(range(256),key=N.__getitem__)
 def teacher(self,d):
  return -math.fsum(lf(self.p(d[max(0,i-self.order):i],y)) for i,y in enumerate(d))

def tail(B,h,prefix,cap=CAP):
 """Exact base-only continuation, stopped at physical LF/CRLF or first failure.
 A repeated suffix before any vertical ending is a certified no-termination loop.
 """
 out=bytearray(prefix);seen=set();h=h[-B.order:]
 while len(out)<cap:
  if out and out[-1]==10:return bytes(out),'LF'
  if out and out[-1]==13:
   y=B.mode(h);out.append(y);return bytes(out),'LF' if y==10 else 'CR_without_LF'
  if h in seen:return bytes(out),'base_cycle'
  seen.add(h);y=B.mode(h);out.append(y);h=(h+bytes([y]))[-B.order:]
 return bytes(out),'cap'

def generate(B,h,m,first=None):
 """Exact single-site raw greedy after the observed arrow (no future raw bytes).
 Actual frozen four selected roles all position1/arity2/bound ->/space; only
 one activation per physical line and no compatible prior span can cross it.
 Stops at LF, or checks one byte after CR (bare CR is incomplete failure).
 """
 h=h[-B.order:];y=B.mode(h) if first is None else first;out=bytearray([y]);h=(h+bytes([y]))[-B.order:]
 if y!=32 or m is None:return tail(B,h,out)
 atom,g=m;w=F(g,256);b=1-w;stage='lead';idx=0;seen=set()
 while len(out)<CAP:
  if stage=='lead':
   key=(h,b,w)
   if key in seen:return bytes(out),'lead_cycle'
   seen.add(key)
  N,D=B.row(h);B.active_vecs+=1;P=[F(n,D) for n in N]
  q=[b*p for p in P];r={}
  if stage=='lead':
   s=1-sum((P[a] for a in H),F(0))
   for a in H:r[a]=P[a]
   if atom:r[atom[0]]=s
   else:
    z=sum((P[a]for a in V),F(0))
    for a in V:r[a]=s*P[a]/z
  elif stage=='token':r[atom[idx]]=F(1)
  else:
   z=sum((P[a]for a in W),F(0))
   for a in W:r[a]=P[a]/z
  assert sum(r.values())==1
  for a,z in r.items():q[a]+=w*z
  y=max(range(256),key=q.__getitem__);out.append(y);h=(h+bytes([y]))[-B.order:]
  v=r.get(y,F(0));u=q[y];b=b*P[y]/u;w=w*v/u
  assert b+w==1
  if not w:return tail(B,h,out)
  if stage=='lead':
   if y in H:continue
   if not atom:return tail(B,h,out)
   idx=1;stage='marker' if idx==len(atom) else 'token'
  elif stage=='token':
   idx+=1
   if idx==len(atom):stage='marker'
  else:return tail(B,h,out)
  if y in (10,13):raise AssertionError('active native token cannot contain vertical byte')
 return bytes(out),'cap'

def context_by_line(d):
 # Raw model context only, not quote-aware official parser. Previous
 # complete lines observed. Trigger j>=3 cannot be a 2-token directive.
 C={};P={};off=0
 for line in d.splitlines(keepends=True):
  P[off]=tuple(sorted(C.items()))
  z=[m.group()for m in TOK.finditer(line)]
  if len(z)==2 and z[0].endswith(b':'):C[z[0]]=z[1]
  off+=len(line)
 assert off==len(d)
 return P

def hypothetical_mode(models,d,t,ctx):
 # Mode computed from observed raw line prefix ending arrow, plus generated
 # first space. No actual result/flag/space-count test used.
 raw=d[t.begin:t.cut];T=list(TOK.finditer(raw))
 for M in models:
  j=M.position+M.arity+1
  if len(T)!=j+1 or T[j].end()!=len(raw) or T[j].group()!=M.bound or T[M.position].group()!=M.key or M.space!=32:continue
  return True,M.mode(tuple(x.group()for x in T[M.position+1:j]),ctx)
 return False,None

def raw_sites(models,d,B):
 # All selected models share fixed position and arity, so at most one
 # compatible source per line per portfolio. Score true full stopped atom.
 S={};parts=[]
 for M in models:
  for p,args,m in M.sites(d,include_abstain=True):
   assert p not in S
   S[p]=(M,m)
 gain=0.;done=censor=active=0;end=-1;cache={}
 for p,(M,m) in sorted(S.items()):
  if m is None:continue
  assert p>=end # no positive preceding native arc crosses this start
  active+=1;y,g=m
  e,q,complete=M.atom(d,p,y,B.p)
  if q:
   b=F(1)
   for i in range(p,e):b*=B.p(d[max(0,i-B.order):i],d[i])
   r=q/b;end=e;done+=int(complete);censor+=int(not complete)
  else:r=F(0)
  z=1-F(g,256)+F(g,256)*r;gain+=lf(z)
 return S,dict(gain_nats=gain,raw_sites=len(S),active=active,compatible_complete=done,compatible_censored=censor)

def result_mode(m,t,raw):
 if m is None:return {}
 y,g=m;val=None
 try:
  T=scan(y)
  if len(T)==1:val=T[0].value
 except ValueError:pass
 p=t.cut
 while p<t.end and raw[p] in H:p+=1
 q=p
 while q<t.end and raw[q] not in W:q+=1
 return dict(offered=1,raw_token_match=int(y==raw[p:q]),result_token_proposal=int(val==t.result),
   certified_token_MAP=int(g>=128),certified_token_MAP_correct=int(g>=128 and val==t.result))

def load_frozen(freeze):
 assert freeze['train_digest']==TRAIN_SHA and freeze['base_order']==4
 models={a:[]for a in ARMS};wires={a:[]for a in ARMS};keys=set()
 for r in freeze['models']:
  raw=bytes.fromhex(r['native_hex']);assert sha(raw)==r['model']['sha'] and len(raw)==r['model']['bytes']
  key=bytes.fromhex(r['key'][1]);keys.add(key)
  for a in ARMS:
   w=raw if a=='native' else bytes.fromhex(r['arms_hex'][a])
   if a=='constant':assert sha(w)==r[a]['sha'] and len(w)==r[a]['bytes']
   elif a not in ('native','off'):assert sha(w)==r['controls'][a]['sha'] and len(w)==r['controls'][a]['bytes']
   elif a=='off':assert not w
   if not w:continue
   M=Terminal.load(w);assert M.position==1 and M.arity==2 and M.bound==b'->' and M.space==32 and M.key==key
   models[a].append(M);wires[a].append(w)
 return models,wires,keys

def load_train(manifest):
 D=[base64.b64decode(x)for x in json.loads(gzip.decompress((ROOT/'dectest_v262/train_docs.json.gz').read_bytes()))['docs_base64']]
 z=hashlib.sha256();rows=[r for r in manifest['manifest']if r['partition']=='TRAIN'];assert len(rows)==len(D)==52
 X=set();C=set();width=defaultdict(int);cnt=Counter()
 for d,r in zip(D,rows):
  assert sha(d)==r['sha256'];z.update(len(d).to_bytes(8,'little'));z.update(d)
  for kind,_,__,v in records(d):
   cnt[kind]+=1
   if kind!='test':continue
   a,b=novelty_keys(v);X.add(a);C.add(b);width[v.op]=max(width[v.op],max(map(len,v.operands)))
 assert z.hexdigest()==TRAIN_SHA
 return D,X,C,width,cnt

def one_file(name,d,models,B,X,C,width,keys):
 start=time.perf_counter();base=B.teacher(d);raw={};sites={}
 for a in ARMS:
  sites[a],raw[a]=raw_sites(models[a],d,B)
 rows=list(records(d));ctx=context_by_line(d);cnt=Counter(k for k,_,__,_ in rows)
 stat={a:defaultdict(Counter)for a in ARMS};input_counts=defaultdict(int)
 for kind,_,__,t in rows:
  if kind!='test':continue
  x,c=novelty_keys(t);h=d[max(0,t.cut-B.order):t.cut];w=max(map(len,t.operands))
  tags=['all','op:'+t.op.decode('ascii','replace'),'tuple_novel' if x not in X else 'tuple_seen',
        'context_novel' if c not in C else 'context_seen',
        'width_beyond_train' if w>width.get(t.op,0) else 'width_seen_range',
        'condition_present' if t.flags else 'condition_empty']
  if t.op in keys:tags.append('selected_operation')
  for z in tags:input_counts[z]+=1
  mode0=B.mode(h);memo={None:generate(B,h,None,mode0)}
  for a in ARMS:
   eligible,m=hypothetical_mode(models[a],d,t,ctx[t.begin])
   if eligible and d[t.cut:t.cut+1]==b' ':
    p=t.cut+1
    # Compare source-only hypothetical activation to actual batch raw sites.
    assert p in sites[a] and sites[a][p][1]==m
   if m not in memo:memo[m]=generate(B,h,m,mode0)
   pred,why=memo[m];M=match(t,d,pred)
   # A CR not followed by LF/cap/cycle is never complete.
   if why!='LF':M={k:False for k in M}
   r=Counter({'all':1,'eligible_input':int(eligible),'greedy_terminated':int(why=='LF'),
     'greedy_'+why:1,'mode_source_reached_by_greedy':int(m is not None and mode0==32)})
   r.update(result_mode(m,t,d));r.update({'greedy_'+k:int(v)for k,v in M.items()})
   for z in tags:stat[a][z].update(r)
 return dict(name=name,raw_bytes=len(d),sha=sha(d),base_nll=base,raw=raw,
    parser_counts=dict(cnt),input_counts=dict(input_counts),
    metrics={a:{z:dict(v)for z,v in stat[a].items()}for a in ARMS},seconds=time.perf_counter()-start)

def main(freeze_path,output):
 start=time.perf_counter();freeze=json.loads(Path(freeze_path).read_text());models,wires,keys=load_frozen(freeze)
 manifest=json.loads((ROOT/'dectest_v262/manifest.json').read_text());assert manifest['archive_sha256']==ARCHIVE_SHA
 D,X,C,width,traincnt=load_train(manifest)
 wb=Base.rebuild(D,4);del D
 assert sha(wb)==freeze['base_sha'] and len(wb)==freeze['base_bytes']
 B=EvalBase(wb)
 targets=[]
 for r in manifest['manifest']:
  name=r['member'];b=Path(name).name.lower()
  if r['partition']=='RESERVE_primary' or (r['partition']=='RESERVE_format' and any(b==p+{b'comparetotmag':'comparetotalmag'}.get(k,k.decode().lower())+'.dectest' for p in ('ds','dd','dq')for k in keys)):targets.append(r)
 assert len(targets)==10
 print(json.dumps(dict(frozen_base=sha(wb),models={a:[sha(w)for w in wires[a]]for a in ARMS},
    train_parser_counts=dict(traincnt),targets=[r['member']for r in targets],preparation_seconds=time.perf_counter()-start)),flush=True)
 # The sole authorized external access, only after frozen checks. Never persist archive/reserved body.
 req=Request(URL,headers={'User-Agent':'Research corpus reproducibility (authorized frozen evaluation)'})
 with urlopen(req,timeout=45) as u:w=u.read();resolved=u.geturl()
 assert urlparse(resolved).scheme=='https' and urlparse(resolved).hostname in ('speleotrove.com','www.speleotrove.com')
 assert sha(w)==ARCHIVE_SHA;z=ZipFile(io.BytesIO(w))
 files=[]
 for r in targets:
  info=z.getinfo(r['member']);assert info.file_size==r['bytes'] and format(info.CRC,'08x')==r['crc32']
  d=z.read(info);v=one_file(r['member'],d,models,B,X,C,width,keys);files.append(v);del d
  print(json.dumps(dict(file=v['name'],bytes=v['raw_bytes'],tests=v['parser_counts'].get('test',0),
     raw_gain={a:v['raw'][a]['gain_nats'] for a in ARMS},all_metrics={a:v['metrics'][a].get('all',{})for a in ARMS},seconds=v['seconds'])),flush=True)
 payload=dict(scope='one frozen external decTest v2.62 score; full raw teacher forced and exact free physical-line greedy from after external arrow cut, observed prior raw file; native mode separate. No model fitting or Decimal execution.',
  archive_sha=ARCHIVE_SHA,train_sha=TRAIN_SHA,base_sha=sha(wb),base_bytes=len(wb),base_order=B.order,
  model_wire_bytes={a:[len(w)for w in wires[a]]for a in ARMS},model_component_sha={a:[sha(w)for w in wires[a]]for a in ARMS},
  assembled_portfolio_bytes={a:len(framed(wires[a]))for a in ARMS},train_parser_counts=dict(traincnt),
  target_manifest=[{k:r[k]for k in ('member','bytes','crc32','partition')}for r in targets],files=files,
  seconds=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
  base_unique_argmax_rows=B.mode_calls,base_active_full_vectors=B.active_vecs,scalar_probability_cache=len(B.b.cache),
  free_cap=CAP,termination='first LF; if CR, check one next byte for LF, bare CR incomplete. Exact suffix cycle certification only before end.')
 Path(output).write_text(json.dumps(payload,indent=2))
 print(json.dumps(dict(out=output,seconds=payload['seconds'],peak_rss_kib=payload['peak_rss_kib'],base_unique_argmax_rows=B.mode_calls,base_active_full_vectors=B.active_vecs)),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
