"""Frozen raw self-supervised GraphLog evaluation. One official TEST read;
all models, raw spelling support, parser, gates, sources and assay are frozen.
No fit or parameter changes, only causal adaptive base observer updates."""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
from time import perf_counter
import json,zipfile,hashlib,sys,resource
from raw_semantic_deploy_world import Semantic,base_params
from raw_semantic_gate_select_world import logR
from raw_semantic_launch_world import launch_rows,wire
from semantic_shared_renewal_io import Prepared
from weighted_shadow import shadow
from weighted_composition_chart import Weighted
from weighted_success_composition import WSCChart
from graphlog_assay import path_stats

def js(x):return json.dumps(x,ensure_ascii=True,separators=(',',':')).encode()
def interval(a,b):return [str(a),str(b)]
def display(a,b):return [float(a),float(b)]
def main(archive,manifest,out):
 t=perf_counter();F0=json.load(open(manifest));H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();assert hashlib.md5(Path(archive).read_bytes()).hexdigest()==F0['archive_md5']
 for p,h in F0['source_hashes'].items():assert H(p)==h
 w=F0['baseline'];B=Path(w['path']).read_bytes();assert H(w['path'])==w['sha']and len(B)==w['bytes']
 M={}
 for k,d in F0['models'].items():
  z=Path(d['path']).read_bytes();assert H(d['path'])==d['sha']and len(z)==d['bytes'];G=Semantic(z);assert G.base==B;M[k]=G
 # TEST access only after all hashes / decoders verified.
 data=zipfile.ZipFile(archive).read(F0['test_member']);sha=hashlib.sha256(data).hexdigest();assert sha!=F0['train_member_sha']
 raw=bytearray();target=[]
 for line in data.splitlines():
  d=json.loads(line);e=d['edges'];q=d['query'];r=js([e,q])+b'\n';p=b'['+js(e)+b','+js(q[:2])[:-1]+b',';y=js(q[2])+b']]'
  assert r==p+y+b'\n';L,_,_,_,_=path_stats(tuple((a,b,0)for a,b,l in e),q[0],q[1],None)
  target.append((len(raw)+len(p),p,y,L));raw+=r
 raw=bytes(raw);d,cap,K,a,b=base_params(B)
 mem=int(next(x.split()[1]for x in open('/proc/meminfo')if x.startswith('MemAvailable:')))*1024//2-cap-64*len(raw)
 P=Prepared(F0['native_library'],raw,d,cap,K,a,b,mem,F0['evaluation_seconds']);bb=logR(P.plan['base_inverse']);co=logR(P.plan['baseline'])
 res=dict(scope='single official fresh rule14 whole raw TEST; no transferred learned parser/role; frozen params, causal continuous PPM/COPY history; head diagnostics separate from whole cylinder',test_member=F0['test_member'],test_sha=sha,raw_sha=hashlib.sha256(raw).hexdigest(),raw_bytes=len(raw),records=len(target),baseline=dict(bytes=len(B),raw_NLL=interval(bb[0]-co[1],bb[1]-co[0]),raw_display=display(bb[0]-co[1],bb[1]-co[0]),paid_display=display(bb[0]-co[1]+8*len(B),bb[1]-co[0]+8*len(B))),native_plan=P.plan,models=F0['models'],arms={})
 for k,G in M.items():
  s=perf_counter();Z,meta=G.contexts(raw,t+F0['evaluation_seconds']);assert Z is not None
  Q=G.laws(Z);R=launch_rows(raw,Z,G.A,Q);ns=wire(R);r=P.score(ns,*G.gate,G.bytes-len(B),F0['evaluation_seconds']- (perf_counter()-t));rr=logR(r['raw']);pp=logR(r['relative_paid']);rows=defaultdict(list)
  for (i,h,f),q in zip(Z,Q):rows[i].append((h,q))
  diagnostic=defaultdict(Counter);sm=defaultdict(F);smn=Counter()
  for i,p,y,L in target:
   groups=('all','depth_'+str(L))
   q0=rows.get(i,[]);j=G.A.index(y)if y in G.A else -1
   for v in groups:
    C=diagnostic[v];C['rows']+=1;C['contexts_available']+=bool(q0);C['answer_oov']+=j<0
   if not q0 or j<0:continue
   q=tuple(sum(z[1][v]for z in q0)/len(q0)for v in range(len(G.A)))
   for v in groups:
    C=diagnostic[v];C['pre_reserve_target_positive']+=q[j]>0;C['head_only_correct']+=max(range(len(q)),key=lambda k:(q[k],-k))==j
   if G.kind in ('weighted','unweighted','rowless'):
    W=G.M if G.kind=='weighted'else Weighted(G.M,{})
    a0=sum(shadow(W,h)['learned_mass'][j]for h,q in q0)/len(q0)
    for v in groups:diagnostic[v]['all_learned_pair_target_positive']+=a0>0;sm[v]+=a0;smn[v]+=1
  if G.kind=='weighted_success':
   D0={h:None for i,h,f in Z};U=WSCChart(G.M).laws(D0)
   for i,p,y,L in target:
    q0=rows.get(i,[]);j=G.A.index(y)if y in G.A else -1
    if not q0 or j<0:continue
    v=sum(U[h][2][j]for h,q in q0)/len(q0);v1=sum(U[h][1]for h,q in q0)/len(q0)
    for group in ('all','depth_'+str(L)):
     diagnostic[group]['semantic_success_target_positive']+=v>0;diagnostic[group]['semantic_success_nonzero']+=v1>0
  res['arms'][k]=dict(bytes=G.bytes,gate=G.gate,raw_NLL=interval(bb[0]-rr[1],bb[1]-rr[0]),raw_display=display(bb[0]-rr[1],bb[1]-rr[0]),paid_gain_vs_copy=interval(*pp),paid_gain_display=display(*pp),context=meta,active=len(R),matched=sum(bool(T)for i,T in R),head_only_diagnostics={v:dict(C,mean_all_learned_target_mass=str(sm[v]/smn[v])if smn[v]else None)for v,C in diagnostic.items()},native=r,seconds=perf_counter()-s)
 P.close();res['seconds']=perf_counter()-t;res['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 # Prompt assay if frozen and executable, optional separate prepared
 # function. This uses only externally supplied prompt and same candidate
 # menus, NOT gold to construct prediction. Whole-stream NLL primary.
 Path(out).write_text(json.dumps(res,indent=2)) # major frozen whole-stream result
 if F0.get('prompt_assay'):
  from raw_semantic_prompt_affine_assay import evaluate
  try:res['fresh_prompt']=evaluate(target,M,B,F0)
  except Exception as exc:res['prompt_assay_status']='unresolved: '+type(exc).__name__
 Path(out).write_text(json.dumps(res,indent=2));print(json.dumps({k:{'paid_gain_display':v['paid_gain_display'],'raw_display':v['raw_display'],'head_only':v['head_only_diagnostics']['all']}for k,v in res['arms'].items()}));print(json.dumps({'seconds':res['seconds'],'raw_bytes':len(raw),'records':len(target)}))
if __name__=='__main__':main(*sys.argv[1:])
