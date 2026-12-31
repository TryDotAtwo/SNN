"""Frozen prospective unused TRAIN prompt-group holdout, custom raw adapter.
Reserved unused-TRAIN holdout materialized only AFTER source manifest.
No hidden graph/target IDs or model edits."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from tempfile import TemporaryDirectory
from time import perf_counter
import csv,json,hashlib,subprocess,importlib,sys
from clutrr_phase68_heads import contexts,table
from semantic_shared_renewal_io import Prepared
from raw_semantic_gate_select_world import logR
from semantic_prompt_packet import encq,Trie
from semantic_prompt_affine import response,modes
from raw_lexical_odds import put
from raw_record_schema import field
from raw_semantic_prompt_affine_assay import exact_native,logb,qround,Q

def sha(z):return hashlib.sha256(z).hexdigest()
def blob(z):return hashlib.sha1(b'blob '+str(len(z)).encode()+b'\0'+z).hexdigest()
def main(manifest,out):
 t=perf_counter();C=json.load(open(manifest));assert C['test_not_generated']
 for p,h in C['source_sha'].items():assert sha(Path(p).read_bytes())==h,(p,h)
 M={}
 for k,v in C['models'].items():
  z=Path(v['path']).read_bytes();assert sha(z)==v['sha'];T=getattr(importlib.import_module(v['module']),v['class']);M[k]=T.read(z);assert M[k].wire()==z
 B=Path(C['baseline']['path']).read_bytes();assert sha(B)==C['baseline']['sha'];keys=tuple(M);m=M[keys[0]];A=tuple(m.A);assert all(z.base==B and tuple(z.A)==A and z.schema.wire()==m.schema.wire() for z in M.values());T=Trie(A);assert T.prefix_free and all(x.endswith(b'\n\n')and b'\n'not in x[:-2]for x in A)
 # Source model/adapter frozen before heldout body is materialized.
 from clutrr_phase72_adapter import holdout
 from clutrr_phase68_schema import records
 from clutrr_phase71_edge import ef
 holdout(manifest);raw=Path('clutrr_phase72_holdout.raw').read_bytes();H=json.load(open('clutrr_phase72_holdout_meta.json'));assert sha(raw)==H['raw_sha'];S0=m.schema;Fset=set();Eset=set();Vset=set()
 train=Path('clutrr_phase72_fit.raw').read_bytes();assert sha(train)==C['fit_raw_sha'];
 for i,w,q,y in records(train):
  p,k=S0.parse(w,q)
  if p:
   Fset.add(tuple(sorted(tuple(x)for x in p)))
   for x in p:
    for e in x:Eset.add(e);Vset.update(ef(e))
 G=[];counts=Counter()
 for i,w,q,y in records(raw):
  p,k=S0.parse(w,q);g=['length_'+str(k if p else 0)]
  if not p:g.append('support_disconnected')
  elif tuple(sorted(tuple(x)for x in p))in Fset:g.append('support_seen_full_path')
  elif all(e in Eset for x in p for e in x):g.append('support_new_path_seen_edges')
  else:g.append('support_new_edge')
  if p:g.append('feature_vocab_seen'if all(ef(e)<=Vset for x in p for e in x)else'feature_vocab_new')
  counts.update(g);G.append((i,w+b'\n'+q+b'\n',y+b'\n\n',tuple(g),w,q))
 Z=list(contexts(raw));S={i for i,w,q in Z};N={i for i,p,y,g,w,q in G};assert len(N)==len(G)==H['records'];J=dict(scope='prospective unused TRAIN prompt groups, not official TEST or longer-depth extrapolation',meta=H,records=len(G),raw_bytes=len(raw),raw_sha=sha(raw),parser_contexts=len(Z),true_onset_intersection=len(N&S),false_onsets=len(S-N),groups=dict(counts),raw={},prompt={},conditional={})
 print('heldout meta',{k:v for k,v in J.items()if k not in ('raw','prompt')},flush=True)
 d=C['baseline'];budget=C['native_seconds'];mem=C['native_memory'];prep=Prepared('./libsemantic_shared_renewal_io.so',raw,d['depth'],d['capacity'],d['K'],d['a'],d['b'],mem,budget);J['raw_plan']=prep.plan
 for k,z in M.items():
  u=perf_counter();ns,matched=table(raw,Z,z);v=prep.score(ns,*z.gate,len(z.wire())-len(B),budget);iv=logR(v['relative_paid']);J['raw'][k]=dict(matched=matched,bytes=len(z.wire()),paid_gain=list(map(float,iv)),paid_exact=list(map(str,iv)),raw_gain_before_fee=list(map(float,[x+8*(len(z.wire())-len(B))for x in iv])),seconds=perf_counter()-u);print('raw',k,J['raw'][k],flush=True)
 prep.close();Path(out).write_text(json.dumps(J,indent=2))
 # Fresh prefix only. All heads use one activation at query newline;
 # raw candidate contains answer line then blank reset, no new launch.
 data=[];Qrows=[];I=[];CS=defaultdict(Counter);t1=perf_counter();deadline=t1+C['prompt_seconds']
 for j,(i,p,y,g,w,q)in enumerate(G):
  if perf_counter()>=deadline:break
  W=list(contexts(p));assert len(W)==1 and W[0][0]==len(p)and W[0][1:]==(w,q)
  R=[tuple(F(x)for x in z.laws([(w,q)])[0])for z in M.values()];assert all(len(v)==len(A)and sum(v)==1 and min(v)>=0 for v in R);data.append((p,R[0]));Qrows.append(R);I.append(j)
  gold=A.index(y)if y in A else -1
  for name,v in zip(keys,R):
   winners=[k for k,a in enumerate(v)if a==max(v)]
   for group in ('all',)+g:
    z=CS[group,name];z['evaluated']+=1;z['oov']+=gold<0;z['correct_lower']+=gold>=0 and winners==[gold];z['correct_upper']+=gold in winners
 J['conditional']={}
 for (g,name),z in CS.items():J['conditional'].setdefault(g,{})[name]=dict(z)
 setup=perf_counter()-t1;packet=bytearray(b'SPA1'+field(B)+put(m.gate[0])+put(m.gate[1])+put(len(A)))
 for v in A:packet+=field(v)
 packet+=put(len(A))
 for v in A:packet+=field(v)
 packet+=put(len(data))
 for p,q in data:
  packet+=field(p)+put(0)+put(1)+put(0)
  for v in q:packet+=encq(v)
 stats=defaultdict(Counter);sums=defaultdict(lambda:[0]*8);loss=defaultdict(lambda:[F(0),F(0)]);curves=defaultdict(lambda:[[0,0,0,0]for _ in A])
 for i,p,y,g,w,q in G:
  for group in ('all',)+g:
   for k in ('base',)+keys:stats[group,k]['requested']+=1
 def take(j,k,lo,hi,win,ex):
  _,p,y,g,w,q=G[I[j]];gold=A.index(y)if y in A else -1;resolved=ex or len(win)==1;correct=resolved and gold>=0 and min(win)==gold;z0,z1=sum(lo),sum(hi);assert z0<=1+F(1,Q);p0,p1=(max(F(0),min(F(1),lo[gold])),max(F(0),min(F(1),hi[gold])))if gold>=0 else (F(0),F(1))
  for group in ('all',)+g:
   s=stats[group,k];s['evaluated']+=1;s['resolved']+=resolved;s['oov']+=gold<0;s['correct_lower']+=correct;s['correct_upper']+=correct if resolved else gold in win;v=sums[group,k];v[0]+=qround(z0);v[1]+=qround(z1,True);v[2]+=qround(p0);v[3]+=qround(p1,True)
   # Unknown true OOV cylinder retained worst-case [0,1].
   x0=x1=F(1);a0=a1=F(0)
   for h,b in enumerate(curves[group,k]):
    a0+=x1;a1+=x0;x0*=1-p0;x1*=1-p1;b[0]+=qround(1-x0);b[1]+=qround(1-x1,True);b[2]+=qround(a0);b[3]+=qround(a1,True)
   if gold>=0 and p0>0:
    l,u=logb(p0);a,b=logb(p1);loss[group,k][0]-=b;loss[group,k][1]-=l;s['nll_known']+=1;v[6]+=qround(1/p1);v[7]+=qround(1/p0,True);s['positive_cylinder']+=1
   if z0>0 and gold>=0:
    v[4]+=qround(p0/(p0+z1-hi[gold]));v[5]+=qround(p1/(p1+z0-lo[gold]),True);s['conditional_known']+=1
 final=None;rc=None
 if data and perf_counter()<deadline:
  with TemporaryDirectory()as tmp:
   f=Path(tmp)/'cases.spa';f.write_bytes(packet);cap=sum(len(p)+len(T.child)-1 for p,q in data);proc=subprocess.Popen(['./semantic_prompt_affine',str(f),str(mem),'1',str(cap),str(deadline-perf_counter()),str(len(keys))],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
   for line in proc.stdout:
    z=json.loads(line)
    if 'case' not in z:final=z;continue
    j=z['case'];B0=[exact_native(v['base'])for v in z['scores']];take(j,'base',[x[0]for x in B0],[x[1]for x in B0],z['base_best'],z['exact'])
    if not z['affine']:
     V=[exact_native(v['semantic'])for v in z['scores']];take(j,keys[0],[x[0]for x in V],[x[1]for x in V],z['semantic_best'],z['exact']);continue
    for l,k in enumerate(keys):
     q=Qrows[j][l];L=response(z['exposures'],q,M[k].gate,'lo');V=response(z['exposures'],q,M[k].gate,'hi');lo=[x[1]for x in L];hi=[x[1]for x in V];win=modes(L,V,1);ex=False
     if not l:
      for h,v in enumerate(z['scores']):a,b=exact_native(v['semantic']);assert max(a,lo[h])<=min(b,hi[h]);
      win=z['semantic_best'];ex=z['exact']
     elif len(win)>1 and z.get('exact_exposures'):
      X=response(z['exact_exposures'],q,M[k].gate)
      if all(X[h]is not None for h in win):b=max(X[h][1]for h in win);win=[h for h in win if X[h][1]==b];ex=True
     take(j,k,lo,hi,win,ex)
   err=proc.stderr.read();rc=proc.wait()
 O={}
 for (g,k),s in stats.items():
  n=max(1,s['evaluated']);nn=max(1,s['conditional_known']);a=max(1,s['positive_cylinder']);v=sums[g,k];s['uncompleted']=s['requested']-s['evaluated'];s['correct_upper_requested']=s['correct_upper']+s['uncompleted'];O.setdefault(g,{})[k]=dict(s,mean_valid_bank_mass=[float(F(v[0],Q*n)),float(F(v[1],Q*n))],mean_raw_correct=[float(F(v[2],Q*n)),float(F(v[3],Q*n))],mean_correct_given_bank=[float(F(v[4],Q*nn)),float(F(v[5],Q*nn))],mean_iid_attempts_known_answer=[float(F(v[6],Q*a)),float(F(v[7],Q*a))],correct_cylinder_nll_known=list(map(float,loss[g,k])),capped_oracle_curve=[dict(k=i+1,success=[float(F(w[0],Q*n)),float(F(w[1],Q*n))],attempts=[float(F(w[2],Q*n)),float(F(w[3],Q*n))])for i,w in enumerate(curves[g,k])])
 J['prompt']=dict(compiled=len(data),setup_seconds=setup,native_final=final,exit_code=rc,aggregate=O,seconds=perf_counter()-t1);J['seconds']=perf_counter()-t;Path(out).write_text(json.dumps(J,indent=2));print('all',{k:{'evaluated':v['evaluated'],'correct':v['correct_lower'],'mass':v['mean_raw_correct']}for k,v in O['all'].items()},flush=True)
if __name__=='__main__':main(*sys.argv[1:])
