"""Frozen held-out evaluation. Generator imported only after manifest/code
verification; no test labels/records consumed in fit. Source-selected
comparison bank is not a supplied true answer location."""
from pathlib import Path
from time import perf_counter
from collections import defaultdict,Counter
from fractions import Fraction as F
import json,hashlib,subprocess,sys
from tempfile import TemporaryDirectory
from nested_semantic_heads import Model,table
from learned_joint_encoding import Joint
from learned_joint_shared import SharedJoint
from nested_expr_parser import Parser,events
from raw_lexical_odds import put
from raw_record_schema import field
from semantic_shared_renewal_io import Prepared
from raw_semantic_gate_select_world import logR
from semantic_prompt_packet import encq,Trie
from semantic_prompt_affine import response,modes
from raw_semantic_prompt_affine_assay import exact_native,logb,qround,Q

def sha(z):return hashlib.sha256(z).hexdigest()
def convert(v):return v if isinstance(v,bytes)else(v.op,tuple(map(convert,v.children)))
def contexts(raw,P):return tuple((i,convert(t))for i,t in events(raw,P))
def main(manifest,out):
 t=perf_counter();C=json.load(open(manifest));assert C['test_not_generated']
 for f,h in C['source_sha'].items():assert sha(Path(f).read_bytes())==h,(f,h)
 M={}
 for k,v in C['models'].items():
  w=Path(v['path']).read_bytes();M[k]=(SharedJoint if w[:4]==b'NJS1'else Joint if w[:4]==b'NJQ1'else Model).read(w)
 for k,v in C['models'].items():assert sha(M[k].wire())==v['sha']
 B=Path(C['baseline']['path']).read_bytes();assert sha(B)==C['baseline']['sha'];keys=tuple(M);m=M[keys[0]];P=Parser.read(m.parser);A=m.words();assert all((z.base,z.parser,z.words())==(B,m.parser,A)for z in M.values());T=Trie(A);assert T.prefix_free
 # Only evaluator has independent generator's mathematical rule and
 # independent target location. Model never imports it.
 from nested_listops_generate import rng,tree,tokens,reducer
 seen=set(json.load(open('nested_raw_fit_expression_hashes.json')))
 # Independent evaluator-only exclusion of old primary expression IDs;
 # no old model or score rerun, no old labels passed to learner.
 old=rng('test');prior=0
 while prior<1000:
  x,_,_,_=tree(old,1,True);h=sha(x)
  if h in seen:continue
  seen.add(h);prior+=1
 old=rng('test-phase66-opaque-v1');prior=0
 while prior<1000:
  x,_,_,_=tree(old,1,True);h=sha(x)
  if h in seen:continue
  seen.add(h);prior+=1
 r=rng(C['seed_domain']);U=bytearray();G=[];attempts=0;root_arities=Counter()
 while len(G)<1000:
  k=r.randrange(len(tokens()));arity=r.randint(C['root_arity'][0],C['root_arity'][1]);ch=[tree(r,2,False)for z in range(arity)];x=b'('+tokens()[k]+b' '+b' '.join(z[0]for z in ch)+b')';y=reducer(k,[z[1]for z in ch]);n=2+sum(z[2]for z in ch);d=max(z[3]for z in ch);attempts+=1;h=sha(x)
  if h in seen:continue
  seen.add(h);root_arities[arity]+=1;p=x+b'=';w=str(y).encode()+b'\n';G.append((len(U)+len(p),p,w,d,n));U+=p+w
 raw=bytes(U);Z=contexts(raw,P);S={i for i,t in Z};N={i for i,p,y,d,n in G};assert len(N)==len(G);J=dict(scope='independent out-of-support root arity stress, original child recursion; no old heldout or official score',records=len(G),raw_bytes=len(raw),raw_sha=sha(raw),attempts=attempts,root_arities=dict(root_arities),parser_contexts=len(Z),true_onset_intersection=len(N&S),false_onsets=len(S-N),raw={},prompt={})
 print('heldout meta',{k:v for k,v in J.items()if k not in ('raw','prompt')},flush=True)
 depth=C['baseline']['depth'];arena=C['baseline']['capacity'];budget=C['native_seconds'];mem=C['native_memory'];prep=Prepared('./libsemantic_shared_renewal_io.so',raw,depth,arena,1,1,0,mem,budget);J['raw_plan']=prep.plan
 for k,z in M.items():
  a=perf_counter();W,stats=table(raw,Z,z);q=prep.score(W,*z.gate,len(z.wire())-len(B),budget);iv=logR(q['relative_paid']);J['raw'][k]=dict(stats,bytes=len(z.wire()),paid_gain=list(map(float,iv)),paid_exact=list(map(str,iv)),seconds=perf_counter()-a);print('raw',k,J['raw'][k],flush=True)
 prep.close();Path(out).write_text(json.dumps(J,indent=2))
 # Fresh prefix-only prompt. The exact disjoint one-byte parser condition
 # implies no new opener/closer/suffix in ANY candidate prefix. If this
 # condition fails, refuse shared affine guard rather than infer it.
 marks=(P.grammar.opener,P.grammar.closer,P.suffix)
 guard=all(len(x)==1 for x in marks)and all(x not in w for x in marks for w in A);assert guard,'source parser needs generic branch compilation'
 data=[];Qrows=[];I=[];t1=perf_counter();deadline=t1+C['prompt_seconds']
 # Causal events in the full independent stream are used for raw scoring
 # above only. Fresh BOS parses are recomputed on each prompt.
 for j,(i,p,y,d,n)in enumerate(G):
  if perf_counter()>=deadline:break
  W=contexts(p,P);root=[v for pos,v in W if pos==len(p)];assert not any(pos<len(p)for pos,v in W),'earlier prompt activation: generic fallback needed'
  rows=[]
  for k,z in M.items():
   V=z.laws(root)if root else [];rows.append(tuple(sum(v[h]for v in V)/len(V)for h in range(len(A)))if V else None)
  data.append((p,rows[0]));Qrows.append(rows);I.append(j)
 setup=perf_counter()-t1;w=bytearray(b'SPA1'+field(b'AIPC'+field(B)+put(1)+put(1)+put(0))+put(m.gate[0])+put(m.gate[1])+put(len(A)))
 for v in A:w+=field(v)
 w+=put(len(A))
 for v in A:w+=field(v)
 w+=put(len(data))
 for p,q in data:
  w+=field(p)+put(0)+put(int(q is not None))
  if q is not None:
   w+=put(0)
   for v in q:w+=encq(v)
 stats=defaultdict(Counter);sums=defaultdict(lambda:[0]*8);loss=defaultdict(lambda:[F(0),F(0)]);curves=defaultdict(lambda:[[0,0,0,0]for _ in A])
 for i,p,y,d,n in G:
  for group in ('all','depth_'+str(d)):
   for k in ('base',)+keys:stats[group,k]['requested']+=1
 def take(j,k,lo,hi,win,ex):
  _,p,y,d,n=G[I[j]];gold=A.index(y)if y in A else -1;resolved=ex or len(win)==1;correct=resolved and gold>=0 and min(win)==gold;z0,z1=sum(lo),sum(hi);assert z0<=1+F(1,Q);p0,p1=(lo[gold],hi[gold])if gold>=0 else (F(0),F(0))
  for group in ('all','depth_'+str(d)):
   s=stats[group,k];s['evaluated']+=1;s['resolved']+=resolved;s['oov']+=gold<0;s['correct_lower']+=correct;s['correct_upper']+=correct if resolved else gold in win;v=sums[group,k];v[0]+=qround(z0);v[1]+=qround(z1,True);v[2]+=qround(p0);v[3]+=qround(p1,True)
   # Diagnostic Pareto through finite candidate-bank size, not physical
   # budget or deployable oracle. Transform each case before averaging.
   x0=x1=F(1);a0=a1=F(0)
   for h,w in enumerate(curves[group,k]):
    a0+=x1;a1+=x0;x0*=1-p0;x1*=1-p1
    w[0]+=qround(1-x0);w[1]+=qround(1-x1,True);w[2]+=qround(a0);w[3]+=qround(a1,True)
   if p0>0:
    l,u=logb(p0);a,b=logb(p1);loss[group,k][0]-=b;loss[group,k][1]-=l;s['nll_known']+=1;v[6]+=qround(1/p1);v[7]+=qround(1/p0,True);s['positive_cylinder']+=1
   if z0>0 and gold>=0:
    v[4]+=qround(p0/(p0+z1-hi[gold]));v[5]+=qround(p1/(p1+z0-lo[gold]),True);s['conditional_known']+=1
 final=None;rc=None
 if data and perf_counter()<deadline:
  with TemporaryDirectory()as tmp:
   f=Path(tmp)/'cases.spa';f.write_bytes(w);cap=sum(len(p)+len(T.child)-1 for p,q in data)
   proc=subprocess.Popen(['./semantic_prompt_affine',str(f),str(mem),'1',str(cap),str(deadline-perf_counter()),str(len(keys))],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
   for line in proc.stdout:
    z=json.loads(line)
    if 'case' not in z:final=z;continue
    j=z['case'];B0=[exact_native(v['base'])for v in z['scores']];take(j,'base',[x[0]for x in B0],[x[1]for x in B0],z['base_best'],z['exact'])
    if not z['affine']:
     V=[exact_native(v['semantic'])for v in z['scores']];take(j,keys[0],[x[0]for x in V],[x[1]for x in V],z['semantic_best'],z['exact']);continue
    for l,k in enumerate(keys):
     q=Qrows[j][l];L=response(z['exposures'],q,M[k].gate,'lo');V=response(z['exposures'],q,M[k].gate,'hi');lo=[x[1]for x in L];hi=[x[1]for x in V];win=modes(L,V,1);ex=False
     if not l:
      for h,v in enumerate(z['scores']):a,b=exact_native(v['semantic']);assert max(a,lo[h])<=min(b,hi[h])
      win=z['semantic_best'];ex=z['exact']
     elif len(win)>1 and z.get('exact_exposures'):
      X=response(z['exact_exposures'],q,M[k].gate)
      if all(X[h]is not None for h in win):b=max(X[h][1]for h in win);win=[h for h in win if X[h][1]==b];ex=True
     take(j,k,lo,hi,win,ex)
   err=proc.stderr.read();rc=proc.wait()
 O={}
 for (g,k),s in stats.items():
  n=max(1,s['evaluated']);nn=max(1,s['conditional_known']);a=max(1,s['positive_cylinder']);v=sums[g,k];s['uncompleted']=s['requested']-s['evaluated'];s['correct_upper_requested']=s['correct_upper']+s['uncompleted'];O.setdefault(g,{})[k]=dict(s,mean_valid_bank_mass=[float(F(v[0],Q*n)),float(F(v[1],Q*n))],mean_raw_correct=[float(F(v[2],Q*n)),float(F(v[3],Q*n))],mean_correct_given_bank=[float(F(v[4],Q*nn)),float(F(v[5],Q*nn))],mean_iid_attempts=[float(F(v[6],Q*a)),float(F(v[7],Q*a))],correct_cylinder_nll=list(map(float,loss[g,k])),capped_oracle_curve=[dict(k=i+1,success=[float(F(w[0],Q*n)),float(F(w[1],Q*n))],attempts=[float(F(w[2],Q*n)),float(F(w[3],Q*n))])for i,w in enumerate(curves[g,k])])
 J['prompt']=dict(compiled=len(data),setup_seconds=setup,native_final=final,exit_code=rc,aggregate=O,seconds=perf_counter()-t1);J['seconds']=perf_counter()-t;Path(out).write_text(json.dumps(J,indent=2));print('all',O['all'],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
