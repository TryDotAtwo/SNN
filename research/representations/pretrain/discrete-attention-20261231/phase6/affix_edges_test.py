
from affix_edges import *
import itertools,base64,json,hashlib
import numpy as np
from lexical_edges import closed
def rawscore_reference(m,rows,doc):
 e=Predictor(m,rows);ll=0.
 for x in doc:
  p=e.dist();assert min(p)>=0 and abs(sum(p)-1)<2e-13;ll+=math.log(p[x]/pb(rows,e.h,x));e.push(x)
 return ll
def cert():
 m={'mask':[124],'identity_gate':64,'layers':[(enc((b'a',b'',b'b',b'')),80),(enc((b'',b'',b'',b'a')),61)]}
 toy=[b'a|ab|bb|baa|abab||a',b'aa|ab|bba|bab|'];rows=baserows(toy)
 # Prefixes after a nontrivial past; all 3-symbol full prefix tested with independent direct byte versus segment-cylinder laws.
 docs=[b'aa|ab|'+bytes(tup) for n in range(5) for tup in itertools.product(b'ab|',repeat=n)]
 zz=score(m,rows,docs)[-1]
 out=[rawscore_reference(m,rows,x) for x in docs]
 assert abs(sum(out)-zz)<1e-10
 return dict(docs=len(docs),max_prefix_score_error=max(abs(rawscore_reference(m,rows,d)-score(m,rows,[d])[-1]) for d in docs))
def scalar(curves,z):
 def v(i):
  return float(np.log1p((i/256)*z).sum())
 a,b=0,255
 while a<b:
  i=(a+b)//2
  if v(i+1)>v(i):a=i+1
  else:b=i
 return a,v(a)
def generic(ds,rows,mask,rates=None):
 # Comparator old occurrence -> uniformly sample one NONEMPTY interval of that spelling, full support from BG.
 # Optimized global gate atop identity cache under same proper full-raw objective.
 qw,active,ev=trace(ds,rows,mask,[ID]);cur=np.ones(qw.shape[1]);idw,_=scalar(None,qw[0]-1) if rates is None else (rates[0],None)
 cur+=idw/256*(qw[0]-cur);t=0;qr=[];act=[]
 for dd in ev:
  prior=Counter();n=0
  for w,complete,logp in dd:
   hit=(prior[w] if complete else sum(v for x,v in prior.items() if x.startswith(w))) if n else 0
   qr.append(math.exp(math.log(hit/n)-logp) if hit>0 else 0.);act.append(n>0)
   if w and complete:
    z=1/(len(w)*(len(w)+1)/2)
    for a in range(len(w)):
     for b in range(a+1,len(w)+1):prior[w[a:b]]+=z
    n+=1
   t+=1
 a=np.array(act,dtype=bool);z=np.array(qr)[a]/cur[a]-1
 k,g=scalar(None,z) if rates is None else (rates[1],float(np.log1p(rates[1]/256*z).sum()))
 old=float(np.log(cur).sum());return (idw,k,old,old+g)
def work(D,m):
 train=[d for d in D if hashlib.sha256(d).digest()[0]%2==0];test=[d for d in D if hashlib.sha256(d).digest()[0]%2]
 rows=baserows(train);mask=m['mask'];vocab={w for d in train for _,w in closed(d,mask)}
 substr={w[i:j] for w in vocab for i in range(len(w)) for j in range(i+1,len(w)+1)}
 rs=[(ID,m['identity_gate'])]+[(dec(r),k) for r,k in m['layers']]
 q,a,ev=trace(test,rows,mask,[r for r,k in rs]);cur=np.ones(q.shape[1])
 for i,(r,k) in enumerate(rs):
    cur[a[i]]+=(k/256)*(q[i,a[i]]-cur[a[i]])
    if i==0:base=cur.copy()
 gains=np.log(cur/base)
 t=0;data={'target_not_in_train':[],'prior_unseen_core_opportunity':[],'prior_unseen_core_and_novel_target':[]};cores=set()
 for d in ev:
  novel=False
  for w,done,_ in d:
   if done and w and w not in vocab:data['target_not_in_train'].append(t)
   if novel:data['prior_unseen_core_opportunity'].append(t)
   if novel and done and w and w not in vocab:data['prior_unseen_core_and_novel_target'].append(t)
   if done:
    for r,k in rs[1:]:
     if applyrule(r,w) is not None:
      x=w[len(r[0]):len(w)-len(r[1])]
      if x not in substr:novel=True;cores.add(x)
   t+=1
 train_gen=generic(train,rows,mask)
 return {'test_total_events':t,'test_gain_vs_id':float(gains.sum()),'distinct_previously_unseen_core_opportunity':len(cores),'subgroups':{k:(len(j),float(gains[j].sum())) for k,j in data.items()},'generic_substring_train':train_gen,'generic_substring_test_frozen':generic(test,rows,mask,train_gen)}
