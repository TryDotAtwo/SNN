"""Independent raw nesting distribution. Role metadata never enters fit; used only to generate words/score symbolic intervened pairs. Public synthetic diagnostic only."""
import random,math,time,collections,hashlib
from pretrain_pushdown_raw import RawBase
from pretrain_pushdown_joint import fit,test,Head
from pretrain_raw_parametric_retrieval_eval import bgorder
def dataset(seed='untagged-pushdown-v1',roles=4,train_limit=65264):
 code=random.Random(seed+'/code').sample(range(256),2*roles+2);opens=code[:roles];closes=code[roles:2*roles];turn,stop=code[-2:];depthmax=roles+1
 def parts(ids):return bytes(opens[i] for i in ids)+bytes([turn]),bytes(closes[i] for i in reversed(ids))+bytes([stop])
 r=random.Random(seed+'/learning');tr=[];n=0
 while n<train_limit:
  a,b=parts([r.randrange(roles) for _ in range(r.randrange(1,depthmax+1))]);d=a+b
  if n+len(d)>train_limit:break
  tr.append(d);n+=len(d)
 def pairs(depth,B=8192):
  q=random.Random(seed+'/transfer/'+str(depth));out=[]
  for _ in range(B//(2*(2*depth+2))):
   tail=[q.randrange(roles) for j in range(depth-1)];i,j=q.sample(range(roles),2);out.append((parts([i]+tail),parts([j]+tail)))
  return out
 return tr,pairs,depthmax,tuple(zip(opens,closes)),turn,stop
def evaluate(ds,bg,K,suffix,wires,pairs,stop):
 results=test(ds,bg,K,suffix,wires)
 for n,w in wires.items():
  hits=chars=ends=both=first=0;total=0;pg=0.;m=hashlib.sha256()
  for packet in pairs:
   hc=0
   for prompt,target in packet:
    total+=1;M=Head(w);S=RawBase(bg,K,suffix);greedy=[]
    for x in prompt:
     p=S.ordinary();S.observe(x,p);M.observe(x)
    # Independent cap: number of bytes already observed plus one, known from prefix alone.
    for _ in range(len(prompt)+1):
     p=S.ordinary();q=M.vec(S.vec(p));x=int(q.argmax());greedy.append(x);S.observe(x,p);M.observe(x)
     if x==stop:break
    h=bytes(greedy)==target;hc+=h;hits+=h;chars+=sum(x==y for x,y in zip(greedy,target));ends+=len(greedy)==len(target) and greedy[-1]==stop;first+=greedy[0]==target[0];m.update(bytes(greedy))
   both+=hc==2
  results['methods'][n].update(free_full=hits,free_completed_matched_pairs=both,free_correct_first=first,free_correct_endpos=ends,free_correct_positions=chars,n=total,greedy_sha256=m.hexdigest())
 return results
def control():
 tr,pairs,D,true,turn,stop=dataset(seed='untagged-pushdown-confirm-2',roles=6);K=max(map(len,tr));bg=bgorder(tr,K);cp=fit(tr,bg,K,b'');ww={k:bytes.fromhex(v) for k,v in cp['wires'].items()};ww['base']=b''
 return tr,pairs,D,true,stop,K,bg,cp,ww
def evaluate_frozen(tr,pairs,D,true,stop,K,bg,cp,ww):
 out={}
 for depth in (D,2*D):
  p=pairs(depth);docs=[h+y for e in p for h,y in e];out[depth]=evaluate(docs,bg,K,b'',ww,p,stop)
 return dict(fit=cp,target_pairs=true,depth_train_max=D,control=out)
if __name__=='__main__':
 import json
 print(json.dumps(evaluate_frozen(*control())))
