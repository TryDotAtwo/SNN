from pathlib import Path
from phase84_rectangle_model import Rectangle
from phase83_split_model import maskwire
from phase79_context_attention_model import ContextAttention
import numpy as np,json,math,time,hashlib
def run():
 t=time.monotonic();W=np.load('phase83_lift_matrix.npy');cp=Path('phase79_context_attention_selected.bin').read_bytes();old=ContextAttention.read(cp)
 I=np.flatnonzero(np.any(W!=0,axis=1));J=np.flatnonzero(np.any(W!=0,axis=0))
 # Unobserved states preserve old kernel; not arbitrary source-free retuning.
 M=W[np.ix_(I,J)]/math.log(2)
 def fee(n):return len(maskwire(tuple(range(n))))*8
 fi=np.array([fee(n)for n in range(1,len(I)+1)]);fj=np.array([fee(n)for n in range(1,len(J)+1)])
 def best_mask(v,iv,fees):
  order=np.argsort(-v,kind='stable');g=np.cumsum(v[order])-fees;k=int(np.argmax(g))+1
  return tuple(sorted(map(int,iv[order[:k]])))
 def obj(A,B,u):
  return float(W[np.ix_(A,B)].sum())*u/math.log(2)-8*(len(maskwire(A))+len(maskwire(B)))
 # Ticket tiers derive from incumbent's actual evidence ratio, not arbitrary maximum.
 tickets=[];u=1
 while u<=old.ticket:tickets.append(u);u*=2
 if old.ticket not in tickets:tickets.append(old.ticket)
 rows=[]
 for u in tickets:
  best=None
  V=u*M
  seeds=[(int(a),)for a in I]+[None]
  for seed in seeds:
   if seed is None:A=tuple(map(int,I))
   else:A=seed
   B=best_mask(V[np.searchsorted(I,A),:].sum(axis=0),J,fj)
   prev=obj(A,B,u)
   while True:
    AA=best_mask(V[:,np.searchsorted(J,B)].sum(axis=1),I,fi)
    BB=best_mask(V[np.searchsorted(I,AA),:].sum(axis=0),J,fj)
    z=obj(AA,BB,u)
    if z<=prev:break
    A,B,prev=AA,BB,z
   x=Rectangle(old.base,old.ticket,A,B,u);w=x.wire();assert Rectangle.read(w)==x
   v=float(W[np.ix_(A,B)].sum())*u/math.log(2)-8*(len(w)-len(cp))
   if best is None or v>best['linear_proxy_paid']:best={'u':u,'query':list(A),'donor':list(B),'code_bytes':len(w),'wire_hex':w.hex(),'linear_proxy_paid':v}
  if best and best['linear_proxy_paid']>0:rows.append(best)
 out={'scope':'FIT only actual all-use posterior derivative rectangle proposals, finite coordinate maxima not global; full exact likelihood required','source_lift_sha':hashlib.sha256(Path('phase83_lift_matrix.npy').read_bytes()).hexdigest(),'source_context_states':[len(I),len(J)],'tickets':tickets,'offers':rows,'seconds':time.monotonic()-t}
 Path('phase84_rectangle_proposal.json').write_text(json.dumps(out,indent=2));print('offers',len(rows),'time',out['seconds'],'best',max([r['linear_proxy_paid']for r in rows],default=0))
if __name__=='__main__':run()
