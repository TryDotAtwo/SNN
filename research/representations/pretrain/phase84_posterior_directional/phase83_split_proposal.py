from pathlib import Path
from phase83_split_model import TicketSplit
from phase79_context_attention_model import ContextAttention
import json,numpy as np,math,time,hashlib
def run():
 t=time.monotonic();cp=Path('phase79_context_attention_selected.bin').read_bytes();eq=ContextAttention.read(cp);u0=eq.ticket;assert eq.depth==1
 W=np.load('phase83_lift_matrix.npy');assert W.shape==(256,256)
 rk=json.load(open('phase79_context_rank_result.json'));r=next(x for x in rk['score_rows'] if x['d']==1)
 # Use actual offered source d=1 tickets, not a target-dependent hand-crafted grid.
 menu=sorted({c['u'] for c in r['proposals']}|{u0})
 out=[]
 for u in menu:
  if u==u0:continue
  v=np.diag(W)*(u-u0)/math.log(2)
  ids=sorted((i for i in range(256)if v[i]>0),key=lambda a:(-v[a],a))
  if not ids:continue
  best=None
  for k in range(1,len(ids)+1):
   s=tuple(sorted(ids[:k]));z=TicketSplit(eq.base,u0,u,s).wire();q=TicketSplit.read(z)
   assert all(q.effective_ticket(a)==(u if a in s else u0)for a in range(256))
   pred=float(sum(v[a]for a in s))-8*(len(z)-len(cp))
   row={'u':u,'mask':list(s),'code_bytes':len(z),'wire_hex':z.hex(),'linear_proxy_paid':pred}
   if best is None or pred>best['linear_proxy_paid']:best=row
  if best['linear_proxy_paid']>0:out.append(best)
 out.sort(key=lambda x:x['linear_proxy_paid'],reverse=True)
 d={'scope':'FIT posterior derivative proposal only; exact causal counts, not finite edit acceptance','source_lift_sha':hashlib.sha256(Path('phase83_lift_matrix.npy').read_bytes()).hexdigest(),'incumbent_sha':hashlib.sha256(cp).hexdigest(),'offers':out,'seconds':time.monotonic()-t}
 Path('phase83_split_proposal.json').write_text(json.dumps(d,indent=2));print('offers',len(out),'max',out[:1])
if __name__=='__main__':run()
