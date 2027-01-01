"""Exact same immutable Phase362 shared role chart, all positive rates.
No raw source replay. Physical Farey-cell minimum ULEB rate fee.
"""
import pickle,json,time,resource,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from joint_latent_parse import Limits
from predictive_state_operations import Work
from portable_predictive_instrument import Limits as ALimits
from bernstein_recipe_selection import Term,Event,Panel
from structured_role_reweight import Model
from subspan_role_program import Model as Role

def main(sec,cells,work,limbs,out):
 t=time.monotonic();oldhash,source,tickets,rolewire,R=pickle.loads(Path('phase362_role_reweight_chart.private.bin').read_bytes());old=Path('phase234_causal_query_library.private.bin').read_bytes();assert hashlib.sha256(old).hexdigest()==oldhash and source==hashlib.sha256(Path('prontoqa_train_inputs.jsonl').read_bytes()).hexdigest();role=Role.read(rolewire);S=1<<24;L=Limits(work,cells,sec,bits=limbs);W=Work(work,cells,sec);A=ALimits(limbs,250000000,250000000,24,W);events=tuple(Event(B,tuple(Term((),())if r is None else Term(r[0],r[1],True)for r in Q))for B,Q in R)
 def price(x):return Model(old,role,x).wire()
 with Panel(events,tickets,L,A,W,source_token=source,old_token=oldhash,expected=len(R),bits=24,owner_certified=True)as P:
  G=P.geometry();Q=P.search(old,price,fee_floor=lambda a,b,m:len(price(m)),decision=True);B=Q.pop('best');A0=None if B is None else dict(rate=[B.rate.numerator,B.rate.denominator],cp_bytes=len(B.cp),raw_bits=[z/S for z in B.raw],paid_bits=[z/S for z in B.paid]);O=dict(scope='actual same fixed decoded SRP1 role and JQG2 source chart, all positive rational rates, exact Farey-cell actual CP fee; not other roles or architecture',geometry=G,receipt={k:v for k,v in Q.items()if k not in ('source_token','old_token')},best=A0,active_paid_upper_bits=Q['active_paid_upper']/S if Q['active_paid_upper']is not None else None,limits=L.receipt(),named_work=W.n,seconds=time.monotonic()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path(out+'.json').write_text(json.dumps(O,indent=2));return O
if __name__=='__main__':print(json.dumps(main(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]),indent=2))
