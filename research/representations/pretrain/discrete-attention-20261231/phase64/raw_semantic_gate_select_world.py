"""Authoritative exact native FIT comparison, full portable checkpoint
fee including actual gate integers. No raw score rerun."""
import json,sys,hashlib
from pathlib import Path
from fractions import Fraction as F
from big_factor_log_intervals import mantissa_bounds
from raw_semantic_launch_world import pack
from raw_semantic_context import ContextModel
from raw_lexical_odds import put
def logS(z,upper=False):
 m,e=z;q=1<<32;return F(mantissa_bounds(int(m),32)[int(upper)],q)+int(e)
def logR(z):return logS(z[0]),logS(z[1],True)
def main(log,plan,out,prefix,contextfile):
 J=[json.loads(x)for x in Path(log).read_text().splitlines()];N=json.load(open(plan));names=N['arms'];old=json.load(open(prefix+'_raw_ppm_result.json'))
 base=next(x for x in J if x['kind']=='ppm');a,b=logR(base['base_inverse']);assert max(a,F(old['base']['raw_NLL'][0]))<=min(b,F(old['base']['raw_NLL'][1]))
 cr=next(x for x in J if x['kind']=='baseline');c,d=logR(cr['ratio']);fee=8*(old['best']['bytes']-old['base']['bytes']);assert max(c-fee,F(old['best']['paid_gain'][0]))<=min(d-fee,F(old['best']['paid_gain'][1]))
 ctx=ContextModel.read(Path(contextfile).read_bytes());meta=json.load(open(prefix+'_launch_meta.json'));suffix=bytes.fromhex(meta['selected_suffix_hex']);B=Path(prefix+'_raw_ppm_copy.bin').read_bytes()
 rows=[];best={};codes={}
 for x in J:
  if x['kind']!='candidate':continue
  k=names[x['head']];a,b=x['a'],x['b'];h=Path(prefix+'_launch_'+k+'.head').read_bytes();cp=pack(ctx,suffix,k,h,a,b,B)
  extra=len(cp)-len(B)-x['fee_bytes'];assert extra>=0
  l,u=logR(x['relative_paid']);iv=(l-8*extra,u-8*extra);raw=logR(x['raw_ratio'])
  z=dict(kind=k,gate=[a,b],bytes=len(cp),paid_gain_vs_copy=list(map(str,iv)),paid_display=list(map(float,iv)),raw_gain_vs_copy=list(map(str,(raw[0]-d,raw[1]-c))),seconds=x['seconds'],sha256=hashlib.sha256(cp).hexdigest())
  rows.append(z);codes[z['sha256']]=cp
  if k not in best or iv[0]>F(best[k]['paid_gain_vs_copy'][1]):best[k]=z
 if not rows:raise RuntimeError("no complete score")
 def lo(z):return F(z['paid_gain_vs_copy'][0])
 def hi(z):return F(z['paid_gain_vs_copy'][1])
 op=max((x for k,x in best.items()if k in ('unweighted','weighted','weighted_success')),key=lo,default=None)
 compare=[x for x in rows if x['kind'] not in ('unweighted','weighted','weighted_success')]
 # Every completed control threshold included, not assume unscored
 # choices excluded; qualification scoped attained offered controls.
 control=max(compare,key=hi,default=None);qual=op is not None and lo(op)>max(F(0),hi(control)if control else F(0))
 O=dict(scope=N['scope'],baseline_copy_raw_ratio_bits=list(map(str,(c,d))),oracle=next(x for x in J if x['kind']=='arbitrary_gate_oracle'),native_final=J[-1],completed=len(rows),rows=rows,best=best,operation_best=op,control_best=control,qualifies=qual)
 for k,x in best.items():Path(out+'_'+k+'.bin').write_bytes(codes[x['sha256']])
 if qual:Path(out+'_selected.bin').write_bytes(codes[op['sha256']])
 Path(out+'_result.json').write_text(json.dumps(O,indent=2));print({k:(x['gate'],x['paid_display'])for k,x in best.items()});print('qualifies',qual,'native',O['native_final'])
if __name__=='__main__':main(*sys.argv[1:])
