"""TRAIN-only post-negative obstruction diagnostic. No new fit or model selection."""
import sys,collections,hashlib,json,math,time
from compute_support import *
from compute_fit import *
def main(path,basename):
 st=time.monotonic();fit,_=source(path);sys.set_int_max_str_digits(max(4300,max(map(len,fit))))
 _,eligible,stats=prepare(fit);cap=stats['max_record_bytes'];sys.set_int_max_str_digits(max(4300,8*cap+2))
 b=WB.unpack(open(basename+'.wb','rb').read());base,lp=b.line_losses(fit)
 keys_impossible=0;loss_sum=0;keybits_sum=0;results=[]
 numeric_candidates=0;n_upper_body=0;n_upper_full=0;n_body=0;n_full=0;n_nofmt=0
 strict_rules=0;strict_group=0;strict_hit_union=set();strict_absent_prefix=set()
 for k,rr in eligible.items():
  g=GroupFit(k,rr,lp,cap);keybits=8*len(keybytes(k));all_loss=sum(g.loss);loss_sum+=all_loss;keybits_sum+=keybits
  keys_impossible+=int(keybits>=all_loss)
  nums=[];lit=(None,0.,0.,())
  for pr in programs(k,rr,cap):
   if pr.type!='n':continue
   for (p,s),ii in hits_numeric(rr,pr.vals).items():
    atoms=[None if v is None else p+v+s for v in pr.vals]
    if pr.op=='copy':lit=take(lit,g.fit(Rule(1,op=pr.op,sels=pr.sels,p=p,s=s),atoms));continue
    dt,dv,dy,nc=distinct_support(rr,pr.vals,ii)
    if min(dt,dv,dy)<2 or not nc:continue
    numeric_candidates+=1
    r,net,gross,hits=g.fit(Rule(1,op=pr.op,sels=pr.sels,p=p,s=s),atoms)
    if not r:
     # w=0 => nonpositive optimum; retain rule's finite cost for rigorous upper diagnostics.
     r=Rule(1,1,pr.op,pr.sels,p,s);net=-8*len(wire(r));gross=0.
    h=[i for i,x in enumerate(atoms) if x is not None and len(x)<=cap and
       (x==rr[i].y or not rr[i].complete() and x.startswith(rr[i].y))]
    U=sum(g.loss[i] for i in h);body=8*len(wire(r));core=body-8*(len(bs(p))+len(bs(s)))
    n_upper_body+=int(U>body);n_upper_full+=int(U>body+keybits)
    n_body+=int(gross>body);n_full+=int(gross>body+keybits);n_nofmt+=int(gross>core)
    strict=[i for i in h if rr[i].complete() and rr[i].y.strip()==pr.vals[i]]
    strict_noncopy=[i for i in strict if pr.vals[i] not in rr[i].x]
    causal_noncopy=[]
    for i in strict_noncopy:
     x=rr[i];prefix=b''.join(lines(fit[x.doc])[:x.line+1])
     if pr.vals[i] not in prefix:causal_noncopy.append(i)
    strictgood=len({rr[i].vals for i in strict})>=2 and len({pr.vals[i] for i in strict})>=2 and bool(strict_noncopy)
    if strictgood:
     strict_rules+=1;strict_hit_union.update((rr[i].doc,rr[i].line) for i in strict)
     strict_absent_prefix.update((rr[i].doc,rr[i].line) for i in causal_noncopy)
    nums.append(dict(op=pr.op,sels=pr.sels,gross_bits=gross,upper_hit_loss_bits=U,body_bits=body,
      whole_key_body_net=gross-body-keybits,free_router_net=gross-body,optimistic_free_router_and_renderer_net=gross-core,
      support_hits=len(h),strict_scalar_hits=len(strict),strict_noncopy_hits=len(strict_noncopy),strict_causal_noncopy_hits=len(causal_noncopy),
      distinct_support_inputs=dt,distinct_support_values=dv,strict_credible=bool(strictgood)))
  if not nums:continue
  strict_group+=int(any(x['strict_credible'] for x in nums))
  for z in g.literals():lit=take(lit,z)
  # None code means pure WB. Group key is identical and absent from these body-only scores.
  lb=max(0.,lit[1]) if lit[0] else 0.
  best=max(nums,key=lambda x:x['free_router_net'])
  bestgross=max(nums,key=lambda x:x['gross_bits'])
  results.append(dict(key_sha=hashlib.sha256(keybytes(k)).hexdigest(),rows=len(rr),distinct_inputs=len({r.vals for r in rr}),
     key_bits=keybits,all_target_nll_bits=all_loss,numeric_candidates=len(nums),best_numeric_body=best,
     best_numeric_gross=bestgross,best_literal_body_net_bits=lb,
     best_literal_type=lit[0].typ if lit[0] else None,strict_credible_candidates=sum(x['strict_credible'] for x in nums),
     numeric_body_beats_literal=best['free_router_net']>lb))
 out=dict(base_train_bits=base,eligible_groups=len(eligible),eligible_key_cost_exceeds_even_all_target_loss=keys_impossible,
   sum_eligible_all_target_nll_bits=loss_sum,sum_eligible_separate_key_bits=keybits_sum,
   numeric_candidates=numeric_candidates,numeric_groups=len(results),upper_hit_loss_can_pay_body=n_upper_body,
   upper_hit_loss_can_pay_key_body=n_upper_full,actual_positive_body_only=n_body,actual_positive_key_and_body=n_full,
   optimistic_no_router_no_renderer_actual_positive_core=n_nofmt,strict_scalar_credible_candidates=strict_rules,
   strict_scalar_credible_groups=strict_group,strict_scalar_hit_pair_union=len(strict_hit_union),
   strict_scalar_causal_prefix_absent_pair_union=len(strict_absent_prefix),
   max_gross_sum_per_numeric_group=sum(max(0.,x['best_numeric_gross']['gross_bits']) for x in results),
   hypothetical_free_router_numeric_body_net_sum=sum(max(0.,x['best_numeric_body']['free_router_net']) for x in results),
   hypothetical_free_router_increment_above_lit=sum(max(0.,x['best_numeric_body']['free_router_net']-x['best_literal_body_net_bits']) for x in results),
   positive_numeric_body_beats_literal_groups=sum(x['numeric_body_beats_literal'] for x in results),
   group_reports=results,wall_sec=time.monotonic()-st)
 print(json.dumps(out,sort_keys=True))
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
