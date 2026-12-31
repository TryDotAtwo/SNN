from pathlib import Path
from semantic_context_online import OnlineKAT
from phase79_context_fit import disp,lg
import json,time,resource
def main():
 raw=Path('phase79_pg2097_test.raw').read_bytes();cp=Path('phase79_context_attention_selected.bin').read_bytes()
 hist=json.load(open('phase79_pg244_ppm_result.json'));fit=json.load(open('phase79_context_fit_result.json'));rank=json.load(open('phase79_context_rank_result.json'))
 budget=hist['full_seconds']+fit['elapsed_s']+rank['seconds'];mem=hist['AS_cap']
 t=time.monotonic();X=OnlineKAT('./libsemantic_context_online.so',cp,len(raw),mem)
 prep=time.monotonic()-t;n=0;correct=0;ambiguous=0
 for c in raw:
  if time.monotonic()-t>=budget:break
  # Certified native argmax over all 256 candidate probabilities; overlap is unresolved.
  g=X.greedy()
  ambiguous+=g<0;correct+=g==c
  X.observe(c);n+=1
 A,T=X.mass();elapsed=time.monotonic()-t
 out={'scope':'already-scored TEST actual native full next-byte greedy decision then observed true byte, not generated text or LLM tokens','bytes':n,'total':len(raw),'budget_s':budget,'prepare_s':prep,'seconds':elapsed,'decision_and_observe_per_s':n/elapsed,'correct_unique_top':correct,'unresolved_overlap':ambiguous,'complete_log_mass':disp(A),'prefix_log_mass':disp(T),'stats':X.stats(),'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 Path('phase79_online_distribution_result.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='stats'})
 X.close()
if __name__=='__main__':main()
