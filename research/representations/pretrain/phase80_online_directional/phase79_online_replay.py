from pathlib import Path
from semantic_context_online import OnlineKAT
from phase79_context_fit import disp,lg
import json,time,resource
def main():
 # Post-hoc implementation/cost check on already-scored TEST; no model fitting.
 raw=Path('phase79_pg2097_test.raw').read_bytes();cp=Path('phase79_context_attention_selected.bin').read_bytes()
 hist=json.load(open('phase79_pg244_ppm_result.json'));fit=json.load(open('phase79_context_fit_result.json'));rank=json.load(open('phase79_context_rank_result.json'))
 budget=hist['full_seconds']+fit['elapsed_s']+rank['seconds'];mem=hist['AS_cap']
 t=time.monotonic(); X=OnlineKAT('./libsemantic_context_online.so',cp,len(raw),mem)
 prep=time.monotonic()-t;n=0
 for c in raw:
  if time.monotonic()-t>=budget:break
  X.observe(c);n+=1
 A,T=X.mass();elapsed=time.monotonic()-t
 out={'scope':'actual frozen online byte-by-byte replay of already-scored book; not fresh test or generation','bytes':n,'total':len(raw),'budget_s':budget,'prepare_s':prep,'seconds':elapsed,'byte_per_s':n/elapsed,'complete_log_mass':disp(A),'prefix_log_mass':disp(T),'stats':X.stats(),'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
 if n==len(raw):
  h=json.load(open('phase79_context_test_result.json'));expected=[h['selected_log_mass'][0]-lg(h['prep']['base_inverse'][1]),h['selected_log_mass'][1]-lg(h['prep']['base_inverse'][0])]
  out['offline_log_mass_display']=expected
  out['display_agreement']=max(abs(disp(T)[0]-expected[0]),abs(disp(T)[1]-expected[1]))
 Path('phase79_online_replay_result.json').write_text(json.dumps(out,indent=2))
 print({k:v for k,v in out.items() if k!='stats'})
 X.close()
if __name__=='__main__':main()
