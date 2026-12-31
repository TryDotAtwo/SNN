"""Fresh independent raw prompt cylinders, frozen model and candidate bank.
Each known label includes identical closing suffix. Shared trie prefill;
no candidate uses a gold answer to choose model, parser, gate or spelling."""
from semantic_prompt_packet import Compiler
from raw_semantic_gate_select import logS
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
from collections import defaultdict,Counter
from fractions import Fraction as F
import subprocess,json
def logprob(v):
 return logS((v['lo_m'],v['lo_e'])),logS((v['hi_m'],v['hi_e']),True)
def evaluate(target,M,B,manifest):
 R={}
 for name in manifest['prompt_models']:
  t=perf_counter();end=t+manifest['prompt_seconds_per_arm'];G=M[name]
  # Reconstruct exact frozen CP already verified by caller; use immutable
  # path bytes rather than re-encoding any learned target from TEST.
  cp=Path(manifest['models'][name]['path']).read_bytes();C=Compiler(cp);A=[];I=[];prep=Counter()
  for j,(offset,p,y,L)in enumerate(target):
   if perf_counter()>=end:break
   try:case=C.compile(p,end)
   except RuntimeError:prep['context_refusal']+=1;continue
   A.append(case);I.append(j);prep['raw_prompt_bytes']+=len(p);prep['full_offer_rows']+=case.stats['full_offer_rows'];prep['branch_parser_calls']+=case.stats['branch_parser_calls']
  psec=perf_counter()-t;res=defaultdict(lambda:defaultdict(Counter));loss=defaultdict(lambda:[F(0),F(0)]);native_final=None;N=0;rc=None
  for k,(off,p,y,L)in enumerate(target):
   for group in ('all','depth_'+str(L)):
    for arm in ('base','semantic'):res[group][arm]['requested']+=1
  if A and perf_counter()<end:
   with TemporaryDirectory()as tmp:
    path=Path(tmp)/'prompt.spp';path.write_bytes(C.packet(A))
    remain=end-perf_counter()
    # Exact fallback only for ambiguous interval rank (mode1). Cap from
    # finite admitted trie work, not number of desired correct answers.
    exact_step_cap=sum(len(case.prompt)+len(C.T.child)-1 for case in A)
    proc=subprocess.Popen([manifest['prompt_executable'],str(path),str(manifest['prompt_named_budget']),'1',str(exact_step_cap),str(max(.001,remain))],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    for line in proc.stdout:
      z=json.loads(line)
      if 'case'not in z:native_final=z;continue
      N+=1;j=I[z['case']];_,p,y,L=target[j];yi=G.A.index(y)if y in G.A else -1
      for arm in ('base','semantic'):
       winners=z[arm+'_best'];resolved=z['resolved'] or len(winners)==1
       exact_tie=bool(z['exact'] and len(winners)>1);correct=(min(winners)==yi)if resolved and winners else None
       for group in ('all','depth_'+str(L)):
        c=res[group][arm];c['evaluated']+=1;c['oov']+=yi<0;c['resolved']+=resolved;c['exact_tie']+=exact_tie
        if yi>=0:
         c['correct_lower']+=bool(correct)if resolved else False;c['correct_upper']+=bool(correct)if resolved else yi in winners
         q=logprob(z['scores'][yi][arm]);loss[(group,arm)][0]-=q[1];loss[(group,arm)][1]-=q[0];c['known_gold_nll_rows']+=1
    stderr=proc.stderr.read();rc=proc.wait()
  out={}
  for group,D in res.items():
   out[group]={}
   for arm,c in D.items():
    c['uncompleted']=c['requested']-c['evaluated']
    # The requested-panel accuracy upper counts uncompleted as unknown
    # not incorrect. OOV included in denominator; known-target raw NLL
    # separately conditional on the evaluated known spelling support.
    c['correct_upper_requested']=c['correct_upper']+c['uncompleted']
    q=loss[(group,arm)];out[group][arm]=dict(c,known_gold_NLL=[str(x)for x in q],known_gold_NLL_display=list(map(float,q)))
  R[name]=dict(scope='fresh BOS each raw prompt+candidate, all full cylinders, same frozen raw labels/suffix, baseline paired and same causal source history, no parameter fitting',aggregate=out,compiled=len(A),evaluated=N,compile_seconds=psec,preparation=dict(prep),native_final=native_final,exit_code=rc,seconds=perf_counter()-t)
 return R
