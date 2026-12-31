"""Evaluator only. Execute AFTER actual learned checkpoint freeze. Loads
hidden oracle solely to score raw free answers, not to choose model/map."""
from pathlib import Path
import json,hashlib,time,math,resource
from collections import Counter
from phase112_multitransducer import tmg_read,score_multi,fields
from phase109_direct_provider import direct_read,run
from frozen_context_native import NativeFrozen
from ncl_online_replay import NativeFNGReplay
from dgr_online import NativeDGRReplay
from tmg_online import NativeTMGReplay
from phase115_public_compiler import read as compiler_read,predict
from phase79_context_fit import disp
def sha(x):return hashlib.sha256(x).hexdigest()
def packet(docs):
  raw=bytearray();off=[0]
  for d in docs:raw.extend(d);off.append(len(raw))
  return bytes(raw),off
def main():
 t=time.monotonic();freeze=json.load(open('phase115_control_model_freeze.json'));pre=json.load(open('phase115_control_prereg.json'));learner=Path(freeze['learner_path']).read_bytes();compiler=Path('phase115_public_compiler.bin').read_bytes();assert sha(learner)==freeze['learner_sha'] and sha(compiler)==freeze['compiler_sha']
 for p,h in freeze['files'].items():assert sha(Path(p).read_bytes())==h,p
 # Only now open evaluator-held oracle. No source fit runs after this
 # for this controlled panel; subsequent model work needs a new task.
 op=Path('phase115_control_oracle.json');assert sha(op.read_bytes())==pre['oracle_sha'];oracle=json.loads(op.read_text());truth={int(k):v for k,v in oracle['map'].items()}
 old,pairs,tn,td=tmg_read(learner);mapped=dict(zip(pairs[::2],pairs[1::2]));base,*_=fields(old);writer,dn,dd=direct_read(old)
 assert sha(old)==sha(Path('phase109_root_direct_candidate.bin').read_bytes()) and sha(base)==pre['source']['base_sha']
 em=json.load(open('phase115_control_eval_inputs_meta.json'));raw=Path('phase115_control_eval_inputs.raw').read_bytes();assert sha(raw)==em['sha']==oracle['eval_input_sha'];docs=[raw[a:b]for a,b in zip(em['offsets'],em['offsets'][1:])]
 donors=[bytes.fromhex(x)for x in oracle['target_donors']];targets=[bytes(truth[a]for a in w)for w in donors];L=em['target_length'];assert all(len(y)==L and y not in h for h,y in zip(docs,targets))
 src=Path('phase115_control_train.raw').read_bytes();assert sha(src)==oracle['source_sha'];strict=[y not in src for y in targets];N=len(docs);assert N==len(targets)>1
 control={'map_cells':len(mapped),'true_covered':pre['source']['covered_symbols'],'correct_cells':sum(mapped.get(a)==b for a,b in truth.items()),'wrong_extra':sum(truth.get(a)!=b for a,b in mapped.items()),'strict_count':sum(strict)}
 del src
 mem=json.load(open('phase79_pg244_ppm_result.json'))['AS_cap'];bud=300.;R={}
 # Fixed same common byte horizon; no forced answer or postprocess repair.
 for name,cp in (('FNG2',base),('DGR1',old),('TMG1',learner)):
  st=time.monotonic()
  if name=='FNG2':M=NativeFNGReplay('./libtmg_online.so',cp,mem,bud)
  elif name=='DGR1':M=NativeDGRReplay('./libtmg_online.so',cp,mem,bud,horizon=max(map(len,docs))+L,route='interval',cache_bytes=0)
  else:M=NativeTMGReplay('./libtmg_online.so',cp,mem,bud,horizon=max(map(len,docs))+L,route='interval',cache_bytes=0)
  prep=time.monotonic()-st;correct=correct_strict=complete=unresolved=0;pred_hash=hashlib.sha256()
  for i,h in enumerate(docs):
    if time.monotonic()-st>=bud:unresolved+=N-i;break
    M.reset();pre0=M.replay(h,[0,len(h)],bud-(time.monotonic()-st),greedy=False)
    if not pre0['complete']:unresolved+=1;continue
    y,g=M.generate(L,bud-(time.monotonic()-st),mode='greedy');pred_hash.update(y)
    if not g['complete'] or len(y)!=L:unresolved+=1;continue
    complete+=1;ok=y==targets[i];correct+=ok;correct_strict+=ok and strict[i]
  M.close();R[name]={'correct':correct,'complete':complete,'unresolved':unresolved,'accuracy_all':correct/N,'strict_correct':correct_strict,'strict_accuracy':correct_strict/max(1,sum(strict)),'prediction_sha':pred_hash.hexdigest(),'physical_bytes':len(cp),'preparation_s':prep,'full_s':time.monotonic()-st}
  print(name,R[name],flush=True)
 st=time.monotonic();ys=[predict(compiler,h)for h in docs];R['TCB1']={'correct':sum(y==z for y,z in zip(ys,targets)),'complete':N,'accuracy_all':sum(y==z for y,z in zip(ys,targets))/N,'strict_correct':sum(y==z and s for y,z,s in zip(ys,targets,strict)),'physical_bytes':len(compiler),'full_s':time.monotonic()-st};R['COPY']={'correct':sum(w==y for w,y in zip(donors,targets)),'complete':N,'scope':'actual designated causal donor itself, no transformation'}
 # Conditional NLL in exact native aggregate, same prompts and answers.
 H,ho=packet(docs);C,co=packet([h+y for h,y in zip(docs,targets)]);F=NativeFrozen('./libfrozen_context_native.so',base,mem,bud);base_nll={}
 for nm,r,o in [('h',H,ho),('c',C,co)]:
  ticks=(2*len(r)-1).bit_length();q=F.score(r,bud,ticks,offsets=tuple(o),route='auto',goto='auto');base_nll[nm]=[v/2**ticks for v in q.stats['raw_ticks']];q.close()
 F.close()
 for nm in ('FNG2','DGR1','TMG1'):
  vals={}
  for k,r,o in [('h',H,ho),('c',C,co)]:
   if nm=='FNG2':gain=[0.,0.]
   elif nm=='DGR1':gain=disp(run('./libdirect_provider.so',writer,dn,dd,r,o,mem,bud)['relative'])
   else:gain=disp(score_multi('./libmultitransducer.so',old,pairs,tn,td,r,o,mem,bud)['relative'])
   vals[k]=[base_nll[k][0]-gain[1],base_nll[k][1]-gain[0]]
  R[nm]['mean_conditional_NLL_bits_per_word']=[(vals['c'][0]-vals['h'][1])/N,(vals['c'][1]-vals['h'][0])/N]
 out={'scope':'Controlled raw atomic-demonstration learning, unseen compositional heldout donors same full AC state, actual free common-length words; target map evaluator-held only, no natural or broad reasoning claim','cases':N,'answer_bytes':L,'static_mean_NLL_lower':math.log2(N),'model_freeze_sha':sha(Path('phase115_control_model_freeze.json').read_bytes()),'map_diagnostic':control,'parser_derived_TMG_identical_CP':freeze['parser_tmg_identical'],'models':R,'elapsed_s':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss};Path('phase115_control_evaluation_result.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
