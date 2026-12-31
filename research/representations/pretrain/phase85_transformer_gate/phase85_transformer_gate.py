"""Practical pretrained transformer canonical-token likelihood gate, not matched training."""
import os,time,json,hashlib,math,resource
from pathlib import Path
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM
def avail():
 for line in Path('/proc/meminfo').read_text().splitlines():
  if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
 return 0
def run():
 root=Path('/tmp/astra_qwen25_05b_20261231');r=Path('phase81_pg1228_test.raw').read_bytes();s=r.decode('utf-8')
 hist=json.load(open('phase79_pg244_ppm_result.json'));fit=json.load(open('phase79_context_fit_result.json'));rank=json.load(open('phase79_context_rank_result.json'))
 budget=hist['full_seconds']+fit['elapsed_s']+rank['seconds'] # already measured complete source fit
 nc=len(os.sched_getaffinity(0));torch.set_num_threads(max(1,nc-1));torch.set_num_interop_threads(1)
 t0=time.monotonic();tok=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False);M=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,trust_remote_code=False,torch_dtype=torch.float32,attn_implementation='sdpa');M.eval()
 ids=tok.encode(s,add_special_tokens=False);assert tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False).encode('utf-8')==r
 bos=M.config.bos_token_id;assert type(bos)is int
 seq=[bos]+ids;limit=min(len(ids),int(M.config.max_position_embeddings)-1)
 model_loaded=time.monotonic()-t0;vocab=int(M.config.vocab_size)
 # Per-token logit/FP64 logsumexp scratch lower accounting; actual RSS/available monitored.
 # Causal SDPA and KV remain additional actual measured memory.
 per=4*vocab+8*vocab
 room=avail();cap=max(1,min(limit,128,room//max(1,per))) # 128 is the largest completed batch before first process exit137; retain measured safe cap
 # Each pilot processes new real data; never discard/repeat scored tokens.
 bs=1;pos=0;past=None;losses=[];histories=[];best_rate=0.;best_bs=1;grow=True;t=time.monotonic()
 while pos<limit:
  rem=budget-(time.monotonic()-t)
  if rem<=0:break
  n=min(bs,limit-pos,max(1,avail()//max(1,per)))
  if histories:
   rate=max(1e-9,histories[-1]['tokens_per_s'])
   max_n=max(1,int(rem*rate))
   n=min(n,max_n)
  a=torch.tensor(seq[pos:pos+n],dtype=torch.long)[None,:]
  target=torch.tensor(seq[pos+1:pos+n+1],dtype=torch.long)
  start=time.monotonic()
  with torch.inference_mode():
   o=M(input_ids=a,past_key_values=past,use_cache=True)
   # Stable numerical loss of operational FP32 logits, convert one row at a time; do not allocate full FP64 logits.
   for j,row in enumerate(o.logits[0]):
    lg=row.to(torch.float64);losses.append(float((torch.logsumexp(lg,dim=-1)-lg[target[j]])/math.log(2)))
   past=o.past_key_values
   del o,lg
  dt=time.monotonic()-start;pos+=n;rate=n/dt
  histories.append({'n':n,'seconds':dt,'tokens_per_s':rate,'position':pos,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
  if rate>best_rate:best_rate=rate;best_bs=n
  else:grow=False
  bs=min(cap,2*n) if grow else best_bs
  Path('phase85_transformer_partial.json').write_text(json.dumps({'position':pos,'loss_bits':losses,'chunks':histories,'actual_score_s':time.monotonic()-t,'cap_after_exit137':cap}))
  if len(histories)%8==0:print(pos,'elapsed',time.monotonic()-t,'rate',rate,flush=True)
 # Find exact reversible byte boundary without including a split UTF-8 fragment.
 n=pos
 while n:
  pref=tok.decode(ids[:n],skip_special_tokens=False,clean_up_tokenization_spaces=False).encode('utf-8')
  if r.startswith(pref):break
  n-=1
 assert n and pref
 Path('phase85_transformer_common_prefix.raw').write_bytes(pref)
 weights=sum(p.stat().st_size for p in root.glob('*.safetensors'))
 out={'scope':'post-hoc practical pretrained Qwen comparison on already evaluated public Darwin text; unknown pretraining overlap, no matched training claim; exact decode canonical token path from fixed BOS, not byte-marginal','model':'Qwen/Qwen2.5-0.5B','revision':'060db6499f32faf8b98477b0a26969ef7d8b9987','torch':torch.__version__,'transformers':__import__('transformers').__version__,'parameter_count':sum(p.numel()for p in M.parameters()),'weight_bytes':weights,'dtype':'float32','bos':bos,'full_tokens':len(ids),'context_limit':int(M.config.max_position_embeddings),'scored_tokens':pos,'common_tokens':n,'common_bytes':len(pref),'common_sha':hashlib.sha256(pref).hexdigest(),'canonical_NLL_bits':math.fsum(losses[:n]),'canonical_bpb':math.fsum(losses[:n])/len(pref),'budget_s':budget,'prior_attempt':'exit137 after at least255 tokens, no result saved; retry measured cap128 and rowwise FP64 reduction','load_tokenize_s':model_loaded,'actual_score_s':time.monotonic()-t,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'threads':torch.get_num_threads(),'chunks':histories}
 Path('phase85_transformer_result.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='chunks'},flush=True)
if __name__=='__main__':run()
