"""Pure whole-answer verbatim-copy envelope on pinned public CLUTRR dev.
Never feed known answer positions, labels, options or oracle subjects to any training.
"""
import json,time,collections,math,base64,gzip,hashlib,re,sys
import clutrr_alpha as al
import categorical as cat
def minimum(p,s):
 m=len(s);d=[0]+[m+1]*m
 for j in range(m):
  if d[j]>m:continue
  for k in range(j+1,m+1):
   if s[j:k] not in p:break
   d[k]=min(d[k],1+d[j])
 return d[m] if d[m]<=m else None
def main(w):
 t=time.perf_counter();e=next(v for v in w if v['name']=='lex');b=gzip.decompress(base64.b64decode(e['blob']));assert hashlib.sha256(b).hexdigest()==e['sha'];cp=json.loads(b)
 tr,_=al.once('train');_,val=al.once('validation');_,full=al.mapping(tr);hits=collections.Counter();mt=collections.Counter();bits=collections.defaultdict(float);chars=collections.Counter();nclasses=collections.defaultdict(collections.Counter);docN=0
 for p,(k,_,_),tgt in val:
  if k in full:continue
  docN+=1;s=tgt.encode();y=s+b'\n';q=cat.readout(cp,p+y);cost=-math.fsum(math.log2(v) for v in q[len(p):])
  ns=minimum(p,s);unknown=set(s)-set(p);assert (ns is None)==bool(unknown)
  mt['impossible' if ns is None else str(ns)]+=1
  for c in unknown:chars[str(c)]+=1
  one=s in p;sep=re.search(rb'(?<![A-Za-z0-9_])'+re.escape(s)+rb'(?![A-Za-z0-9_])',p) is not None
  for group,ok in [('all',True),('arbitrary_previous_contiguous_stem_plus_free_LF',one),('word_boundary_whole_stem_plus_free_LF',sep),('literal_full_stem_and_LF',y in p),('arbitrarily_many_static_substrings_plus_free_LF',not unknown),('no_literal_byte_source',bool(unknown))]:
   if ok:hits[group]+=1;bits[group]+=cost
  nclasses[tgt]['all']+=1;nclasses[tgt]['whole_stem']+=one;nclasses[tgt]['any_fragments']+=(ns is not None)
 assert docN==133
 print(json.dumps(dict(alpha_clean_rows=docN,lexical_checkpoint_sha=e['sha'],oracle_counts={k:hits[k] for k in ['all','arbitrary_previous_contiguous_stem_plus_free_LF','word_boundary_whole_stem_plus_free_LF','literal_full_stem_and_LF','arbitrarily_many_static_substrings_plus_free_LF','no_literal_byte_source']},lexical_observed_complete_answer_bits_by_subset=bits,minimum_number_of_any_verbatim_prompt_substrings_to_spell_stem=mt,missing_input_byte_rows_by_ascii=chars,labels_by_counts=dict(nclasses),official_final_opened=False,wall_s=time.perf_counter()-t),indent=2))
if __name__=='__main__':main(json.load(open(sys.argv[1])))
