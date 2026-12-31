"""Evaluator only: freeze models and predictions before reading gold forms.
No training method is imported, no gold-derived slot count or thresholds.
"""
from pathlib import Path
from collections import defaultdict
import argparse,json,hashlib,unicodedata,re,statistics,math
def norm(s):return unicodedata.normalize('NFC',s).casefold().strip()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def single(s):return re.fullmatch(r'[^\W\d_]+',s,flags=re.UNICODE)is not None
def read_predictions(p,lemmas):
 out=defaultdict(set)
 if p.endswith('.jsonl'):
  for line in Path(p).read_text().splitlines():
   if not line:continue
   r=json.loads(line);k=norm(r['lemma']);v=r['forms'];assert k in lemmas and isinstance(v,list)
   out[k].update(norm(w)for w in v if isinstance(w,str)and norm(w))
 elif p.endswith('.json'):
  x=json.load(open(p));x=x.get('predictions',x)
  assert isinstance(x,dict)
  for k,v in x.items():
   k=norm(k);assert k in lemmas and isinstance(v,list)
   out[k].update(norm(w)for w in v if isinstance(w,str)and norm(w))
 else:
  for l in Path(p).read_text().splitlines():
   if not l:continue
   k,w=l.split('\t',1);k=norm(k);assert k in lemmas
   if norm(w):out[k].add(norm(w))
 return out
def metrics(G,P,lemmas,predicate=None):
 n=tp=gp=pp=exact=0;prec=rec=f1=0.;missing=0;nonempty=0
 for l in lemmas:
  g=G[l];p=P.get(l,set())
  if predicate:g={x for x in g if predicate(x)};p={x for x in p if predicate(x)}
  # Empty gold slice has no recall; preserve its count and predictions in micro.
  t=len(g&p);tp+=t;gp+=len(g);pp+=len(p)
  if not g:missing+=1;continue
  n+=1;nonempty+=bool(p);exact+=p==g;prec+=t/len(p)if p else 0.;rec+=t/len(g);f1+=2*t/(len(p)+len(g))
 return {'lemmas_total':len(lemmas),'macro_gold_nonempty':n,'gold_empty_slice':missing,'pred_nonempty_on_nonempty_gold':nonempty,'macro_precision':prec/n if n else None,'macro_recall':rec/n if n else None,'macro_f1':f1/n if n else None,'exact_set_fraction':exact/n if n else None,'micro_TP':tp,'micro_gold':gp,'micro_pred':pp,'micro_precision':tp/pp if pp else 0.,'micro_recall':tp/gp if gp else None,'micro_f1':2*tp/(gp+pp)if gp+pp else None}
def main():
 p=argparse.ArgumentParser();p.add_argument('--freeze',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 f=json.load(open(a.freeze));assert sha(f['model_freeze'])==f['model_freeze_sha']
 for k,v in f['files'].items():assert sha(k)==v,k
 # All source CP and prediction files frozen, then gold form access.
 lem=Path(f['heldout_lemmas']).read_text().splitlines();lem=[norm(x)for x in lem];L=set(lem);assert len(lem)==len(L)
 vocab={q.split('\t',1)[0]for q in Path(f['vocab']).read_text().splitlines()};g=defaultdict(set)
 for line in Path(f['gold']).read_text(encoding='utf-8-sig').splitlines():
  q=line.split('\t')
  if len(q)!=3 or 'V' not in q[2].split(';'):continue
  lemma=norm(q[0]);form=norm(q[1])
  if lemma in L and form:g[lemma].add(form)
 assert all(g[l]for l in lem)
 pred={'identity':{l:{l}for l in lem},'none':{}}
 for k,v in f['predictions'].items():pred[k]=read_predictions(v, L)
 out={'scope':'custom unsupervised same-input transfer assay; heldout lemma names hidden during source acquisition, raw may contain unlabeled forms, no official slot score','heldout_lemmas':len(lem),'gold_forms':sum(map(len,g.values())),'gold_lemmas_literal_attested':sum(l in vocab for l in lem),'prediction_freeze_sha':sha(a.freeze),'metrics':{}}
 for k,v in pred.items():
  out['metrics'][k]={'all':metrics(g,v,lem),'single_token':metrics(g,v,lem,single),'corpus_attested':metrics(g,v,lem,lambda x:x in vocab),'corpus_unattested':metrics(g,v,lem,lambda x:x not in vocab),'missing_predictions':sum(l not in v for l in lem)}
 Path(a.out).write_text(json.dumps(out,indent=2));print({k:{n:w['all'][n]for n in ['macro_f1','micro_f1','exact_set_fraction','pred_nonempty_on_nonempty_gold']}for k,w in out['metrics'].items()})
if __name__=='__main__':main()
