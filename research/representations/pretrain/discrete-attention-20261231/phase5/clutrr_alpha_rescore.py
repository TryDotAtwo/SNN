"""Frozen CLUTRR alpha-unmatched re-score, not a new fit or independent final. 
Do not call with official final. Read only two already used pinned public CSVs.
JS packaging optional; ordinary CLI: python alpha_frozen.py ../phase3/categorical_checkpoint.json
"""
import json,gzip,base64,hashlib,math,time,collections,sys
import clutrr_alpha as al
import clutrr_driver as d
import categorical as residual
def main(wrap):
 t=time.perf_counter();models={}
 for e in wrap:
  b=gzip.decompress(base64.b64decode(e['blob']));assert hashlib.sha256(b).hexdigest()==e['sha'];models[e['name']]=json.loads(b)
 assert models['joint']['base']==models['lex']['base'] and models['lex']['native'] is None
 train,fit=al.once('train');_,val=al.once('validation');raw0,canon=al.mapping(train)
 trainrows=[(p,(v+'\n').encode()) for p,_,v in fit];labels=sorted(set(y for _,y in trainrows));nb=d.train_nb(trainrows)
 bins=collections.defaultdict(list)
 for p,(k,*_),v in val:
  if p in raw0:continue
  group='alpha_equivalent_beyond_literal' if k in canon else 'alpha_unmatched'
  y=(v+'\n').encode(); assert y in labels
  vals=[];full=[];ans=[]
  for m in [models['joint'],models['lex']]:
   z={};source=residual.readout(m,p+y)
   full.append(math.fsum(map(math.log,source)))
   for c in labels:
    w=source if c==y else residual.readout(m,p+c); assert w[:len(p)]==source[:len(p)]
    z[c]=math.fsum(map(math.log,w[len(p):]))
   vals.append(z);ans.append(z[y])
  wins=[d.winner(v) for v in vals]; bins[group].append((len(p+y),len(y),*full,*ans,wins[0]==y,wins[1]==y,d.pred_nb(nb,p)==y,vals[0]!=vals[1],wins[0]!=wins[1]))
 out={}
 def scores(rs):
  b,yb=sum(r[0] for r in rs),sum(r[1] for r in rs);t=[sum(r[i] for r in rs) for i in range(2,6)]
  return dict(n=len(rs),bytes=b,answer_bytes=yb,whole_bpb=[-s/b/math.log(2) for s in t[:2]],ans_bpb=[-s/yb/math.log(2) for s in t[2:]],joint_loglik_gain_nats=t[0]-t[1],joint_answer_gain_nats=t[2]-t[3],correct_joint_lex_supervisedNB=[sum(r[i] for r in rs) for i in (6,7,8)],improvements=sum(r[6] and not r[7] for r in rs),regressions=sum(r[7] and not r[6] for r in rs),candidate_scores_changed=sum(r[9] for r in rs),argmax_label_changed=sum(r[10] for r in rs))
 for k,v in bins.items():out[k]=scores(v)
 out['old_literal_clean_reconciled']=scores(sum(bins.values(),[]))
 assert [out['alpha_unmatched']['n'],out['alpha_equivalent_beyond_literal']['n']]==[133,61]
 assert out['old_literal_clean_reconciled']['correct_joint_lex_supervisedNB']==[14,14,52]
 print(json.dumps(dict(hashes={e['name']:e['sha'] for e in wrap},nclasses=len(labels),results=out,no_final=True,wall_s=time.perf_counter()-t),indent=2))
if __name__=='__main__':main(json.load(open(sys.argv[1])))
