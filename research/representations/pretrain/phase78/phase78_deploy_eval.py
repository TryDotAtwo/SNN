from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
import json

def h(z):return sha256(z).hexdigest()
def main():
 M=json.load(open('phase78_deploy_meta.json'));g=Path('phase78_deploy_gold.json').read_bytes();assert h(g)==M['gold_sha'];Y=json.loads(g);A={};D={};R={}
 for arm in ('uniform','barrier'):
  r=json.load(open('phase78_deploy_'+arm+'_run_result.json'));a=Path('phase78_deploy_'+arm+'_answers.json').read_bytes();assert r['prompts_sha']==M['prompts_sha']and h(a)==r['answers_sha'];X=json.loads(a);assert len(X)==r['attempted'];C=defaultdict(Counter);V=[]
  for y in Y:C[y['stratum']]['offered']+=1;C['all']['offered']+=1
  for k,v in enumerate(X):
   assert v['index']==k;q=Y[k];p=bytes.fromhex(v['output']);y=bytes.fromhex(q['answer']);exact=p==y and v['status']=='terminated';V.append(exact)
   for s in ('all',q['stratum']):C[s]['attempted']+=1;C[s]['terminated']+=v['status']=='terminated';C[s]['exact']+=exact;C[s]['wrong_terminated']+=v['status']=='terminated'and not exact;C[s]['failure']+=v['status']!='terminated'
  D[arm]={k:dict(v)for k,v in C.items()};A[arm]=V;R[arm]=r;R[arm]['total_seconds_per_exact_answer']=r['total_seconds']/C['all']['exact']if C['all']['exact']else None
 n=min(map(len,A.values()));V=Counter((int(a),int(b))for a,b in zip(A['uniform'][:n],A['barrier'][:n]));O=dict(scope='paired fresh external prompt stream, own actual generated histories, no resets or repairs, descriptive stopped prefixes',meta=M,runs=R,diagnostics=D,common_attempted_prefix=n,paired_exact_counts={f'{a}_{b}':v for (a,b),v in sorted(V.items())});Path('phase78_deploy_result.json').write_text(json.dumps(O,indent=2));print(D,O['paired_exact_counts'])
if __name__=='__main__':main()
