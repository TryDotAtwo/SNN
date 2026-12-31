"""Evaluator-only: compare actually generated output after executor exits."""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
import json

def h(z):return sha256(z).hexdigest()
def main():
 M=json.load(open('phase77_deploy_meta.json'));R=json.load(open('phase77_deploy_run_result.json'));g=Path('phase77_deploy_gold.json').read_bytes();a=Path('phase77_deploy_answers.json').read_bytes();assert h(g)==M['gold_sha'] and h(a)==R['answers_sha'];G=json.loads(g);A=json.loads(a);D=defaultdict(Counter)
 for q in G:D[q['stratum']]['offered']+=1;D['all']['offered']+=1
 for k,v in enumerate(A):
  assert v['index']==k;q=G[k];p=bytes.fromhex(v['output']);y=bytes.fromhex(q['answer']);exact=p==y and v['status']=='terminated'
  for s in ('all',q['stratum']):D[s]['attempted']+=1;D[s]['terminated']+=v['status']=='terminated';D[s]['exact']+=exact;D[s]['wrong_terminated']+=v['status']=='terminated'and not exact;D[s]['failure']+=v['status']!='terminated'
 O=dict(scope='actual continuous generated answers, external prompts, no gold repair or reset; new independent numeric sample of same task family; no natural-language/GPU claim',run=R,meta=M,diagnostics={k:dict(v)for k,v in D.items()});Path('phase77_deploy_result.json').write_text(json.dumps(O,indent=2));print(O['diagnostics'])
if __name__=='__main__':main()
