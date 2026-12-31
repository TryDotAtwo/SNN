"""Usage: python fork_episodes_bench.py fork_attention_results.json SOURCE TRAIN.raw EVAL.raw
Raw files must match prior finite-actions protocol; compare SHAs to archived training/results JSON.
"""
import sys,json,hashlib,base64
from pathlib import Path
from pretrain_architecture_finite_actions_codec_20261231 import Model
from pretrain_architecture_fork_episodes_20261231 import fit,score
from pretrain_architecture_fork_episodes_codec_20261231 import ForkLM
from pretrain_architecture_fork_episodes_checks_20261231 import replay,controls
def main():
    args=sys.argv[1:];result,n,train_path,eval_path=args;w=json.loads(Path(result).read_text());raw=Path(train_path).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==w['raw'][n]['raw_sha']
    model=Model(base64.b64decode(w['base_fwa1'][n]));fitd,ledger=fit(model.f,model.e,raw)
    held=Path(eval_path).read_bytes();out={}
    for k,(gain,cp,rows,key) in fitd.items():
        a=score(model.f,model.e,held,cp);b=replay(model,cp,held,4096);assert abs(a['nats']-b['nll'])<1e-5
        out[k]=dict(wire=cp.hex(),priced_gain=gain,score=a,online=b)
    print(json.dumps(dict(ledger=ledger,eval_sha=hashlib.sha256(held).hexdigest(),controls=controls(),results=out),indent=2))
if __name__=='__main__':main()
