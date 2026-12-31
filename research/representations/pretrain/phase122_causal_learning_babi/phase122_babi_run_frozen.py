"""Execute only source-frozen prompt-only run commands, attach provenance."""
from pathlib import Path
import json,hashlib,argparse,time,subprocess,sys,os,resource
def sha(x):return hashlib.sha256(Path(x).read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
 model='phase122_babi_model_freeze.json';m=json.load(open(model));t=json.load(open('phase122_babi_test_meta.json'));assert sha(model)==t['model_freeze_sha']
 for q,h in m['files'].items():assert sha(q)==h,q
 run=m['runs'][a.run];arm=m['models'][run['arm']];q=run['input'];key='prompts' if run['mode']=='fresh' else 'sequential';assert sha(q)==t['files'][key]
 output=Path(run['out']);receipt=Path(str(output)+'.run.json');assert not output.exists() and not receipt.exists()
 env=os.environ.copy()
 for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):env[k]=str(run['threads'])
 if run['arm']=='mnq':env['PYTHONPATH']=str(Path('phase101_torch_runtime').resolve())
 env['PYTHONDONTWRITEBYTECODE']='1'
 def limits():resource.setrlimit(resource.RLIMIT_AS,(run['as_bytes'],run['as_bytes']))
 start=time.monotonic();status='complete';rc=None
 # Internal deadline handles explicit row statuses; outer watchdog admits
 # only declared duration plus one bounded process cleanup grace.
 try:
  with open(str(output)+'.run.log','w') as log:
   rc=subprocess.run([sys.executable,*run['cmd'][1:]],env=env,preexec_fn=limits,stdout=log,stderr=subprocess.STDOUT,timeout=run['seconds']+5).returncode
  if rc!=0:status='process_error'
 except subprocess.TimeoutExpired:status='watchdog_timeout'
 if not output.exists():output.touch()
 # If killed mid-line, keep only complete JSONL records; missing counted wrong.
 if status!='complete':
  b=output.read_bytes()
  if b and not b.endswith(b'\n'):output.write_bytes(b[:b.rfind(b'\n')+1])
 out={'model_freeze_sha':sha(model),'cp_sha':sha(arm['cp']),'input_sha':sha(q),'prediction_sha':sha(output),'run':run,'status':status,'returncode':rc,'wall_seconds':time.monotonic()-start}
 receipt.write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
