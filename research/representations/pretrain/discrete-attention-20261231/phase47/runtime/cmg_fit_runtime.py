# Restore as cmg_fit_runtime.py beside cmg_factor.py and dependencies.
# This runner is retained for reproducibility, not authorization to reopen old data.
CHILD="from cmg_factor import NativeDecoder\nimport json\nimport sys,time,resource,struct\ncp=bytes.fromhex(\"50504d310402003400434d473101170120040100010101020101\")\narm=sys.argv[1]\nt=time.perf_counter();M=NativeDecoder(cp if arm==\"cmg\" else cp[:9],fallback=False)\ndef report(x):\n print(json.dumps(x),flush=True)\nreport({\"init_s\":time.perf_counter()-t,\"rss_kib\":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})\nstream=sys.stdin.buffer\nwhile True:\n header=stream.readline()\n if not header:break\n n,deadline=header.split();n=int(n);deadline=float(deadline)\n if not n:break\n b=stream.read(n)\n if len(b)!=n:raise RuntimeError(\"short input\")\n t=time.perf_counter();i=0\n for y in b:\n  if time.perf_counter()>=deadline:break\n  M.consume(y);i+=1\n report({\"committed\":i,\"wall_s\":time.perf_counter()-t,\"rss_kib\":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,\"stats\":M.stats()})\n"
"""Old FIT runtime-only approved input, no NLL/quality/test.
One root-authorized read; child streams only consumed chunks.
"""
from cmg_factor import NativeDecoder,Decoder
import json,time,subprocess,sys,hashlib,resource,math
T0=time.perf_counter();deadline=T0+90
path="/workspace/scratch/d8164a286e1c/mobydick_base.raw"
with open(path,"rb") as f:raw=f.read()
assert len(raw)==262144
digest=hashlib.sha256(raw).hexdigest();read_s=time.perf_counter()-T0
cp=bytes.fromhex("50504d310402003400434d473101170120040100010101020101")
assert hashlib.sha256(cp).hexdigest()=="bf1c2309234523450670d4178c81f17dab74661ec74a846a985b68e1108b876f"
# First eligible launch detected causally then shortest complete instruction length.
t=time.perf_counter();R=Decoder(cp);N=NativeDecoder(cp,fallback=False)
stop=None;parity_n=0
for y in raw:
 if time.perf_counter()>=deadline:break
 if stop is None and len(N.raw)>0 and N.raw[-1]==32:stop=parity_n+4
 R.observe(y);N.consume(y);parity_n+=1
 if stop is not None and parity_n==stop:break
if time.perf_counter()<deadline:
 assert N.vec()==R.vec()
 parity="exact equal all256"
else:parity="deadline before vector check"
parity_s=time.perf_counter()-t
N.close();del N,R
setup={}
children={}
def start(arm):
 t=time.perf_counter();p=subprocess.Popen([sys.executable,"-B","-c",CHILD,arm],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
 children[arm]=p
 z=json.loads(p.stdout.readline());z["startup_cycle_s"]=time.perf_counter()-t;setup[arm]=z
def block(arm,b,dl):
 p=children[arm];t=time.perf_counter()
 p.stdin.write(("%d %.17g\n"%(len(b),dl)).encode("ascii"));p.stdin.write(b);p.stdin.flush()
 z=json.loads(p.stdout.readline());z["cycle_s"]=time.perf_counter()-t;return z
H=92;at=0;end=H;blocks=[];rates=[];reason="complete"
try:
 start("cmg");start("ppm")
 while at<len(raw):
  next_end=min(len(raw),end);n=next_end-at;remain=deadline-time.perf_counter()
  if remain<=0:reason="total budget";break
  # Project reserve for the same base-only commit using observed cycle cost;
  # first block reserves no heuristic fixed seconds; native cap still checked.
  prev=blocks[-1] if blocks else None
  if prev:
   forecast=(prev["cmg"]["cycle_s"]+prev["ppm"]["cycle_s"])*n/prev["common_committed"]
   if forecast>remain:reason="next block current-rate forecast exceeds remaining wall";break
   reserve=prev["ppm"]["cycle_s"]*n/prev["common_committed"]
  else:reserve=0
  c=block("cmg",raw[at:next_end],deadline-reserve)
  k=c["committed"]
  if not k:reason="cmg deadline";break
  b=block("ppm",raw[at:at+k],deadline)
  h=min(k,b["committed"]);at+=h
  rec={"requested":n,"common_committed":h,"cumulative_common_bytes":at,"cmg":c,"ppm":b}
  blocks.append(rec)
  if h!=k or h!=n:
   reason="partial deadline/refusal";break
  rate=(c["cycle_s"]+b["cycle_s"])/h;rates.append(rate)
  remaining=len(raw)-at;now=deadline-time.perf_counter()
  if len(rates)>=2 and remaining*min(rates[-2:])>now:
   reason="two completed incremental windows; faster observed paired rate projects beyond remaining wall";break
  if at==len(raw):break
  end*=2
finally:
 for p in children.values():
  try:p.stdin.close()
  except Exception:pass
 for p in children.values():p.wait()
total=time.perf_counter()-T0
print(json.dumps({"scope":"old FIT input-only, runtime not quality", "sha256":digest,"file_bytes":len(raw),"read_digest_s":read_s,"parity_prefix_bytes":parity_n,"parity":parity,"parity_s":parity_s,"setup":setup,"blocks":blocks,"completed_common_prefix_bytes":at,"stop_reason":reason,"total_wall_s":total,"parent_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"budget_s":90}))
