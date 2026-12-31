"""Prior root-authorized single runtime-only attempt; retained for reproducibility, not new execution permission."""
import time
T0=time.perf_counter()
from cmg_factor import NativeDecoder
from cmg_event import EventDecoder
import json
CHILD="from cmg_event import EventDecoder\nimport json,sys,time,resource,hashlib\narm=sys.argv[1]\ncp=bytes.fromhex(\"50504d310402003400434d473101170120040100010101020101\")\nstart=time.perf_counter();raw=sys.stdin.buffer.read();a=time.perf_counter()\nassert len(raw)==262144 and hashlib.sha256(raw).hexdigest()==\"8274ae875bd9e72b0aa7c0a7414b852b7bb2d06bb00305de04100b10da81e8f0\"\nM=EventDecoder(cp if arm==\"cmg\" else cp[:9],fallback=False)\nb=time.perf_counter();M.prefill(raw);c=time.perf_counter()\nassert M.event_stats[\"mode\"]==\"event\" and len(M.raw)==len(raw)\nprefix=M.stats();M.step();d=time.perf_counter()\nprint(json.dumps({\"arm\":arm,\"input_bytes\":len(raw),\"committed_prefix_bytes\":len(raw),\"input_pipe_s\":a-start,\"setup_digest_init_s\":b-a,\"prefill_s\":c-b,\"one_greedy_commit_s\":d-c,\"useful_s\":d-a,\"prefix_stats\":prefix,\"continuation_commits\":1,\"final_stats\":M.stats(),\"peak_rss_kib\":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}),flush=True)\n"
import time,sys,subprocess,resource,hashlib,pathlib
deadline=T0+90
path=pathlib.Path("/workspace/scratch/d8164a286e1c/mobydick_base.raw")
lib=pathlib.Path(__file__).with_name("cmg_event_kernel.so")
assert hashlib.sha256(lib.read_bytes()).hexdigest()=="5ba4bd8b0b70530d0eb45330377a7e7ccf4ae69ce0882c3e191db54b60caab1d"
t=time.perf_counter();raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
assert len(raw)==262144 and digest=="8274ae875bd9e72b0aa7c0a7414b852b7bb2d06bb00305de04100b10da81e8f0"
read_s=time.perf_counter()-t
cp=bytes.fromhex("50504d310402003400434d473101170120040100010101020101")
assert hashlib.sha256(cp).hexdigest()=="bf1c2309234523450670d4178c81f17dab74661ec74a846a985b68e1108b876f"
t=time.perf_counter();A=NativeDecoder(cp,fallback=False);B=EventDecoder(cp,fallback=False)
A.prefill(raw[:30]);B.prefill(raw[:30]);assert B.event_stats["mode"]=="event" and A.vec()==B.vec()
parity_s=time.perf_counter()-t;A.close();B.close();del A,B
arms=[]
for name in ("ppm","cmg"):
 left=deadline-time.perf_counter()
 if left<=0:
  arms.append({"arm":name,"status":"not admitted","committed_prefix_bytes":0});break
 t=time.perf_counter()
 try:
  p=subprocess.run([sys.executable,"-B","-c",CHILD,name],input=raw,capture_output=True,timeout=left,check=True)
  r=json.loads(p.stdout);r["status"]="complete";r["process_wall_s"]=time.perf_counter()-t
 except subprocess.TimeoutExpired:
  r={"arm":name,"status":"runtime budget interrupted atomic call; native internal progress unknown","committed_prefix_bytes":0,"attempt_wall_s":time.perf_counter()-t}
 except subprocess.CalledProcessError as ex:
  r={"arm":name,"status":"child refused/failed; no committed output","committed_prefix_bytes":0,"attempt_wall_s":time.perf_counter()-t,"returncode":ex.returncode}
 arms.append(r);print(json.dumps(r),flush=True)
 if r["status"]!="complete":break
print(json.dumps({"scope":"one authorized full old FIT event runtime, no score/quality/new data","sha256":digest,"file_bytes":len(raw),"read_digest_s":read_s,"minimal_exact_parity_prefix_bytes":30,"parity_s":parity_s,"arms":arms,"total_wall_s":time.perf_counter()-T0,"budget_s":90,"parent_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"terminated_children_peak_rss_kib_aggregate_max":resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss}),flush=True)
