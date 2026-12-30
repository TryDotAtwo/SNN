"""Run bench.cpp as one single-threaded CPU process, using WikiText TRAIN only."""
import sys,subprocess,resource,hashlib,json,os,time,urllib.request,platform
import pyarrow as pa,pyarrow.parquet as pq
rev='b08601e04326c79dfdd32d625aee71d232d685c3'
url=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{rev}/wikitext-2-raw-v1/train-00000-of-00001.parquet'
begin=time.perf_counter()
with urllib.request.urlopen(url,timeout=60) as r: blob=r.read()
raw=''.join(pq.read_table(pa.BufferReader(blob),columns=['text']).column(0).to_pylist()).encode()
whole=hashlib.sha256(raw).hexdigest()
lookup_s=time.perf_counter()-begin
binary=sys.argv[1];can=os.sched_getaffinity(0)
pin=min(can)
def pin_one(): os.sched_setaffinity(0,{pin})
start=time.perf_counter()
p=subprocess.run([binary,'256'],input=raw,capture_output=True,preexec_fn=pin_one)
if p.returncode: raise RuntimeError((p.returncode,p.stdout.decode(),p.stderr.decode()))
rows=[json.loads(s) for s in p.stdout.splitlines()]
with open(binary,'rb') as f: exehash=hashlib.sha256(f.read()).hexdigest()
with open('/proc/cpuinfo') as f: cpumodel=next(x for x in f if x.startswith('model name')).strip()
print(json.dumps(dict(rev=rev,input_hash=whole,input_bytes=len(raw),targets=(len(raw)-1)//256*256,
 timings=rows,child_peak_RSS_KiB=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
 actual_affinity_before=len(can),pinned_cpu=pin,cpu=cpumodel,platform=platform.platform(),has_nvidia_device=os.path.exists('/dev/nvidia0'),
 pyarrow=pa.__version__,compiler=subprocess.check_output(['c++','-dumpfullversion']).decode().strip(),
 binary_sha256=exehash,common_read_and_decode_s=lookup_s,child_wall_all_runs_s=time.perf_counter()-start),indent=2))
