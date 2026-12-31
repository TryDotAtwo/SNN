"""One prospective PG35 full raw transfer for frozen CMG1, no fitting.
The caller must have parent and independent critic prereg approval before
invoking run(); no alternative source/layer/ticket is available here."""
from causal_macro_factored import strip_free,kernel,score,dyad
from causal_macro_natural import ppmcp,ppm_scalar,unpack,Index,eligible,display
from pathlib import Path
from time import perf_counter
from urllib.request import Request,urlopen
from hashlib import sha256
from expert_dyadic import D
import numpy as np
import resource,json,sys
URL="https://www.gutenberg.org/cache/epub/35/pg35.txt"
EXPECTED=204384
LAST="Thu, 01 Oct 2026 07:41:17 GMT"
BASE=bytes.fromhex("50504d310402003400")
EXT=bytes.fromhex("434d473101170120040100010101020101")
# Verified same compiler actual old-FIT verification peak, only a preflight
# observed resource witness, not a universal RSS bound.
OLD_PEAK_KIB=500856
def available_kib():
 for s in Path("/proc/meminfo").read_text().splitlines():
  if s.startswith("MemAvailable:"):return int(s.split()[1])
 raise RuntimeError("host availability unavailable")
def fetch():
 st=perf_counter()
 req=Request(URL,headers={"Accept-Encoding":"identity","User-Agent":"Scientific reproducibility check (one public-domain full text)"})
 with urlopen(req,timeout=45)as r:
  if r.status!=200 or r.geturl()!=URL:raise RuntimeError("unexpected canonical URL/status")
  if int(r.headers.get("Content-Length","-1"))!=EXPECTED:raise RuntimeError("HEAD length no longer matches")
  if r.headers.get("Last-Modified")!=LAST:raise RuntimeError("HEAD date no longer matches")
  if r.headers.get("Content-Encoding","identity")!="identity":raise RuntimeError("unexpected encoded transfer")
  ct=r.headers.get("Content-Type","")
  if not ct.lower().startswith("text/plain"):raise RuntimeError("not raw text")
  raw=r.read(EXPECTED+1)
  if len(raw)!=EXPECTED:raise RuntimeError("partial or changed body")
 return raw,dict(url=URL,bytes=len(raw),sha256=sha256(raw).hexdigest(),last_modified=LAST,content_type=ct,fetch_seconds=perf_counter()-st)
def run():
 st=perf_counter();order,slots=ppmcp(BASE);o,M,suf,g=unpack(EXT);q,tail=strip_free(o)
 T=EXPECTED;need=T*(len(tail)*M+1)*16+T*(M+1)*16
 avail=available_kib()
 if avail*1024<max(need,OLD_PEAK_KIB*1024):raise MemoryError("no preflight physical allocation")
 if slots<2+(3*order+1)*T:raise RuntimeError("exact no-drop bound")
 raw,meta=fetch()
 t=perf_counter();P,logp,used=ppm_scalar(raw,order,slots);base_sec=perf_counter()-t;base_bits=float(logp.sum())
 t=perf_counter();idx=Index(raw);lo,hi,Klog=kernel(raw,P,tail,M,idx,time_cap=60);compile_sec=perf_counter()-t
 E=np.zeros(len(raw),dtype=np.bool_);E[eligible(raw,suf)]=True
 a,al=score(lo,E,M,q,g,False,time_cap=60);b,bl=score(hi,E,M,q,g,True,time_cap=60);a=dyad(a);b=dyad(b)
 if a>b:raise RuntimeError("non-monotone enclosure")
 price=8*len(EXT);threshold=D(1,price);raw_gain=[display(a),display(b)]
 result=dict(scope="one full prospective independent PG35 file; no fitting or additional arm; exact ratio endpoints, log displays only",
  source=meta,base_wire_hex=BASE.hex(),base_wire_bytes=len(BASE),macro_wire_hex=EXT.hex(),full_wire_hex=(BASE+EXT).hex(),full_wire_bytes=len(BASE+EXT),extension_bytes=len(EXT),
  base_cp_sha256=sha256(BASE).hexdigest(),full_cp_sha256=sha256(BASE+EXT).hexdigest(),base_raw_bits_display=base_bits,
  base_model_plus_stream_bits_display=base_bits+8*len(BASE),
  macro_raw_bits_display=[base_bits-raw_gain[1],base_bits-raw_gain[0]],
  macro_model_plus_stream_bits_display=[base_bits-raw_gain[1]+8*len(BASE+EXT),base_bits-raw_gain[0]+8*len(BASE+EXT)],
  ratio_lower=[str(a.m),a.e],ratio_upper=[str(b.m),b.e],price_bits=price,threshold=[1,price],
  raw_gain_bits_display=raw_gain,paid_gain_bits_display=[v-price for v in raw_gain],
  status="paid_positive"if a>threshold else"paid_rejected"if b<=threshold else"unresolved",
  order=order,PPM_slots=slots,PPM_arena_bytes=slots*12,PPM_used_records=used["reference_records"],PPM_used_packed_bytes=used["reference_records"]*12,PPM_reference=used,PPM_base_seconds=base_sec,
  eligible_count=int(E.sum()),removed_free_prefix=q,tail=repr(tail),tail_kernel=Klog,kernel_total_seconds=compile_sec,lower_work=al,upper_work=bl,dyadic_index_payload_bytes=idx.payload(),
  host_preflight_available_kib=avail,explicit_array_estimate_bytes=need,old_fit_discovery_seconds=215.20877525299875,old_fit_verification_seconds=11.470223896998505,
  total_evaluation_seconds=perf_counter()-st,peak_RSS_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 return result
if __name__=="__main__":print(json.dumps(run(),sort_keys=True))
