"""One fabricated complete-vector timing, actual existing learned checkpoint; excludes training/data.
Both arms include the constrained invocation construction/shape lookup and current model-vector query.
No attempt to estimate general throughput from this machine or synthetic history."""
import hashlib,time
from invocation_deploy import Invocation
from mention_index import Mentions
from mention_vector import model_vector
def check():
 f='invocation_adjacent.bin';b=open(f,'rb').read();m=Invocation(b);p=b'20 moonlights; then 30 moonlights; repeated 20; '+m.trigger;x=b'20'
 t=time.perf_counter();src=m.source(p);old=[src(x+bytes([c])) for c in range(256)];tot=src(x);old_t=time.perf_counter()-t
 s=time.perf_counter();a=bytearray();I=Mentions(a,24,255)
 for c in p:a.append(c);I.observe(c)
 tot2,stop,v,L=model_vector(m,I,I.cut(),x,buffer_bytes=24);new_t=time.perf_counter()-s
 assert v==old and tot==tot2 and stop==tot-sum(old)
 return dict(synthesized_document_bytes=len(p),wire_sha=hashlib.sha256(b).hexdigest(),model_shape_count=len(m.shapes),
             exact_extension_vector=True,positive_extension_count=sum(x>0 for x in v),prefix_positive=tot>0,wire_load_time_excluded=True,
             golden_257_calls_cpu_wall=old_t,joint_including_input_index_cpu_wall=new_t,optional_packed_checkpoints=len(I.buf),ledger=L)
if __name__=='__main__':print(check())
