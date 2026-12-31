"""Read only already frozen native wire. Validate its general structural sufficient condition and measure the standalone certified raw interface on same shifted prefixes, no WB computation."""
import time,json
from pretrain_pushdown_joint_depth import dataset
from pretrain_pushdown_deploy import inverse_language_certificate,greedy_only
def run(w):
 tr,gen,D,actual,turn,stop=dataset(seed='untagged-pushdown-confirm-2',roles=6);c=inverse_language_certificate(w)
 assert c and dict(c['pushes'])==dict(actual) and c['terminal']==stop
 pairs=gen(2*D);ds=[(h,y) for pair in pairs for h,y in pair];correct=0;inp=outb=0
 t=time.perf_counter()
 for h,y in ds:
  x,complete=greedy_only(w,h,stop,len(h)+1);assert complete;correct+=x==y;inp+=len(h);outb+=len(x)
 elapsed=time.perf_counter()-t
 return dict(derived_certificate=c,raw_case_count=len(ds),correct=correct,input_bytes=inp,output_bytes=outb,cpu_wall_s=elapsed,per_answer_us=elapsed*1e6/len(ds),scope='cold in-memory native Head parsed for each prefixed answer; excludes generating fixture, interpreter startup, CP file I/O. GPU not used.')
if __name__=='__main__':
 import pathlib,sys
 cp=json.loads(pathlib.Path(sys.argv[1]).read_text());print(json.dumps(run(bytes.fromhex(cp['fit']['wires']['stack']))))
