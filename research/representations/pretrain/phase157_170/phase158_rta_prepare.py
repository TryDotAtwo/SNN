"""Raw input-only parser preflight; explicit deadlines, no answer access.
Select measured input-code/work Pareto, no label-tailored delimiters.
"""
import json,base64,sys,time,resource
from pathlib import Path
from raw_typed_grammar import delimiter_profiles,acquire_grammar,Tok
from predictive_state_operations import Work,Refused
I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open(sys.argv[1])))
# Named records administrative cap; hard AS independently set by caller.
records=int(sys.argv[2]);sec=float(sys.argv[3]);t=time.perf_counter();T=Tok()
# Byte identity is universal. No task-specific preprocessing or token names.
W=Work(sys.maxsize,records,sec/3)
R,P=delimiter_profiles(I,T,W,records)
if not R:raise SystemExit('no completed input profiles')
# Earliest actual Pareto code minimum, input criterion only. Persist all
# offers; no claim that excluded parser compromises answer quality.
r=R[0];W=Work(sys.maxsize,records,max(1,sec-(time.perf_counter()-t)))
try:
 A,templates,report=acquire_grammar(I,T,r['source'],r['query'],W,records,int(sys.argv[4]));g,c=A[-1];z=g.wire();Path('phase158_grammar.private.bin').write_bytes(z);out=dict(status='prepared',path=len(A),grammar_bytes=len(z),templates=len(g.templates),input_bytes=c,template_report=report,profile=r,profiles=len(R),profile_complete=P,seconds=time.perf_counter()-t,work=W.n,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
except Refused as e:out=dict(status='deferred',reason=str(e),profile=r,profiles=len(R),profile_complete=P,seconds=time.perf_counter()-t,work=W.n)
Path('phase158_grammar.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
