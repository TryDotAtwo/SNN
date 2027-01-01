"""Actual complete reversible input-map verification and new graph geometry.
Map selected on input-only exact code, answer group upper separate.
"""
from pathlib import Path
from raw_lexical_odds import read_frames
from raw_typed_core import CoreBank,InputTape
from raw_typed_grammar import Grammar,Scheme
from raw_typed_answer import Model,build_trace
from predictive_state_operations import Work,Refused
from collections import Counter
import sys,json,time,resource
I,Y=read_frames(sys.argv[1],sys.argv[2]);X=tuple((r['source'],r['query'],a)for r,a in zip(I,Y));fields=tuple((a,b)for a,b,y in X);G=Grammar.read(Path(sys.argv[3]).read_bytes());M=CoreBank.body(Path(sys.argv[4]).read_bytes());W=Work(sys.maxsize,2000000,60);t=time.perf_counter();T=InputTape(G,fields,W,2000000);_,z,c,r=T.whole(M,W,2000000,True,True);Q=json.load(open('phase176_core_streaming.json'));assert z+len(M.wire())==Q['paid_input_bytes'] and (c,r)==(Q['links'],Q['copies']);n=max(len(a)+len(b)for a,b,y in X);S=Scheme(G,3,3*n+1,n,0,M);bits=(len(X)*128).bit_length()+1;U,A,report=build_trace(X,S,W,bits,2000000);D={}
for e in U.calls:
 k=(e.signature,e.op,e.args);D[k]=D[k]+e.moments if k in D else e.moments
u=sum(e.upper(None,bits)for e in D.values())/(1<<bits);R=dict(scope='actual TRAIN full reversible input map verification; source graph free bound separate',map_bytes=len(M.wire()),verified=True,paid_input_bytes=z+len(M.wire()),identity_input_bytes=Q['identity_copy_bytes'],input_gain_bytes=Q['identity_copy_bytes']-z-len(M.wire()),links=c,copies=r,new_connected_trace=report,new_terminal_groups=len(D),new_raw_upper=u,seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase178_core_verify.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
