"""Input-only Pareto and next-code-ranked structural parser proposals.
No answer data; grammar cap derived externally from physical active floor.
Resource deferrals explicit, no semantic exclusions.
"""
import json,base64,sys,time,resource
from pathlib import Path
from raw_typed_grammar import delimiter_profiles,acquire_grammar,Grammar,Tok
from predictive_state_operations import Work,Refused
I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open(sys.argv[1])))
records=int(sys.argv[2]);sec=float(sys.argv[3]);cap=int(sys.argv[4]);t=time.perf_counter();T=Tok();W=Work(sys.maxsize,records,sec)
R,P=delimiter_profiles(I,T,W,records);out=[];pos=0
for j,r in enumerate(R):
    left=sec-(time.perf_counter()-t)
    if left<=0:break
    # Allocate fair equal share to all as-yet unprocessed source profiles,
    # with no exclusion based on input compression. Spend unused remainder.
    per=left/(len(R)-j)
    # Actual previously measured grammar build 3.8 s including profile, so
    # minimum viable slice is actual complete profile cost / offers count.
    try:
        w=Work(sys.maxsize,records,per);A,templates,z=acquire_grammar(I,T,r['source'],r['query'],w,records,cap)
        path=[]
        for G,b in A:
            if len(G.wire())>cap:continue
            n=pos;pos+=1;Path(f'phase159_grammar_{n}.private.bin').write_bytes(G.wire());path.append(dict(index=n,bytes=len(G.wire()),input_bytes=b,templates=len(G.templates),arity_max=max((len(q.namespaces)for q in G.templates),default=0)))
        out.append(dict(profile_rank=j,path=path,report=z))
    except Refused as e:out.append(dict(profile_rank=j,status='deferred',reason=str(e)))
    if time.perf_counter()-t>=sec:break
M=dict(scope='input-only parser proposals, not exhaustive; source/test answers absent',actual_profiles=len(R),profiles_complete=P,attempted=len(out),prepared=pos,seconds=time.perf_counter()-t,details=out,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase159_grammar_bank.json').write_text(json.dumps(M,indent=2));print(json.dumps({k:v for k,v in M.items()if k!='details'}))
