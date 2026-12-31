from program_limits import *
from symbolic_vm import compare
from time import perf_counter
import json
t=perf_counter()
M=compile_minsky((("inc",0,1),("dec",0,2,1),("halt",)))
Z=compile_minsky((("inc",0,0),))
assert M.law((b"aaa",b"")).mass(b"\x01","stop")==1
assert M.law((b"",b"")).mass(b"\x00","stop")==1
for n in (0,1,3):assert Z.law((bytes(n),bytes(n))).mass(b"\x00","stop")==1
assert compare(M,0,constant_zero(),0)["status"]=="unavailable"
S=compile_cnf(((1,-2),(2,)),2);U=compile_cnf(((1,),(-1,)),1)
q=compare(S,0,constant_zero(1),0,route="gram");r=compare(U,0,constant_zero(1),0,route="gram")
assert q["status"]=="different"and r["status"]=="equivalent"
print(json.dumps(dict(minsky_halting_cp=len(M.pack()),minsky_nonhalt_cp=len(Z.pack()),cnf_sat_cp=len(S.pack()),cnf_unsat_cp=len(U.pack()),sat_witness=q["inputs"][0].hex(),unsat_profiles=r["checked"],seconds=perf_counter()-t)))
