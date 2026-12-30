import raw_mixture_grammar_protocol as proto, raw_orbit_pointer as orb, raw_mixture_grammar as mixed
import time,math,base64,json,hashlib,gzip,numpy as np
from record_fold_deploy import pack
t=time.perf_counter()
G=proto.groups('train',3,65400);docs=[e.raw for pair in G for e in pair];seps=orb.selectmask(docs);print("train",len(docs),sum(map(len,docs)),seps,flush=True)
bg,lib,diag=mixed.compile_library(docs,seps);print("library",diag,time.perf_counter()-t,flush=True)
w,j,res=mixed.select(lib,4)
comp=[(int(k),lib[z][0]) for z,k in w.items()]
singleton=[(4,lib[j][0])]
cp=pack(bg,b'');wire=mixed.modelcode(w,lib)
x=b'RM1'+bytes([4])+len(wire).to_bytes(2,'big')+wire+cp
singlewire=mixed.modelcode({j:4},lib);xb=b'RM1'+bytes([4])+len(singlewire).to_bytes(2,'big')+singlewire+cp
actual=mixed.mixture_gain(w,lib,4)
print("done",json.dumps(dict(data_bytes=sum(map(len,docs)),docs=len(docs),seps=seps,diag=diag,res=res,components=[(k,z.hex()) for k,z in comp],singleton=singleton[0][1].hex(),gain_train=actual,single_gain=mixed.mixture_gain({j:4},lib,4),elapsed=time.perf_counter()-t,checkpoint=base64.b64encode(x).decode(),single_cp=base64.b64encode(xb).decode(),cp_bytes=len(x),sha=hashlib.sha256(x).hexdigest())),flush=True)
