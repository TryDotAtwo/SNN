"""Deterministic physical compile of frozen CGM CP into native greedy ABI."""
import sys,struct,time,json,hashlib
from pathlib import Path
import numpy as np
import shared_decode as C
if __name__=='__main__':
 t=time.perf_counter();cp=Path(sys.argv[1]).read_bytes();assert cp[:4]==b'IAC1';n,=struct.unpack_from('<I',cp,4);b=cp[8:8+n];r,g=C.parse(b);a,st=C.compile_ac(r,g);K=len(a['go']);M=len(a['oq']);w=2 if K<=65536 else 4
 Q=[bytes(x)for x in a['oq']]+[bytes(a['bos'])];order=[]
 for q in Q:
    B=C.numerators(q);order.append(bytes(sorted(range(256),key=lambda y:(-B[y],y))))
 data=b'BCM1'+struct.pack('<I',len(b))+b+struct.pack('<IIIB',K,M,a['root'],w)+a['go'].astype('<u2'if w==2 else '<u4').tobytes()+a['out'].astype('<u4').tobytes()+b''.join(Q)+b''.join(order)
 Path(sys.argv[2]).write_bytes(data);print(json.dumps(dict(bytes=len(data),base_cp_bytes=len(b),K=K+1,M=M,transition_width=w,compile_sec=time.perf_counter()-t,abi_sha=hashlib.sha256(data).hexdigest(),base_sha=hashlib.sha256(b).hexdigest(),scope='raw compiled table plus rank order and exact embedded base byte equality')))
