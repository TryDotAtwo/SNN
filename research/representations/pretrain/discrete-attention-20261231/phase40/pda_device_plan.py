"""Compile real frozen PDA CP into explicit immutable exact integer ABI."""
from pathlib import Path
import sys,struct,json,hashlib
import numpy as np
from predictive_dfa_deploy import Decoder
cp=Path(sys.argv[1]).read_bytes();H=int(sys.argv[3]);D=Decoder(cp);a=D.ac;K=D.K-1;M=len(a['oq']);S=len(D.f);w=2 if K<=65536 else 4;assert H>0
cw=2 if H<2**16 else 4 if H<2**32 else 8 if H<2**64 else 0
fast=cw>0 and all(max(0,e)<64 and max(0,-e)<64 and (1<<max(0,e))+H*(1<<max(0,-e))<2**64 for e in D.e)
if not fast:raise ValueError('host exact fallback required before launch')
out=b'PDP1'+struct.pack('<IIIIIIQ',K,M,S,a['root'],w,cw,H)+a['go'].astype('<u2'if w==2 else '<u4').tobytes()+a['out'].astype('<u4').tobytes()+b''.join(bytes(q)for q in a['oq'])+bytes(a['bos'])+b''.join(bytes(f)for f in D.f)+np.array(D.e,dtype='<i2').tobytes();Path(sys.argv[2]).write_bytes(out)
print(json.dumps(dict(cp_sha=hashlib.sha256(cp).hexdigest(),plan_sha=hashlib.sha256(out).hexdigest(),plan_bytes=len(out),context_states=D.K,controller_states=S,output_classes=M+1,horizon=H,counter_width=cw,dense_count_bytes=(K+1)*S*257*cw,fast_exact_u64=fast)))
