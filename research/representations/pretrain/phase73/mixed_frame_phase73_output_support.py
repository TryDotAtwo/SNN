"""Conservative transferred numeric output-language and exact finite bank
complete/censor source positions. No evaluator frame IDs or answers supplied.
Used only for safe no-compatible-native marker exclusions, not likelihood.
"""
from mixed_frame_phase73_discover import module_cps
from mixed_frame_phase73_model import *
from time import perf_counter
import json

def numeric_support(raw,M):
 G=M.numeric.G if isinstance(M,Composition)else M.G;allowed=set(G.D)|({G.sign}if G.sign is not None else set())|({G.point}if G.point is not None else set())
 if isinstance(M,Composition)and M.sep is not None:allowed.update(M.sep)
 N=len(raw);A=bytearray(N+1);p=0
 # Every full emitted word ends at double LF; any valid word start must
 # lie in immediately preceding allowed-character run. Overinclusive
 # grammar (not claiming every such substring canonical/renderable).
 while True:
  j=raw.find(b'\n\n',p)
  if j<0:break
  k=j
  while k and raw[k-1]in allowed:k-=1
  if k<j:A[k:j]=b'\x01'*(j-k)
  p=j+1
 # Strict prefix censor: numeric characters, optionally exactly one LF
 # at tape end. Complete delimiter matches handled above.
 j=N-1 if N and raw[-1]==10 else N;k=j
 while k and raw[k-1]in allowed:k-=1
 if k<j:A[k:j]=b'\x01'*(j-k)
 return A

def bank_support(raw,M):
 N=len(raw);A=bytearray(N+1)
 for w in M.A:
  p=0
  while True:
   j=raw.find(w,p)
   if j<0:break
   A[j]=1;p=j+1
  # Actual truncated source suffix may equal any proper nonempty prefix.
  for l in range(1,min(len(w),N+1)):
   if raw.endswith(w[:l]):A[N-l]=1
 return A
if __name__=='__main__':
 t=perf_counter();raw=Path('mixed_frame_phase73_fit.raw').read_bytes();M=tuple(map(read_module,module_cps()));X=[bank_support(raw,m)if isinstance(m,NL)else numeric_support(raw,m)for m in M];U=bytearray(len(raw)+1)
 for x in X:
  for i,v in enumerate(x):U[i]|=v
 S=set()
 for m in M:
  if isinstance(m,NL):S.update(w[0]for w in m.A)
  else:G=m.numeric.G if isinstance(m,Composition)else m.G;S.update(G.D);S.update([G.sign]if G.sign is not None else[])
 O=dict(scope='source observed raw output-language support upper, no frame oracle; conservative numeric and exact finite bank',raw_bytes=len(raw),first_byte_union=sum(x in S for x in raw),module_support=[sum(x)for x in X],union_support=sum(U),seconds=perf_counter()-t);Path('mixed_frame_phase73_output_support.json').write_text(json.dumps(O,indent=2));print(O,flush=True)
