"""Canonical complete direct structural control, shared grammar once.
Charges actual independent Scheme structural header that was omitted in
earlier finite proposal code. Same candidate score and constant tariff
increment for every offered split; independent full source replay.
"""
from pathlib import Path
from raw_typed_grammar import Scheme
from raw_typed_core import CoreBank
from raw_typed_answer import compact_answer_read,compact_answer_wire
from phase182_joint_role import read as read_role
from phase165_joint_raw_grammar import blob,readblob
from raw_lexical_odds import get,put,read_frames
from causal_native_package import Reader,finish
from phase190_structural_direct import features
from predictive_state_operations import Work,ticks
import sys,json,time,resource

def schema(S):return bytes((S.mode|(S.value_mode<<2)|(int(bool(S.core_map))<<3),))+put(S.max_nodes)+put(S.max_scope)+(blob(S.core_map.wire())if S.core_map else b'')
def wire(base,S,k,n,R,A):return b'JXD2'+base[4:]+schema(S)+blob(k)+put(n)+b''.join(blob(compact_answer_wire(r,len(A)))for r in R)
def read(z):
 assert z[:4]==b'JXD2';p,i=readblob(z,4);a,i=get(z,i);b,i=get(z,i);assert z[i]==0;i+=1
 g,i=readblob(z,i);q,i=readblob(z,i);c,i=readblob(z,i);w,i=readblob(z,i);base=b'JXR1'+z[4:i];P0,gate,M,B=read_role(base);assert p==P0 and gate==(a,b);f=z[i];i+=1;assert f<16;n,i=get(z,i);k,i=get(z,i);core=None
 if f&8:c,i=readblob(z,i);core=CoreBank.body(c)
 S=Scheme(M.G,f&3,n,k,(f>>2)&1,core);key,i=readblob(z,i);threshold,i=get(z,i);R=[]
 for _ in range(2):
  w,i=readblob(z,i);C=Reader(w);r=compact_answer_read(C,len(B.answers));finish(C,compact_answer_wire(r,len(B.answers)));R.append(r)
 assert i==len(z) and wire(base,S,key,threshold,R,B.answers)==z;return base,S,key,threshold,tuple(R),B

if __name__=='__main__':
 base=Path('phase182_joint_role_baseline.private.bin').read_bytes();_,_,_,old=read_role(Path('phase182_joint_role.private.bin').read_bytes());S=old.scheme;z=Path('phase190_structural_direct.private.bin').read_bytes();A=old.answers;v=z[len(base):];k,i=readblob(v,0);n,i=get(v,i);R=[]
 for _ in range(2):w,i=readblob(v,i);C=Reader(w);r=compact_answer_read(C,len(A));finish(C,compact_answer_wire(r,len(A)));R.append(r)
 assert i==len(v);x=wire(base,S,k,n,R,A);base2,S2,k2,n2,R2,B=read(x);assert base2==base and k2==k and n2==n and R2==tuple(R);I,Y=read_frames('prontoqa_train_inputs.jsonl','prontoqa_train_answers.jsonl');bits=(len(I)*128).bit_length()+1;scale=1<<bits;W=Work(sys.maxsize,2000000,30);a=b=hit=0;t=time.perf_counter()
 for v,y in zip(I,Y):
  q=R[int(features(S2,v['source'],v['query'],W).get(k,0)>n)];l,h=ticks(q.prob(A,y)/B.default.prob(A,y),bits);a+=l;b+=h;hit+=q.map(A)==y
 fee=8*(len(x)-len(base))*scale;raw=[a/scale,b/scale];gain=[(a-fee)/scale,(b-fee)/scale];oldg=json.load(open('phase175_row_reprice.json'))['paid_gain_same_input'];out=dict(scope='actual complete direct structural split CP with explicit shared grammar structural header, independent source replay; no TEST',old_underpriced_bytes=len(z),schema_bytes=len(schema(S)),full_bytes=len(x),baseline_bytes=len(base),hits=hit,raw_gain_bits=raw,paid_gain_same_input=gain,paid_gain_over_learned_RTA=[gain[0]-oldg[1],gain[1]-oldg[0]],strictly_beats_RTA=gain[0]>oldg[1],seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase193_structural_direct.private.bin').write_bytes(x);Path('phase193_structural_direct.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
