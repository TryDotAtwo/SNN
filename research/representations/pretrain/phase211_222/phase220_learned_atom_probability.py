"""Actual learned operation finite atom law, source-only queries,
same strongest JML, full physical library/gate price. No answers."""
import json,base64,time,resource,sys,struct
from fractions import Fraction as F
from pathlib import Path
from phase194_joint_local import read_jml
from phase216_shared_binding_code import read_code,blocks
from learned_span_operations import SpanBank
from role_capture_ppm import Packet
from role_capture_prefix import r32
from joint_latent_parse import Limits,Arithmetic,Refused
from learned_atom_probability import AtomAdaptive,ratios
from phase165_joint_raw_grammar import blob,readblob
from raw_lexical_odds import put,get
import phase187_local_gate as gate

def wire(P,G,f):return b'JSA1'+blob(P)+blob(G)+put(f.numerator)+put(f.denominator)
def read(z,G):
 assert z[:4]==b'JSA1';p,i=readblob(z,4);g,i=readblob(z,i);a,i=get(z,i);b,i=get(z,i);assert i==len(z)and 0<a<=b and wire(p,g,F(a,b))==z;return p,SpanBank.read(g,G),F(a,b)

t=time.perf_counter();sec=float(sys.argv[1]);I=tuple((base64.b64decode(r['source'],validate=True),base64.b64decode(r['query'],validate=True))for r in map(json.loads,open('prontoqa_train_inputs.jsonl')));oldcp=Path('phase192_structured_local_local.private.bin').read_bytes();p,g,M=read_jml(oldcp);rho=F(*g);G=M.G;bank=read_code(Path('phase217_shared_binding_bank.private.bin').read_bytes(),G);P=Packet(I,p,Path('phase170_ppm_byte.private.bin').read_bytes(),trusted=True);L=Limits(sys.maxsize,4000000,sec);A=Arithmetic(L,P.prec);R=Path('phase192_structured_local_ratio.private.bin').read_bytes();assert R[:4]==b'RLI1';N=struct.unpack_from('<Q',R,4)[0];assert len(R)==12+32*N and N==P.N+2*len(I);n=sum(len(w)+1 for s,w in I);e=0;done=frames=0;S=AtomAdaptive(bank);B=bytearray(b'RLI1'+struct.pack('<Q',n));reason=None
def dy(m,e):return F(m<<e)if e>=0 else F(m,1<<(-e))
try:
 it=iter(P)
 for s,w in I:
  j,v,PL,PU,length=next(it);assert j==0 and v==s;e+=len(v)+1
  j,v,PL,PU,length=next(it);assert j==1 and v==w;a,b=P.lengths[j];old_h=F(a,a+b);contexts,_=blocks(G,s)
  X,O=ratios(A,S,s,w,contexts,tuple(zip(PL,PU)),old_h)
  for lo,hi in X:
   al,bl,ah,bh=struct.unpack_from('<QqQq',R,12+32*e);Q=A.add(A.number(1-rho),A.mul(A.number(rho),A.bound(dy(al,bl),dy(ah,bh))));l,h=A.div((lo,hi),Q);B.extend(struct.pack('<QqQq',*r32(F(l),F(h))));e+=1;done+=1
  S.update(s,w,O);frames+=1
except (Refused,MemoryError,RecursionError)as err:reason=str(err)
P.close();out=dict(scope='actual TRAIN query-only proper finite learned source operation atom law vs strongest local JML, no answers/TEST',frames=frames,expected_frames=len(I),events=done,expected_events=n,complete=done==n and frames==len(I)and e==N,reason=reason,ledger_seconds=time.perf_counter()-t,initial_operation_bank_bytes=len(bank.wire()))
if out['complete']:
 path='phase220_atom_ratio.private.bin';Path(path).write_bytes(B);del B;gate.wire=wire;z,cp=gate.fit(path,oldcp,bank.wire(),float(sys.argv[2]));out['fit']=z
 if z.get('paid_winner'):
  q,b,a=read(cp,G);assert q==oldcp and b.wire()==bank.wire();Path('phase220_learned_atom_query.private.bin').write_bytes(cp)
out['seconds']=time.perf_counter()-t;out['peak_RSS_KiB']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;Path('phase220_learned_atom_probability.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
