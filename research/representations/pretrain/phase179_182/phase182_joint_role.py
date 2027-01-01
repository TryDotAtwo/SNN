"""Canonical contextual joint role-input + typed-answer encoding.
Same exact learned role input marginal in both controls. Shared G once;
input-only CoreBank/policy preserved separately from answer-side graph.
"""
from pathlib import Path
from raw_typed_grammar import Grammar
from raw_typed_answer import Model,Bare
from raw_typed_core import CoreBank
from role_capture_ppm import Adaptive
from phase165_joint_raw_grammar import blob,readblob
from phase171_joint_answer_train import gwire,gread,read_joint
from raw_lexical_odds import put,get
import json,sys

def read_jmr(z):
 if z[:4]!=b'JMR1':raise ValueError('actual JMR1 input CP')
 p,i=readblob(z,4);g,i=readblob(z,i);a,i=get(z,i);b,i=get(z,i);assert i==len(z);M=Adaptive.read(g);assert M.initial_wire()==g;return p,(a,b),M

def joint(P,gate,M,A):
 G=M.G;z=b'JXR1'+blob(P)+put(gate[0])+put(gate[1]);q=A.wire()
 if isinstance(A,Bare):z+=b'\0'+blob(gwire(G))+blob(q)
 else:
  assert A.scheme.G.wire()==G.wire();z+=b'\1'+blob(q)
 return z+blob(M.core.wire())+blob(M.body())

def read(z):
 if z[:4]!=b'JXR1':raise ValueError('actual role joint CP')
 p,i=readblob(z,4);a,i=get(z,i);b,i=get(z,i);t=z[i];i+=1
 if t==0:g,i=readblob(z,i);G=gread(g);q,i=readblob(z,i);A=Model.read(q);assert isinstance(A,Bare)
 elif t==1:q,i=readblob(z,i);A=Model.read(q);G=A.scheme.G
 else:raise ValueError('actual joint tag')
 c,i=readblob(z,i);w,i=readblob(z,i);M=Adaptive.read_body(G,CoreBank.body(c),w);assert i==len(z)and joint(p,(a,b),M,A)==z;return p,(a,b),M,A

if __name__=='__main__':
 P,gate,M=read_jmr(Path('phase181_role_capture.private.bin').read_bytes());_,_,G,A=read_joint(Path('phase175_row_reprice.private.bin').read_bytes());_,_,G0,B=read_joint(Path('phase171_joint_answer.private.bin').read_bytes());assert G.wire()==M.G.wire()==G0.wire();base=joint(P,gate,M,B);z=joint(P,gate,M,A);p,g,X,Y=read(z);assert p==P and g==gate and X.initial_wire()==M.initial_wire()and Y.wire()==A.wire();p,g,X,Y=read(base);assert X.initial_wire()==M.initial_wire()and Y.wire()==B.wire();old=json.load(open('phase175_row_reprice.json'));baseR=json.load(open('phase171_joint_answer.json'));raw=[baseR['baseline_NLL'][0]-old['NLL'][1],baseR['baseline_NLL'][1]-old['NLL'][0]];gain=[v-8*(len(z)-len(base))for v in raw];r=json.load(open('phase181_role_capture.json'));ig=r['fit']['best']['paid'];ib=r['fit']['best']['bytes'];p0=b'JXP1'+blob(P)+blob(B.wire());total=[v+8*(ib-len(P))+raw[i]-8*(len(z)-len(p0))for i,v in enumerate(ig)];R=dict(scope='exact same role-input law and independently validated fixed answer CP, shared grammar once; source only, no new score',baseline_joint_bytes=len(base),answer_joint_bytes=len(z),input_only_bytes=ib,PPM_bare_joint_bytes=len(p0),answer_hits=old['hits'],answer_NLL=old['NLL'],answer_paid_gain_same_input=gain,combined_paid_gain_vs_PPM_bare=total);Path('phase182_joint_role_baseline.private.bin').write_bytes(base);Path('phase182_joint_role.private.bin').write_bytes(z);Path('phase182_joint_role.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
