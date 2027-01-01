"""Contextual shared local-symbol input law and proper answer controls.
Tag explicitly distinguishes local next-symbol mixture from field mixture.
Actual decoded components identical to measured JML1 and verified answers.
"""
from pathlib import Path
from role_capture_ppm import Adaptive
from phase165_joint_raw_grammar import blob,readblob
from raw_lexical_odds import put,get
from phase182_joint_role import joint as role_joint,read as read_role
from phase193_structural_control_reprice import wire as direct_wire,read as read_direct
from phase187_local_gate import wire as local_wire
import json

def read_jml(z):
 assert z[:4]==b'JML1';P,i=readblob(z,4);g,i=readblob(z,i);a,i=get(z,i);b,i=get(z,i);assert i==len(z);M=Adaptive.read(g);assert local_wire(P,g,__import__('fractions').Fraction(a,b))==z;return P,(a,b),M

def read_local(z):
 tag=z[:4]
 if tag==b'JXL3':
  P,gate,M,A=read_role(b'JXR1'+z[4:]);return local_wire(P,M.initial_wire(),__import__('fractions').Fraction(*gate)),A
 if tag==b'JDL1':
  b,S,k,n,R,B=read_direct(b'JXD2'+z[4:]);P,gate,M,A=read_role(b);return local_wire(P,M.initial_wire(),__import__('fractions').Fraction(*gate)),(S,k,n,R,B)
 raise ValueError('actual local joint mode')

if __name__=='__main__':
 z=Path('phase192_structured_local_local.private.bin').read_bytes();P,g,M=read_jml(z);_,_,_,B=read_role(Path('phase182_joint_role_baseline.private.bin').read_bytes());_,_,_,A=read_role(Path('phase182_joint_role.private.bin').read_bytes());_,S,k,n,R,_=read_direct(Path('phase193_structural_direct.private.bin').read_bytes());assert M.G.wire()==S.G.wire()==A.scheme.G.wire();b=role_joint(P,g,M,B);base=b'JXL3'+b[4:];r=role_joint(P,g,M,A);active=b'JXL3'+r[4:];d=direct_wire(b,S,k,n,R,B.answers);control=b'JDL1'+d[4:];assert all(read_local(x)[0]==z for x in (base,active,control));assert read_local(active)[1].wire()==A.wire();payload=read_local(control)[1];assert payload[0].wire()==S.wire()and payload[1:4]==(k,n,R)
 q=json.load(open('phase192_structured_local.json'))['local_fit'];ig=q['best_paid'];ib=q['best_bytes'];old=json.load(open('phase175_row_reprice.json'));oldD=json.load(open('phase193_structural_direct.json'));rawR=[998.7960052490234-old['NLL'][1],998.9107131958008-old['NLL'][0]];rawD=oldD['raw_gain_bits'];p0=b'JXP1'+blob(P)+blob(B.wire());out=dict(scope='exact same independently measured proper local input and fixed answer laws, complete shared contextual CP; source only, no new runtime score',input_initial_bytes=ib,baseline_initial_bytes=len(base),RTA_initial_bytes=len(active),direct_initial_bytes=len(control),old_PPM_bare_initial_bytes=len(p0),local_input_paid=ig,answer_RTA_gain=[v-8*(len(active)-len(base))for v in rawR],answer_direct_gain=[v-8*(len(control)-len(base))for v in rawD],combined_RTA_paid=[v+8*(ib-len(P))+rawR[i]-8*(len(active)-len(p0))for i,v in enumerate(ig)],combined_direct_paid=[v+8*(ib-len(P))+rawD[i]-8*(len(control)-len(p0))for i,v in enumerate(ig)],answer_hits=620);Path('phase194_local_joint_baseline.private.bin').write_bytes(base);Path('phase194_local_joint_rta.private.bin').write_bytes(active);Path('phase194_local_joint_direct.private.bin').write_bytes(control);Path('phase194_local_joint.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
