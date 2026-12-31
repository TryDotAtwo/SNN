from pathlib import Path
from fractions import Fraction as F
import hashlib,json
from nested_expr_parser import Parser,events
from nested_semantic_heads import table
from learned_joint_encoding import Joint
from learned_joint_shared import SharedJoint
from learned_quantile_shared import Shared
old=Joint.read(Path('learned_joint_phase66.bin').read_bytes());q=Shared.read(Path('learned_quantile_phase67.bin').read_bytes());M=SharedJoint(old.base,old.parser,old.suffix,old.atoms_bank,old.ops,old.ranks,old.shift,old.modes,q,old.gate);cp=M.wire();assert SharedJoint.read(cp).wire()==cp
raw=Path('nested_raw_fit.raw').read_bytes();P=Parser.read(M.parser);E=events(raw,P)
def cv(x):return x if isinstance(x,bytes)else(x.op,tuple(map(cv,x.children)))
Z=[(i,cv(x))for i,x in E];ns,meta=table(raw,Z,M);assert ns==Path('learned_joint_phase66.nsl').read_bytes();j=json.load(open('learned_joint_phase66_score.json'))['best'];B=8*(len(old.wire())-len(cp));assert B>0;v=[F(x)+B for x in j['paid_exact']];Path('learned_joint_phase67.bin').write_bytes(cp);R=dict(scope='same exact source NSL1 table, no previous heldout or raw score repeat; actual shared parameter code fee',old_bytes=len(old.wire()),new_bytes=len(cp),gain_bits=B,paid_exact=list(map(str,v)),paid_gain=list(map(float,v)),raw_table_sha=hashlib.sha256(ns).hexdigest(),**meta);Path('learned_joint_phase67_fit.json').write_text(json.dumps(R,indent=2));print(R)
