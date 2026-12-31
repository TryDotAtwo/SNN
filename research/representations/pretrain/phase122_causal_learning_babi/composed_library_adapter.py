"""KCP1 source branch/terminal adapter for joint paid library certificates.

Separates actual mandatory per-program record fields, shared relation
definitions, and one-time KCP wrapper. Does NOT use standalone full
program fee as a per-branch charge (would double-count reusable code).
Unresolved prefix represents arbitrary many descendant programs through
one optimistic super-arm; when split, terminal and children replace it.
No actual source execution here.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
import json,hashlib
from causal_composed_reader import Model,Program,relcode
from causal_keyed_writer import emit,match
from reward_transducer_search import uv,blob
from morphology_raw_prequential import log_ticks
from joint_program_library import Branch,Problem

@dataclass(frozen=True)
class Prefix:
    key:object
    reader:int
    path:tuple # actual KCP Index colors
    vector:tuple # exact (query id,value tuple), incl mismatch availability
    terminal:bool=False  # fixed path, no descendant
    rate:F|None=None     # actual fixed rate offer, if provided

@dataclass(frozen=True)
class Candidate:
    program:Program
    rows:tuple # all actual source available (qid,match bool)
    def __post_init__(self):
        if len({i for i,m in self.rows})!=len(self.rows):raise ValueError('unique source onset per pure program')

class Adapter:
    def __init__(self,F0):
        self.F=F0;self.S=F0.S;self.I=F0.I;self.M=F0.M;self.old=self.M.old;self.fixed={r for p in self.M.programs for r in p.path};self.header=('KCP1 wrapper',)
        # If incumbent has no KCP program, actual wrapper tag + embedded
        # old CP length field + minimum relation/program count fields.
        self.header_fee=0 if self.M.programs else 8*(4+len(uv(len(self.M.wire())))+2)
        self.oldsize=len(self.M.wire());self.weights={i:F(u,1<<self.S.bits)for i,u in enumerate(F0.upper)}
    def def_fee(self,r):return F(0)if r in self.fixed else F(8*len(blob(relcode(r,self.old))))
    def record_fee(self,reader,path,rate=None):
        n=len(path);u=2 if rate is None else len(uv(rate.numerator))+len(uv(rate.denominator))
        return F(8*(len(blob(reader.wire()))+len(uv(n))+n+u))
    def support(self,p):
        A=[]
        for i,v in p.vector:
            q=self.S.Q[i];hit=match(emit(v),q.residual)
            if p.terminal:
                if hit:A.append(i)
            else:
                D=self.I.dist[i]
                if hit or D is None or v in D:A.append(i)
        return tuple(A)
    def branch_problem(self,prefixes):
        """All branches must cover the current unresolved grammar frontier
        (or finite subset scope). Actual library with multiple descendants
        in one prefix pays >=one branch record plus common definitions."""
        D={self.header:F(self.header_fee)};B=[]
        for p in prefixes:
            path=tuple(self.I.R[x]for x in p.path);R=self.S.R[p.reader]
            for r in path:D[r]=self.def_fee(r)
            key=(R.wire(),tuple(r.key()for r in path))if p.terminal else None
            # Unresolved branches not mutually exclusive: actual multiple
            # descendants can share prefix definitions. Fixed path rate
            # alternatives are exclusive unless actual model merges them.
            group=key if p.terminal else None
            B.append(Branch(p.key,self.support(p),(self.header,)+tuple(dict.fromkeys(path)),self.record_fee(R,path,p.rate),group))
        return Problem(self.weights,D,B)
    def candidate_problem(self,candidates):
        """Finite concrete rates/paths, exact shared mandatory lower."""
        D={self.header:F(self.header_fee)};B=[]
        for i,C in enumerate(candidates):
            p=C.program
            if p.key()in{z.key()for z in self.M.programs}:raise ValueError('existing-key rate edit is a different offered action')
            for r in p.path:D[r]=self.def_fee(r)
            B.append(Branch(i,tuple(z for z,m in C.rows if m),(self.header,)+tuple(dict.fromkeys(p.path)),self.record_fee(p.reader,p.path,p.rate),p.key()))
        return Problem(self.weights,D,B)
    def evaluate(self,candidates,S):
        """Actual full raw+physical code score, shared normalization.
        Source rows must be exact decoded program all-use effects (caller
        validate via Index.validate before binding candidate archive).
        """
        C=[candidates[i]for i in sorted(S)];M=Model(self.old,self.M.programs+tuple(c.program for c in C));D=defaultdict(lambda:[F(0),F(0)])
        for c in C:
            u=c.program.rate
            for z,m in c.rows:
                D[z][1]+=u
                if m:D[z][0]+=u*self.S.Q[z].inverse
        lo=hi=0;p=self.S.bits;B=1<<p
        for z,(n,d)in D.items():
            self.S.C.charge();a,b=log_ticks(1+n/self.F.N[z],p);c,e=log_ticks(1+d/self.F.Z[z],p);lo+=a-e;hi+=b-c
        wire=M.wire();fee=8*(len(wire)-self.oldsize);return F(lo,B)-fee,F(hi,B)-fee
    def check_tariff(self,candidates,P,S):
        M=Model(self.old,self.M.programs+tuple(candidates[i].program for i in sorted(S)));return P.cost(S)<=8*(len(M.wire())-self.oldsize)

class TerminalArchive:
    """Private coordinator source ledger, no raw bodies/gold labels.
    Each material complete path saved before scalar proposal/defer; exact
    program CP/schema wires may contain learned literals and are private
    model artifacts, not public corpus reports. Bind actual raw/base/old
    CP and source query ordering. Avoid repeated broad structure search."""
    def __init__(self,path,source_sha,base,old,query_count):
        self.path=Path(path);self.header=dict(source_sha=source_sha,base_sha=hashlib.sha256(base).hexdigest(),old_sha=hashlib.sha256(old).hexdigest(),query_count=query_count,scope='source-only actual complete program effects; no target bodies or heldout')
        self.path.write_text(json.dumps({'header':self.header})+'\n')
    def add(self,p,rows,upper):
        D=dict(reader=p.reader.wire().hex(),path=[[w.wire().hex()for w in r.writers]for r in p.path],rows=[[int(i),int(bool(m))]for i,m in rows],upper=str(F(upper)))
        with self.path.open('a')as f:f.write(json.dumps(D,separators=(',',':'))+'\n')

