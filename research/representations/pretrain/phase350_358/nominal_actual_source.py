"""Actual owner causal completed-span event stream for nominal models.
Raw source stays private. Type signatures and route order derived from
physical existing grammar, not source alignments or expected answer.
Old LDJ direct joint target probability from verified directed source chart.
"""
from pathlib import Path
from fractions import Fraction as F
from dataclasses import dataclass
import hashlib,json,struct,time
from causal_native_package import u,blob,Reader as Code,finish
from causal_completed_span import Provider,STOP
from phase333_shared_atom_span import valid_cut
from global_ppm_suffix import Model as RSG
from phase194_joint_local import read_jml
from shared_template_span_reader import Model as STM
from local_donor_joint_reader import Model as LDJ
from nominal_binding_language import Model as NBI
from nominal_unique_binding import Model as NDU
from nominal_positive_training import Event,Outer
from phase330_completed_span_panel import mul,dy
from phase315_content_source import read

@dataclass(frozen=True)
class Schema:
    pre:tuple
    post:tuple # (prior signature,current signature), distinct role IDs
    @classmethod
    def from_grammar(cls,G):
        S=tuple(sorted({tuple(t.namespaces)for t in G.templates if t.namespaces}));
        if any(type(x)is not int or x<0 for A in S for x in A):raise ValueError('actual typed capture namespace IDs')
        P=((),)+S;return cls(P,(((),()),)+tuple((X,Y)for X in P for Y in S))
    @property
    def types(self):return tuple(X+Y for X,Y in self.post)
    def route(self,signature):return self.pre.index(signature)
    def postid(self,x,y):return self.post.index((x,y))if y else 0

# Canonical opaque stopped word identity; prefix decoder uses extended
# raw sequence, not this compact comparison representation.
def word(value,stop):return bytes((bool(stop),))+value
def render_word(w):
    if not w or w[0]>1:raise ValueError('actual stopped raw word identity')
    return (*w[1:],STOP)if w[0]else tuple(w[1:])

class ProviderOwner:
    def __init__(self,old,*,expected,source,ledger,deadline):
        self.old=LDJ.read(old);self.base=STM.read(self.old.old);self.A=read_jml(RSG.read(self.base.old).jml)[2];self.P=Provider(self.A.G,2);self.S=Schema.from_grammar(self.A.G);self.last=();self.slast=();self.N=expected;self.source=source;self.ledger=ledger;self.deadline=deadline;self.cache={};self.good=0
    def renderer(self,route,op,keys):
        if op!=0 or not isinstance(keys,tuple):raise ValueError('actual paid finite template renderer ID')
        # Current phase & frozen prior-field counts only. All eligible
        # typed template paths, not selected post parse; raw keys are
        # already bound public anchors from earlier source events.
        if keys in self.cache:return self.cache[keys]
        signature=tuple(k for k,w in keys);values=tuple(w for k,w in keys);p=self.A.next_field;T,K=self.A.rows[p];D=self.P.D[p];res=[]
        for i,t in enumerate(self.A.G.templates):
            if tuple(t.namespaces)!=signature:continue
            body=t.anchors[0]+b''.join(w+a for w,a in zip(values,t.anchors[1:]))
            for d,n in enumerate(K):
                if n and T[i] and valid_cut(D,body,d):res.append((word(body+(dict(D)[d]if d else b''),not d),T[i]*n))
        q=tuple(res);self.cache[keys]=q;return q
    def allowed(self,route,w):
        # Only actually valid completed earliest-delimiter/STOP words.
        if not w or w[0]>1:return False
        D=self.P.D[self.A.next_field];b=w[1:]
        if w[0]:return valid_cut(D,b,0)
        return any(b.endswith(d)and valid_cut(D,b[:-len(d)],i)for i,d in D)
    def events(self,Y,I,V):
        n=0;field=bytearray();stop=0
        for j,(y,) in enumerate(struct.iter_unpack('<H',Y)):
            if j%1024==0 and time.monotonic()>self.deadline:raise TimeoutError('actual nominal source deadline')
            if y!=STOP:field.append(y)
            z=self.P.push(y)
            if z is None:continue
            assert self.A.next_field==z.phase
            ml,el,mh,eh=V[n];oldmass=(dy(ml,el),min(F(1),dy(mh,eh)));assert 0<oldmass[0]<=oldmass[1]<=1
            sig=tuple(self.A.G.templates[z.template].namespaces);vals=z.arguments;route=self.S.route(self.slast);post=self.S.postid(self.slast,sig);W=word(z.body+(dict(self.P.D[z.phase])[z.delimiter]if z.delimiter else b''),z.final);assert self.allowed(route,W)
            yield Event(route,self.last,W,oldmass,post,self.last+vals if sig else (),z.reset)
            # Actual update occurs only AFTER owner scoring of this event.
            if sig:self.last=vals;self.slast=sig
            if z.final:self.A.update(bytes(field),z.phase);field.clear();self.cache.clear();stop+=1
            if z.reset:self.last=();self.slast=()
            n+=1
        if n!=self.N or self.P.buf or self.P.fields!=stop:raise ValueError('actual complete chronological source')
        self.good=n

def acquire(sec):
    J=json.loads(Path('phase314_global_target_ledger.private.json').read_text());B=json.loads(Path('phase349_joint_old_span_rebase.json').read_text());Y=read(J['columns']['y']);chart=Path('phase349_joint_old_span_rebase.private.bin').read_bytes();old=Path('phase346_joint_donor_portable.initial.private.bin').read_bytes();assert B['source_token']==J['binding']['source_jsonl_sha256'] and B['old_rsg_sha256']==J['binding']['old_sha256'] and hashlib.sha256(chart).hexdigest()==B['chart_sha256'] and hashlib.sha256(old).hexdigest()==B['old_cp_sha256'];V=tuple(struct.iter_unpack('<QqQq',chart));assert len(V)==B['spans'];A=ProviderOwner(old,expected=len(V),source=bytes.fromhex(B['source_token']),ledger=bytes.fromhex(B['chart_sha256']),deadline=time.monotonic()+sec);return A,Y,None,V

def encode(old,inner):
    M=STM.read(LDJ.read(old).old);S=Schema.from_grammar(read_jml(RSG.read(M.old).jml)[2].G)
    if tuple(r.types for r in inner.routes)!=S.pre or tuple(p.types for p in inner.posts)!=S.types or any(e.render!=0 for e in inner.emitters):raise ValueError('actual decoded owner route/post/render contract')
    return b'NRP1'+blob(old)+blob(inner.wire())
def decode(w):
    R=Code(w)
    if R.raw(4)!=b'NRP1':raise ValueError('actual nominal provider CP')
    old=R.blob();LDJ.read(old);z=R.blob();M=NDU.read(z)if z.startswith(b'NDU1')else NBI.read(z);finish(R,encode(old,M));return old,M
