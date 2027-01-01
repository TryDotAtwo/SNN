"""Causal prefix-free span provider using an existing paid raw delimiter grammar.
A span ends at the earliest completed delimiter (the owner's longest/first
rule at that instant) or explicit STOP. Its encoded word includes that final
event. No classification of current, incomplete spelling is visible before
commit. All completed-span identities are opaque bytes, not semantic labels.
"""
from dataclasses import dataclass

STOP=256

@dataclass(frozen=True)
class Event:
    phase:int
    previous:object
    body:bytes
    final:int
    delimiter:int
    template:object
    arguments:tuple
    reset:bool
    @property
    def word(self):return self.body,self.final,self.delimiter

class Provider:
    def __init__(self,G,reset):
        self.G=G;self.reset=reset;self.fields=0;self.previous=None;self.buf=bytearray();self.D=tuple(tuple((i+1,G.tok.words[k])for i,k in enumerate(A))for A in (G.source_delims,G.query_delims))
        if any(not w for D in self.D for _,w in D):raise ValueError('nonempty delimiter')
    @property
    def phase(self):return self.fields&1
    def context(self):return self.phase,self.previous
    def push(self,y):
        if type(y)is not int or not 0<=y<=STOP:raise ValueError('actual causal byte/STOP')
        phase=self.phase
        if y==STOP:i=0;n=0
        else:
            self.buf.append(y);matches=[(i,w)for i,w in self.D[phase]if self.buf.endswith(w)]
            if not matches:return None
            i,w=min(matches,key=lambda q:(-len(q[1]),q[0]));n=len(w)
        body=bytes(self.buf[:-n]if n else self.buf);t,a=self.G.parse(body);a=tuple(a)
        if y==STOP:self.fields+=1
        reset=bool(y==STOP and self.reset and self.fields%self.reset==0)
        E=Event(phase,self.previous,body,y==STOP,i,t,a,reset);self.buf.clear();self.previous=None if reset else (phase,i,t)
        return E
    def render(self,e):
        if e.final:
            if e.delimiter:raise ValueError('STOP is exclusive')
            return (*e.body,STOP)
        return (*e.body,*dict(self.D[e.phase])[e.delimiter])

# Fixed-phase completed words are prefix-free over raw extended alphabet.
# At a span boundary, choose an old-reserve branch or a normalized finite
# distribution over actual earlier valid span words from the same phase.
# At any internal byte prefix score each possible next byte by posterior
# old-prefix mass plus summed surviving word tickets; after cutoff update
# the same old shadow once and commit actual span to all adaptive tables.
# No need to infer a target parse during generation. The complete target
# factor relative to old equals (1-lambda)+lambda*h/(n*B), with exact old
# complete-span mass B and earlier hit/total tickets h,n. Empty row falls
# back to old; old reserve required. No new latent graph claim here.
