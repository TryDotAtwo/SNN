"""Strict official bAbI v1.2 raw serializer/evaluator.
No file/body read until caller explicitly supplies paths/streams.
Task index/supporting IDs are NEVER learner input.
"""
from dataclasses import dataclass
from collections import defaultdict,Counter
from fractions import Fraction as F
from itertools import groupby
from pathlib import Path
from copy import copy
from time import perf_counter
import re

@dataclass(frozen=True)
class Frame:
    prompt:bytes;answer:bytes
    @property
    def raw(self):return self.prompt+self.answer
@dataclass(frozen=True)
class Turn:
    raw:bytes;answer:bytes|None=None
@dataclass(frozen=True)
class Story:
    task:int;ordinal:int;frames:tuple;turns:tuple
    @property
    def raw(self):return b''.join(t.raw+(t.answer or b'')for t in self.turns)
    @property
    def nbytes(self):return sum(len(t.raw)+len(t.answer or b'')for t in self.turns)
def stories(lines,task):
    """Official numeric line IDs delimit original story only. QA lines
    use first two text fields; supporting IDs are discarded unread.
    Previous QA turns (including gold) are NOT context facts."""
    facts=[];frames=[];turns=[];ordinal=-1;last=0
    def finish():
        return Story(task,ordinal,tuple(frames),tuple(turns))
    for line0 in lines:
        line=bytes(line0).rstrip(b'\r\n')
        if not line:continue
        i,sep,text=line.partition(b' ')
        if not sep or not i.isdigit()or not text:raise ValueError("official raw line format")
        n=int(i)
        if n==1:
            if ordinal>=0:yield finish()
            ordinal+=1;facts=[];frames=[];turns=[];last=0
        if ordinal<0 or n!=last+1:raise ValueError("official story numbering")
        last=n
        P=text.split(b'\t',2)
        if len(P)==1:facts.append(text+b'\n');turns.append(Turn(text+b'\n'))
        elif len(P)==3 and P[0] and P[1]:
            frames.append(Frame(b''.join(facts)+P[0]+b'\t',P[1]+b'\n'));turns.append(Turn(P[0]+b'\t',P[1]+b'\n'))
        else:raise ValueError("official QA record framing")
    if ordinal>=0:yield finish()
def paths(source,split):
    """Call only after explicit authorization for that split/directory.
    Expected all20 filenames; caller selects actual official en root."""
    if split not in ('train','test'):raise ValueError("split")
    R={}
    for p in Path(source).iterdir():
        m=re.fullmatch(r'qa([0-9]+)_.+_'+split+r'\.txt',p.name)
        if m:
            i=int(m.group(1))
            if i in R:raise ValueError("duplicate task file")
            R[i]=p
    if set(R)!=set(range(1,21)):raise ValueError("all20 official files required")
    return R
def interleave(streams,byte_cap=None,story_cap=None):
    """Deterministic numeric task round-robin, whole original story
    groups; if next would breach declared resource prefix, stop globally.
    No task/outcome selection. Stream iterators are owned by caller."""
    Q={t:iter(x)for t,x in streams.items()};n=b=0
    while Q:
        for t in sorted(tuple(Q)):
            try:S=next(Q[t])
            except StopIteration:del Q[t];continue
            if S.task!=t:raise ValueError("task identity")
            z=S.nbytes
            if byte_cap is not None and b+z>byte_cap or story_cap is not None and n>=story_cap:return
            b+=z;n+=1;yield S
def manifest(stream):
    R=defaultdict(Counter);n=b=h=0
    for S in stream:
        R[S.task]['stories']+=1;R[S.task]['questions']+=len(S.frames);R[S.task]['raw_bytes']+=S.nbytes;n+=len(S.frames);b+=S.nbytes
        h=max(h,max((len(F.answer)for F in S.frames),default=0))
    return dict(tasks={i:dict(R[i])for i in range(1,21)},questions=n,raw_bytes=b,fit_answer_horizon=h)
def fit_frames(stream):
    """External stage ordinal used only for prior-support accounting;
    learner receives raw bytes, NOT task/answer boundary fields."""
    for stage,S in enumerate(stream):yield stage,S.raw

