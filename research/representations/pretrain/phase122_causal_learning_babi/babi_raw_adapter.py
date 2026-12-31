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
from stack_condition_core import Refused
from memory_read_birth import fast_log_lo,fast_log_hi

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

def prefill(R,prompt):
    for y in prompt:
        if not R.step(y):raise Refused("zero prompt support")
    return R
def greedy(R,horizon,alphabet):
    if type(horizon)!=int or horizon<1:raise ValueError("frozen generation horizon")
    out=[]
    for _ in range(horizon):
        p=R.law()
        if len(p)!=len(alphabet)or sum(p)!=1:raise ValueError("proper exact next law")
        y=max(zip(alphabet,p),key=lambda z:(z[1],-z[0]))[0]
        if not R.step(y):raise RuntimeError("selected law zero")
        out.append(y)
        if y==10:return bytes(out),True
    return bytes(out),False
def evaluate_fresh(stream,reader_factory,horizon,log_precision):
    """Primary official-style independent facts-only prompt. Reuse
    actual facts prefix state, clone only current question; never
    previous QA, gold label or target length. All clone cost charged."""
    R=defaultdict(Counter);N=defaultdict(lambda:[F(0),F(0)]);t0=perf_counter()
    for S in stream:
        z=R[S.task];z['stories']+=1;z['questions']+=len(S.frames);base=None;done=0;t=perf_counter()
        try:
            base=reader_factory()
            for u in S.turns:
                if u.answer is None:
                    prefill(base,u.raw);z['fact_bytes']+=len(u.raw);continue
                done+=1;z['attempted']+=1
                r=copy(base);prefill(r,u.raw);z['query_bytes']+=len(u.raw)
                g=copy(r);ans,closed=greedy(g,horizon,g.S.B.alphabet);z['generated_bytes']+=len(ans);z['closed']+=int(closed);z['correct']+=int(closed and ans==u.answer)
                if hasattr(g,'wire_state'):z['max_named_three_state_payload']=max(z['max_named_three_state_payload'],len(base.wire_state())+len(r.wire_state())+g.peak_payload)
                del g
                p=F(1)
                for y in u.answer:p*=r.step(y) # AFTER actual free prediction
                if hasattr(r,'wire_state'):z['max_named_three_state_payload']=max(z['max_named_three_state_payload'],len(base.wire_state())+r.peak_payload)
                if not p:z['infinite_nll']+=1
                else:N[S.task][0]+=fast_log_lo(1/p,log_precision);N[S.task][1]+=fast_log_hi(1/p,log_precision);z['gold_scored']+=1
                del r
        except Refused:z['resource_refusal']+=1;z['aborted_story']+=1
        finally:
            z['unattempted']+=len(S.frames)-done;z['seconds']+=perf_counter()-t
            if base is not None and hasattr(base,'W'):
                for k,v in base.W.report().items():z['work_'+k]+=v
    out={i:dict(R[i],nll_lower=str(N[i][0]),nll_upper=str(N[i][1]))for i in range(1,21)}
    acc=[F(out[i].get('correct',0),out[i]['questions'])for i in range(1,21)if out[i].get('questions',0)]
    return dict(mode='fresh',tasks=out,macro_accuracy=str(sum(acc,F(0))/len(acc))if len(acc)==20 else None,failed_tasks=sum(x<F(95,100)for x in acc),tasks_covered=len(acc),seconds=perf_counter()-t0,horizon=horizon)

def evaluate(stream,reader_factory,horizon,log_precision,mode='fresh'):
    """Actual continuous story protocol. Current free answer before
    any current gold access to model; teacher-forced updates old state
    with actual answer after prediction, free mode uses generated only.
    Fresh official-style comparator separately available above.
    """
    if mode=='fresh':return evaluate_fresh(stream,reader_factory,horizon,log_precision)
    if mode not in ('teacher_forced','free_sequential'):raise ValueError("test protocol")
    R=defaultdict(Counter);N=defaultdict(lambda:[F(0),F(0)]);t0=perf_counter()
    for S in stream:
        z=R[S.task];z['stories']+=1;z['questions']+=len(S.frames);r=None;done=0;t=perf_counter()
        try:
            r=reader_factory()
            for u in S.turns:
                prefill(r,u.raw);z['input_bytes']+=len(u.raw)
                if u.answer is None:continue
                z['attempted']+=1;done+=1
                g=copy(r);ans,closed=greedy(g,horizon,g.S.B.alphabet)
                z['generated_bytes']+=len(ans);z['closed']+=int(closed);z['correct']+=int(closed and ans==u.answer)
                if hasattr(g,'wire_state'):z['max_named_two_state_payload']=max(z['max_named_two_state_payload'],len(r.wire_state())+g.peak_payload)
                # Gold query score separate AFTER free answer, never
                # used to choose it. Teacher mode now observes gold;
                # free mode uses only g for actual future context.
                q=r if mode=='teacher_forced' else copy(r);p=F(1)
                for y in u.answer:p*=q.step(y)
                if not p:z['infinite_nll']+=1
                else:N[S.task][0]+=fast_log_lo(1/p,log_precision);N[S.task][1]+=fast_log_hi(1/p,log_precision);z['gold_scored']+=1
                if mode=='free_sequential':
                    if not closed:z['aborted_story']+=1;break
                    r=g
                del g,q
        except Refused:z['resource_refusal']+=1;z['aborted_story']+=1
        finally:
            z['unattempted']+=len(S.frames)-done;z['seconds']+=perf_counter()-t
            if r is not None and hasattr(r,'W'):
                for k,v in r.W.report().items():z['work_'+k]+=v
    out={i:dict(R[i],nll_lower=str(N[i][0]),nll_upper=str(N[i][1]))for i in range(1,21)}
    acc=[F(out[i].get('correct',0),out[i]['questions'])for i in range(1,21)if out[i].get('questions',0)]
    return dict(mode=mode,tasks=out,macro_accuracy=str(sum(acc,F(0))/len(acc))if len(acc)==20 else None,failed_tasks=sum(x<F(95,100)for x in acc),tasks_covered=len(acc),seconds=perf_counter()-t0,horizon=horizon)
