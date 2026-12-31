#!/usr/bin/env python3
"""External-only evaluator for frozen raw byte LMs on natural SymPy doctests.
No AST/target/paths are passed to model.generate(prefix,cap). The teacher-forced
score callback must already be an audited causal raw predictor. All metadata
stay in evaluator. Do not run any heldout model score before CP+protocol freeze.
"""
import math,json,base64,collections,hashlib,time,sys
from sympy_traces import records,syntax,digest,iter_docs,sha
def rawdocs(path):
    with open(path) as f:return [base64.b64decode(x) for x in json.load(f)['docs_base64']]
def mapped_cases(doc):
    txt=doc.decode('utf-8',errors='surrogatepass');out=[]
    for r in records(txt) or []:
        if not r['strict']:continue
        s=r['source'].splitlines();rawprompt=r['prefix'].splitlines()[-len(s):]
        if len(rawprompt)!=len(s):continue
        shown=[];good=True
        for k,ln in enumerate(rawprompt):
            ln=ln.expandtabs().lstrip();mark='>>> ' if k==0 else '... '
            if not ln.startswith(mark):
                if k>0 and ln=='...':shown.append('');continue
                good=False;break
            shown.append(ln[len(mark):])
        if not good or shown!=s:continue
        pre=r['prefix'].encode('utf-8',errors='surrogatepass');tar=r['raw_want'].encode('utf-8',errors='surrogatepass')
        if doc[:len(pre)]!=pre or doc[len(pre):len(pre)+len(tar)]!=tar:continue
        out.append(dict(r,pre=pre,target=tar,singleLF=tar.endswith(b'\n') and tar.count(b'\n')==1))
    return out
class Support:
    def __init__(self,train):
        self.train=train;self.source=set();self.wants=set();self.shape=set();self.ops=set();self.atomic=set();self.edges=set()
        # Identifies structure only in the heldout evaluator, no model inputs.
        # Use original preflight strict references to preserve declared support.
        for d in train:
            t=d.decode('utf-8',errors='surrogatepass')
            for r in records(t) or []:
                if not r['strict']:continue
                self.source.add(r['source']);self.wants.add(r['want'])
                if s:=r['syntax']:
                    self.shape.add(s['shape']);self.edges.update(s['edges']);self.ops.update(s['ops'])
                    if s['depth']==1 and len(s['ops'])==1:self.atomic.update(s['ops'])
        self.linecap=max(1,max((len(x)+1 for d in train for x in d.split(b'\n')),default=1))
    def strata(self,r):
        a=['all_strict']
        if r['singleLF']:a.append('strict_single_LF')
        if r['source'] not in self.source:a.append('source_unseen')
        s=r['syntax']
        if not s or s['depth']<2:return a
        a.append('nested_expr')
        if not set(s['ops'])<=self.atomic:return a
        a.append('nested_all_atomic')
        if not set(s['edges'])-self.edges:return a
        if s['shape'] in self.shape or r['source'] in self.source:return a
        a.append('novel_nested_shape_source')
        if r['want'] in self.wants or r['raw_want'] in r['prefix']:return a
        a.append('novel_target_and_raw_prefix')
        if not r['singleLF']:return a
        a.append('novel_single_LF')
        tar=r['want'].strip().encode('utf-8',errors='surrogatepass')
        if tar and tar not in r['pre'] and not any(tar in d for d in self.train):
            a.append('strict_noncopy_composition')
        return a
def evaluate(train,dev,score,generate,*,greedy_all_single_line=True):
    """score(doc)->sequence per-byte natural log conditional masses; audited causal
    replay required. generate(prefix,cap)->raw bytes until first LF or cap; model
    sees only prefix and shared TRAIN-derived cap, never target length, alternatives,
    AST or offsets. If greedy_all_single_line=False, score all raw and references
    but generation restricted prospectively to finest noncopy-composition stratum.
    """
    S=Support(train);tot=collections.defaultdict(collections.Counter);doccells=collections.defaultdict(set);t=time.perf_counter()
    L=0.;N=0;invalid=0
    for i,d in enumerate(dev):
        lp=list(score(d))
        if len(lp)!=len(d) or not all(math.isfinite(x) and x<=1e-9 for x in lp):raise ValueError('bad causal raw log mass')
        L+=math.fsum(lp);N+=len(d)
        for r in mapped_cases(d):
            z=S.strata(r);start=len(r['pre']);end=start+len(r['target']);s=math.fsum(lp[start:end])
            pred=None
            if r['singleLF'] and (greedy_all_single_line or 'strict_noncopy_composition' in z):
                pred=generate(r['pre'],S.linecap)
                if not isinstance(pred,bytes) or len(pred)>S.linecap or b'\n' in pred[:-1]:raise ValueError('invalid generation stopping protocol')
            for k in z:
                c=tot[k];c['n']+=1;c['answer_bytes']+=len(r['target']);c['answer_nats']-=s;c['sum_true_string_probability']+=math.exp(s);doccells[k].add(i)
                if pred is not None:c['generated']+=1;c['complete_exact']+=pred==r['target'];c['LF_stopped']+=pred.endswith(b'\n')
    return dict(train_digest=digest(train),eval_digest=digest(dev),train_docs=len(train),eval_docs=len(dev),full_raw_bytes=N,full_raw_bpb=-L/(N*math.log(2)),greedy_global_train_line_cap=S.linecap,greedy_all_single_line=greedy_all_single_line,
        strata={k:{**c,'docs':len(doccells[k]),'answer_bpb':c['answer_nats']/(c['answer_bytes']*math.log(2)),'mean_true_string_prob':c['sum_true_string_probability']/c['n']} for k,c in sorted(tot.items())},wall_s=time.perf_counter()-t)
def sealed_docs(archive,train,diagnostic):
    """Read ONLY after all checkpoints and evaluator hash have frozen. Exclude exact
    full-document overlaps with fit/diagnostic; other overlaps remain reported in strata."""
    seen={sha(d) for d in train+diagnostic};out=[]
    for side,path,line,b,rr,stat in iter_docs(archive,'py','sealed'):
        z=sha(b)
        if z in seen:continue
        seen.add(z);out.append(b)
    return out
