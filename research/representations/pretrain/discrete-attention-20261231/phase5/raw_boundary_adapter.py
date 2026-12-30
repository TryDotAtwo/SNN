"""Instrument one pre-existing normalized causal byte predictor with an independently trained
boundary-type law. This does not require the base predictor to be a WB/segment model.
Both predictors must evolve using only observed bytes, with frozen update programs.
"""
import math
class BoundaryAdapter:
    """base: .prefix(raw), .distribution(state)[0:256], .advance(state,byte), .continuation(state,bytes);
    marks: fitted raw_marked_orbit.Scorer. Delimiter family is the frozen, train-acquired one."""
    def __init__(self,base,marks):
        self.base=base;self.m=marks;self.D=tuple(marks.word.bg.markers);self.Dset=frozenset(self.D)
    def prefix(self,x):return self.base.prefix(x),self.m.prefix(x)
    def advance(self,s,x):return self.base.advance(s[0],x),self.m.advance(s[1],x)
    def _m(self,s):
        h,c,cur,w=s;return self.m.law(h,w,cur)
    def distribution(self,s):
        p=list(self.base.distribution(s[0]));z=math.fsum(p[d] for d in self.D)
        r=self._m(s[1])
        for d in self.D:p[d]=z*r[d]
        return p
    def continuation(self,s,ts):
        # Reference direct cross-model replay avoids divide-by-zero if some individual base
        # markers (but not the full delimiter group) are impossible. No gold labels used.
        out=0.
        for x in ts:
            p=self.distribution(s)[x]
            if not p:return -math.inf
            out+=math.log(p);s=self.advance(s,x)
        return out

def split_word_marker(engine,prompt,word,marker,delimiters):
    """Fully observable from ANY causal byte LM. Word excludes delimiter. Compare only
    the same candidate spelling and same fixed, nonempty one-byte delimiter alphabet.
    """
    state=engine.prefix(prompt);log_w=engine.continuation(state,word)
    for x in word:state=engine.advance(state,x)
    dist=engine.distribution(state);tau=math.fsum(dist[d] for d in delimiters)
    if marker not in delimiters or len(set(delimiters))!=len(delimiters):raise ValueError('delimiter protocol')
    if log_w==-math.inf or not tau:return dict(log_word_any_marker=-math.inf,marker_log_conditional=None,log_exact=-math.inf)
    log_word=log_w+math.log(tau)
    md=math.log(dist[marker]/tau) if dist[marker] else -math.inf
    return dict(log_word_any_marker=log_word,marker_log_conditional=md,log_exact=log_word+md)
