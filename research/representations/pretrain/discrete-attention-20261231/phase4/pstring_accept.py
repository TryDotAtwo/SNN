"""Post-hoc diagnostic for unassisted sampling from a frozen proper raw predictor.
Only already-opened synthetic development; final untouched. Prefix-free terminating
strings: exact single-draw acceptance probabilities via causal chain rule, no Monte Carlo.
IMPORTS: pstring.py, factorfit.py. No need to regenerate training data or refit.
"""
import hashlib,itertools,json,math,sys,time
from fractions import Fraction as F
import pstring as p
import factorfit as z
class Raw:
    def __init__(self,cp):
        self.T={p.unt(k):(s,dict(cs)) for k,s,cs in cp['rows']};self.B=z.WB(cp['b']);self.k=cp['k'];self.d=cp['d']
    def probs(self,prefix,symbols):
        key,ws,u,_=next(itertools.islice(p.scans(prefix+b'\x00'),len(prefix),None))
        S,weights=self.T.get(key,(1,{}));v={};m=0
        for j,c in weights.items():
            w=ws[j]
            if len(u)<len(w) and w.startswith(u):
                b=w[len(u)];v[b]=v.get(b,0)+c;m+=c
        past=((256,256)+tuple(prefix[-2:]))[-2:];r,n,_=self.B.rows[()]
        qs={}
        for x in symbols:
            q=F(2*r.get(x,0)+1,2*n+256)
            for s in (past[1:],past):
                h=self.B.rows.get(s)
                if h:
                    rr,nn,d=h;q=(rr.get(x,0)+d*q)/(nn+d)
            qs[x]=(1-F(self.k*m,self.d*S))*q+F(self.k*v.get(x,0),self.d*S)
        return qs

def finite_language_masses(next_probs,prompt,options):
    """Finite prefix-free language; sum is unconditioned success under the original decoder,
    not after constraining its choices to the verifier. Maps nodes as well as accepted leaves.
    No oracle symbols are emitted or injected into the *model context* until advancing a
    hypothetical verification branch. Complexity O(number of trie nodes × cost of next step).
    """
    children={};leaves=set()
    for s in options:
        if s in leaves:raise ValueError('duplicate answer')
        cur=b''
        for b in s:
            if cur in leaves:raise ValueError('answers must form a prefix code or use an EOS')
            children.setdefault(cur,set()).add(b);cur+=bytes([b])
        if s in children:raise ValueError('answers must form a prefix code or use an EOS')
        leaves.add(s)
    mass={b'':F(1)}
    for node in sorted(children,key=len):
        qs=next_probs(prompt+node,children[node])
        if qs.keys()!=children[node] or any(v<0 for v in qs.values()) or sum(qs.values())>1:raise ValueError('not part of a probability vector')
        for b,z in qs.items():mass[node+bytes([b])]=mass[node]*z
    return {s:mass[s] for s in leaves},mass

def main(path):
    st=time.perf_counter();b=open(path,'rb').read();cp=json.loads(b);C=Raw(cp);B=Raw(dict(cp,k=0,rows=[]));res={}
    for n in [2,4]:
        qs=z.groups('development',n,65536);figures={}
        for name,M in [('Pword',C),('WB',B)]:
            sums=[[] for i in range(11)];den=0
            for q in qs:
                for e in q:
                    opts,tr=finite_language_masses(M.probs,e.p,e.aa);hit=opts[e.y];valid=sum(opts.values());cls=hit/valid;stem=tr[e.y[:-1]]
                    stems={a[:-1] for a in e.aa}
                    assert all(a.endswith(b'\n') for a in e.aa) and len({len(i) for i in stems})==1
                    umass=sum(tr[a] for a in stems);end=valid/umass
                    assert hit<=valid<=umass<=1 and umass*end*cls==hit
                    # All identity computations on actual event masses use rationals.
                    assert 0<hit<=valid<=1 and 0<hit<=stem<=1 and valid*cls==hit
                    for box,y in zip(sums,[hit, valid, cls, stem, -math.log2(float(hit)), -math.log2(float(valid)), -math.log2(float(cls)),umass,end,-math.log2(float(umass)),-math.log2(float(end))]):box.append(y)
                    den+=1
            agg=[float(sum(r)/den) if isinstance(r[0],F) else math.fsum(r)/den for r in sums]
            figures[name]=dict(prompts=den,single_sample_exact_answer=agg[0],single_sample_either_legal_answer=agg[1],average_conditional_probability_if_full_string_constrained_per_prompt=agg[2],single_sample_correct_identifier_prefix=agg[3],truth_given_valid_over_uniform_prompt_then_sample=agg[0]/agg[1],mean_true_answer_bits=agg[4],mean_legal_set_bits=agg[5],mean_choice_bits=agg[6],single_sample_either_legal_stem=agg[7],mean_full_legal_given_legal_stem_per_prompt=agg[8],mean_legal_stem_bits=agg[9],mean_legal_termination_given_legal_stem_bits=agg[10])
        res[n]=figures
    print(json.dumps(dict(posthoc_used_dev=True,unassisted_sampling_semantics='exact target incl LF before anything else; temperature one/no truncation, no verifier masking',source_sha256=hashlib.sha256(b).hexdigest(),development=res,wall_seconds=time.perf_counter()-st,final_opened=False),indent=2))
if __name__=='__main__':main(sys.argv[1])