"""Exact behavior-preserving slices of frozen QP1 control checkpoints.
Not a re-fit, no heldout/test access. Same gzip JSON representation, strip
fields irrelevant to each predictor, verify finite TRAIN checks. Complete
native Router/eval_program code ABI dependency explicit.
"""
import gzip,json,sys,hashlib,time
from fractions import Fraction
from collections import defaultdict
from gsm_question_route import Planner,Router,token,lex_values,mode,tree_tuple,canon_ref,eval_program
from gsm_raw_arithmetic import OPS,apply
MODES=('majority','count_simple','bag_literal','order_literal','count_literal',
       'matched_program_donor_literal','program_only','program_or_literal','program_matched_fallback')
def serialize(d):return gzip.compress(json.dumps(d,separators=(',',':'),sort_keys=True).encode(),mtime=0)
def slice_wire(raw,m):
    d=json.loads(gzip.decompress(raw));assert d['format']=='QP1';o={'format':'QPC1','mode':m}
    if m!='program_only':o['majority']=d['majority']
    if m=='majority':return serialize(o)
    if m=='count_simple':o['simple']=d['simple'];return serialize(o)
    program=m.startswith('program')
    matched=m in ('matched_program_donor_literal','program_only','program_matched_fallback')
    count=m in ('count_literal','matched_program_donor_literal') or program
    literal=m not in ('program_only',)
    # Original Router IDF uses total row count and stored DF. Keep all row
    # slots; ineligible donors can have empty token lists for matched-only
    # ranking without changing any eligible dot/norm or weight.
    features=d['features']
    if m=='bag_literal':features=[x for x in features if len(x[0])==1]
    rows=[]
    for _,ts,n,y,p in d['rows']:
        eligible=p>=0
        if m=='bag_literal':ts=sorted(set(ts))
        if matched and not eligible:ts=[]
        row=[ts]
        if count:row.append(n)
        if literal:row.append(y if not matched or eligible else None)
        if program:row.append(p)
        elif matched:row.append(eligible)
        rows.append(row)
    o['features']=features;o['rows']=rows
    if program:o['bank']=d['bank']
    return serialize(o)
class Slice:
    def __init__(self,wire):
        d=json.loads(gzip.decompress(wire));assert d['format']=='QPC1';m=self.m=d['mode']
        self.majority=Fraction(d['majority']) if 'majority' in d else None
        if m=='majority':return
        if m=='count_simple':self.simple=dict(d['simple']);return
        program=m.startswith('program')
        matched=m in ('matched_program_donor_literal','program_only','program_matched_fallback')
        count=m in ('count_literal','matched_program_donor_literal') or program
        literal=m!='program_only'
        self.rows=[];self.eligible=defaultdict(set);self.allcount=defaultdict(set)
        for i,r in enumerate(d['rows']):
            j=0;ts=tuple(bytes.fromhex(x) for x in r[j]);j+=1
            n=r[j] if count else -1;j+=int(count)
            y=r[j] if literal else None;j+=int(literal)
            if program:p=r[j]
            elif matched:p=0 if r[j] else -1
            else:p=-1
            self.rows.append(('',ts,n,y,p))
            self.allcount[n].add(i)
            if p>=0:self.eligible[n].add(i)
        features=[(tuple(bytes.fromhex(x) for x in f),n) for f,n in d['features']]
        self.R=Router(self.rows,features)
        if program:self.bank=[(n,tuple((tree_tuple(sh),tuple(tuple(canon_ref(r) for r in rr) for rr in ls)) for sh,ls in nodes)) for n,nodes in d['bank']]
    def predict(self,q):
        m=self.m
        if m=='majority':return self.majority
        qs=lex_values(q);n=len(qs)
        if m=='count_simple':
            A=self.simple.get(n)
            if A is None:return self.majority
            if A[0]=='const':return Fraction(A[1])
            if A[0]=='copy':return qs[A[1]]
            return apply(OPS[A[1]],qs[A[2]],qs[A[3]])
        ts=token(q);R=self.R
        def lit(ids):return mode([Fraction(self.rows[i][3]) for i in ids]) if ids else self.majority
        if m=='bag_literal':return lit(R.rank(ts,bag=True))
        if m=='order_literal':return lit(R.rank(ts))
        if m=='count_literal':return lit(R.rank(ts,allowed=self.allcount[n]))
        LP=R.rank(ts,allowed=self.eligible[n])
        if m=='matched_program_donor_literal':return lit(LP)
        cache={};ps=[]
        for j in LP:
            i=self.rows[j][4]
            if i not in cache:cache[i]=eval_program(self.bank[i],qs)
            ps.append(cache[i])
        pred=mode(ps)
        if m=='program_only':return pred
        if pred is not None:return pred
        if m=='program_or_literal':return lit(R.rank(ts))
        return lit(LP)
def main():
    raw=open(sys.argv[1],'rb').read()
    assert hashlib.sha256(raw).hexdigest()=='ffbf09fb797c2f956514e821f505344ec6aa25ffcf86b0101e60a2b999fd15d8'
    from gsm_question_route import split
    q=[]
    for l in open(sys.argv[2],'rb'):
        a=json.loads(l);p=a['question'].encode()
        if split(p)!=0:q.append(p)
        if len(q)==8:break
    t=time.perf_counter();M=Planner.unpack(raw);truth=[M.predict(x) for x in q];out={}
    for m in MODES:
        w=slice_wire(raw,m);Q=Slice(w)
        assert all(Q.predict(x)==v[m] for x,v in zip(q,truth)),m
        out[m]={'bytes':len(w),'sha256':hashlib.sha256(w).hexdigest(),'verified_train_queries':len(q)}
        open(sys.argv[3]+'/'+m+'.bin','wb').write(w)
    print(json.dumps({'original_bytes':len(raw),'slices':out,'seconds':time.perf_counter()-t},sort_keys=True))
if __name__=='__main__':main()
