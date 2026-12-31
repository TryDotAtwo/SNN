"""External-only GSM8K evaluator. No model input features or training labels.
Official pinned data not fetched here. Test is consumed only after frozen checkpoint,
same renderer, inference and evaluation policy. Never eval/exec source expressions.
"""
import collections, hashlib, json, re, sys
from fractions import Fraction as F
REV='3101c7d5072418e28b9008a6636bde82a006892c'
TAG_PATTERN=re.compile(rb'<<([^<>\r\n]*)>>')
OFFICIAL_ANS=re.compile(rb'#### (\-?[0-9\.\,]+)')
DEC=re.compile(rb'(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)')
NUM_RAW=re.compile(rb'[-+]?(?:[0-9][0-9,]*(?:\.[0-9]*)?|\.[0-9]+)(?:/[-+]?(?:[0-9][0-9,]*(?:\.[0-9]*)?|\.[0-9]+))?')
def remove_grouping(s):
    # Official calculator strips commas; stricter semantic verifier accepts
    # only conventional grouped integer parts, independently of model.
    def clean(m):
        x=m.group()
        if b',' in x and not re.fullmatch(rb'[0-9]{1,3}(?:,[0-9]{3})+',x):
            raise ValueError('invalid grouping')
        return x.replace(b',',b'')
    # A comma in the fractional part never has conventional grouping.
    if re.search(rb'\.[0-9]*,',s):raise ValueError('grouped fractional part')
    return re.sub(rb'[0-9,]+',clean,s)
def number(s):
    s=remove_grouping(s.strip())
    t=s.split(b'/')
    if len(t)>2:raise ValueError('not one numeric value')
    vals=[]
    for a in t:
        if not re.fullmatch(rb'[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)',a):
            raise ValueError('numeric syntax')
        vals.append(F(a.decode('ascii')))
    return vals[0] if len(vals)==1 else vals[0]/vals[1]
class Expr:
    # Exact +,-,*,/, unary signs, finite decimal literals and parentheses.
    # Intentionally excludes variable names, **,//, calls, arbitrary execution.
    def __init__(self,s):self.s=remove_grouping(s);self.p=0
    def skip(self):
        while self.p<len(self.s) and self.s[self.p] in b' \t':self.p+=1
    def eat(self,cs):
        self.skip()
        if self.p<len(self.s) and self.s[self.p] in cs:
            x=self.s[self.p:self.p+1];self.p+=1;return x
        return b''
    def unary(self):
        if (x:=self.eat(b'+-')):return ('u'+x.decode(),self.unary())
        if self.eat(b'('):
            a=self.sum()
            if not self.eat(b')'):raise ValueError('missing close')
            return a
        self.skip();m=DEC.match(self.s,self.p)
        if not m:raise ValueError('missing operand')
        self.p=m.end();return ('n',F(m.group().decode('ascii')))
    def mul(self):
        a=self.unary()
        while (x:=self.eat(b'*/')):a=(x.decode(),a,self.unary())
        return a
    def sum(self):
        a=self.mul()
        while (x:=self.eat(b'+-')):a=(x.decode(),a,self.mul())
        return a
    def parse(self):
        a=self.sum();self.skip()
        if self.p!=len(self.s):raise ValueError('unexpected expression tail')
        return a
def value(t):
    op=t[0]
    if op=='n':return t[1]
    a=value(t[1])
    if op=='u+':return a
    if op=='u-':return -a
    b=value(t[2])
    if op=='+':return a+b
    if op=='-':return a-b
    if op=='*':return a*b
    if op=='/':return a/b
    raise ValueError('op')
def syntax(t):
    atoms=set();edges=set();leaves=[]
    def walk(t):
        if t[0]=='n':leaves.append(t[1]);return ('num','int' if t[1].denominator==1 else 'rat'),0
        roots=[];depth=0;atoms.add(t[0])
        for i,c in enumerate(t[1:]):
            v,d=walk(c);depth=max(depth,d)
            childtype=('op',c[0]) if c[0]!='n' else v
            edges.add((t[0],i,childtype))
            roots.append(v)
        return (t[0],*roots),depth+1
    sh,d=walk(t)
    return dict(atoms=atoms,interfaces=edges,shape=sh,depth=d,operand_tuple=tuple(leaves))
def raw_digest(rows):
    h=hashlib.sha256()
    for ex in rows:
        for x in (ex['question'],ex['answer']):
            z=x.encode('utf-8');h.update(len(z).to_bytes(8,'little'));h.update(z)
    return h.hexdigest()
def read_jsonl(path):
    with open(path,encoding='utf-8') as f:return [json.loads(l) for l in f if l.strip()]
def official_answer(completion):
    # Exact external scorer shipped in pinned dataset.py.
    m=OFFICIAL_ANS.search(completion)
    return None if m is None else m.group(1).strip().replace(b',',b'')
def complete_final_value(completion,terminated=False):
    # Strict separately reported criterion; no acceptance of a number prefix
    # at an arbitrary generation cap unless actual EOS is generated.
    if not (terminated or completion.endswith(b'\n')):return None
    ls=completion.rstrip().splitlines()
    if not ls:return None
    m=re.fullmatch(rb'####[ \t]+(.+)',ls[-1].strip())
    if not m:return None
    try:return number(m.group(1))
    except (ValueError,ZeroDivisionError,OverflowError):return None
def annotations(ex,renderer=lambda q,a:q+b'\n'+a):
    q=ex['question'].encode('utf-8');answer=ex['answer'].encode('utf-8')
    for m in TAG_PATTERN.finditer(answer):
        body=m.group(1)
        if body.count(b'=')!=1:
            yield {'status':'malformed-equality'};continue
        lhs,rhs=body.split(b'=',1)
        prefix=renderer(q,answer[:m.start(1)+len(lhs)+1])
        target=rhs+b'>>'
        item={'prefix':prefix,'target':target,'lhs':lhs,'rhs':rhs,'status':'verified'}
        try:
            t=Expr(lhs).parse();v=value(t);want=number(rhs)
        except (ValueError,ZeroDivisionError,OverflowError,RecursionError):
            item['status']='outside-exact-grammar';yield item;continue
        item.update(expr=t,value=v,authored_value=want,**syntax(t))
        if v!=want:item['status']='authored-mismatch-or-rounding'
        yield item
def train_index(rows,renderer=lambda q,a:q+b'\n'+a):
    A=set();I=set();S=set();X=set();R=set();V=set();tuples=collections.defaultdict(set);cnt=collections.Counter()
    cap_ans=max((len(x['answer'].encode('utf-8')) for x in rows),default=0)
    cap_ann=0;raw_bytes=[]
    for ex in rows:
        raw_bytes.append(renderer(ex['question'].encode('utf-8'),ex['answer'].encode('utf-8')))
        aa=ex['answer'].encode('utf-8');cnt['raw_open_markers']+=aa.count(b'<<');cnt['raw_close_markers']+=aa.count(b'>>');cnt['paired_marker_spans']+=sum(1 for _ in TAG_PATTERN.finditer(aa))
        for r in annotations(ex,renderer):
            cnt[r['status']]+=1
            if 'target' in r:cap_ann=max(cap_ann,len(r['target']))
            if r['status']!='verified':continue
            A.update(r['atoms']);I.update(r['interfaces']);S.add(r['shape']);X.add(r['expr']);R.add(r['rhs']);V.add(r['value'])
            tuples[r['shape']].add(r['operand_tuple'])
    return dict(atoms=A,interfaces=I,shapes=S,expressions=X,rhs=R,values=V,tuples=tuples,
                statuses=dict(cnt),answer_byte_cap=cap_ans,annotation_byte_cap=cap_ann,
                raw=b'\0'.join(raw_bytes),digest=raw_digest(rows))
def stratum(r,T):
    if r['status']!='verified':return {}
    prior=r['prefix'];v=r['value'];priorvalue=False
    for m in NUM_RAW.finditer(prior):
        try:priorvalue|=number(m.group())==v
        except (ValueError,ZeroDivisionError,OverflowError):pass
    known=r['atoms']<=T['atoms'];local=r['interfaces']<=T['interfaces']
    return dict(depth=r['depth'],all_atoms_seen=known,all_local_interfaces_seen=local,
                novel_shape=r['shape'] not in T['shapes'],novel_expression=r['expr'] not in T['expressions'],
                novel_operand_tuple_given_shape=r['operand_tuple'] not in T['tuples'].get(r['shape'],()),
                rhs_seen_in_fit_annotations=r['rhs'] in T['rhs'],value_seen_in_fit_annotations=v in T['values'],
                rhs_raw_in_prior=r['rhs'].strip() in prior,value_lexeme_in_prior=priorvalue,
                rhs_raw_in_fit=r['rhs'].strip() in T['raw'])
def annotation_free_value(completion):
    # A generated complete closing delimiter is necessary. Caller must
    # stop at first own-generated >> within training-derived byte cap.
    if not completion.endswith(b'>>') or b'>>' in completion[:-2]:return None
    try:return number(completion[:-2])
    except (ValueError,ZeroDivisionError,OverflowError):return None
def controls():
    assert value(Expr(b'1,234/2-(-.5)').parse())==F(1235,2)
    assert value(Expr(b'3+2*4').parse())==11
    for x in (b'2**3',b'x+1',b'1//2',b'12,34+1',b'2(3)'):
        try:Expr(x).parse()
        except ValueError:pass
        else:raise AssertionError(x)
    ex={'question':'calc','answer':'x <<2+3=5>>.\n#### 5'}
    a=list(annotations(ex));assert len(a)==1 and a[0]['status']=='verified' and a[0]['prefix']==b'calc\nx <<2+3=' and a[0]['target']==b'5>>'
    assert official_answer(b'foo #### 5,000')==b'5000'
    assert complete_final_value(b'#### 5') is None and complete_final_value(b'#### 5',True)==5
    assert annotation_free_value(b'5>>')==5 and annotation_free_value(b'5') is None
    return True
if __name__=='__main__':
    assert controls();print('External evaluator pure controls passed; no dataset read.')
