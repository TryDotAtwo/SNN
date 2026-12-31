"""Blind punctuation roles and finite precedence/operation identification.
No raw glyph -> operation meaning table; all learned op code candidates allowed.
"""
from dm_math_phase70_composition import *
from itertools import product

@dataclass(frozen=True)
class Lex:
 symbols:tuple
 sign:int|None
 def split(self,M,q):
  dr=digit_runs(M,q)
  if not dr:return None
  a=dr[0][0];b=dr[-1][1];S=set(self.symbols);D=set(M.G.D)
  # Expand only source-learned punctuation and raw whitespace.
  while a and (q[a-1] in S or chr(q[a-1]).isspace()):a-=1
  while b<len(q) and (q[b] in S or chr(q[b]).isspace()):b+=1
  tok=[];p=a
  for i,j,v in dr:
   for x in q[p:i]:
    if chr(x).isspace():continue
    if x not in S:return None
    tok.append(x)
   tok.append(v);p=j
  for x in q[p:b]:
   if chr(x).isspace():continue
   if x not in S:return None
   tok.append(x)
  return (q[:a],q[b:]),tuple(tok)

# Flat postfix program. No host recursion-depth dependence; operation stack
# follows total weak-order reduce/shift and exact learned delimiter roles.
def parse(tokens,open_,close_,sign,binary,ranks,assoc):
 prec=dict(zip(binary,ranks));stack=[];out=[];expect=True;U=('u',);P=('p',)
 def unary():
  while stack and stack[-1]==U:out.append(stack.pop())
 for c in tokens:
  if isinstance(c,F):
   if not expect:return None
   out.append(c);expect=False;unary();continue
  if expect:
   if c==sign:stack.append(U)
   elif c==open_:stack.append(P)
   else:return None
   continue
  if c==close_:
   while stack and stack[-1]!=P:out.append(stack.pop())
   if not stack:return None
   stack.pop();unary();continue
  if c not in prec:return None
  k=prec[c]
  while stack and stack[-1][0]=='b':
   b=prec[stack[-1][1]]
   if b<k or b==k and assoc[k]!=0:break
   out.append(stack.pop())
  stack.append(('b',c));expect=True
 if expect:return None
 while stack:
  a=stack.pop()
  if a==P:return None
  out.append(a)
 return tuple(out)

def ranks_and_assoc(m):
 if m==0:return # declared nonempty infix class; atom-only outside this model
 for r in product(range(m),repeat=m):
  k=max(r)+1
  if set(r)!=set(range(k)):continue
  for a in product(range(2),repeat=k):yield r,a

def balanced(T,A,B):
 n=0;ever=False
 for t in T:
  if isinstance(t,F):continue
  if t==A:n+=1;ever=True
  elif t==B:n-=1
  if n<0:return False
 return n==0

def evaluate(program,opmap):
 stack=[]
 for t in program:
  if isinstance(t,F):stack.append(t);continue
  if t[0]=='u':
   if not stack:return None
   v=stack.pop();stack.append(None if v is None else -v);continue
  if len(stack)<2:return None
  b=stack.pop();a=stack.pop()
  if a is None or b is None:stack.append(None);continue
  try:stack.append(opmap[t[1]].predict(a,b))
  except (ZeroDivisionError,ValueError):stack.append(None)
 return stack[0] if len(stack)==1 else None

def shape_ops(T):return frozenset(x for x in T if not isinstance(x,F))

def fit_syntax(M,R,O,deadline):
 sep,_,B,D,X,bad=inventory(M,R);L=Lex(tuple(sorted(B)),M.G.sign);Y=[];wrap=Counter()
 for q,dr,z in X:
  r=L.split(M,q)
  if r is None:bad+=1;continue
  w,T=r;Y.append((T,z));wrap[w]+=1
 # Exact source role test: candidates must accept all balanced observed words.
 roles=[];br=[]
 for A,Z in permutations(L.symbols,2):
  if A==L.sign or Z==L.sign:continue
  if not all(balanced(T,A,Z)for T,z in Y):continue
  # all remaining punctuation may be operators; sign also unary as source prior
  bs=tuple(x for x in L.symbols if x not in (A,Z));ra=list(ranks_and_assoc(len(bs)));br.append((A,Z,len(ra)))
  # all syntax ordering candidates valid on first informative expression are retained.
  for r,a in ra:roles.append((A,Z,bs,r,a))
 # Rank purely syntactic information; no observed target uses this order.
 Y.sort(key=lambda x:(-len(shape_ops(x[0])),-len(x[0]),repr(x[0])))
 C=[];used=0;first=True;t=perf_counter();events=[];k=len(O)
 for i,(T,z)in enumerate(Y):
  if perf_counter()>=deadline:break
  if first:
   for A,Z,bs,r,a in roles:
    tr=parse(T,A,Z,L.sign,bs,r,a)
    if tr is None:continue
    for ids in product(range(k),repeat=len(bs)):
     C.append((A,Z,bs,r,a,ids))
   first=False
  # Share raw AST and evaluation among candidate precedence and maps.
  pc={};ec={};new=[]
  for A,Z,bs,r,a,ids in C:
   key0=(A,Z,bs,r,a)
   if key0 not in pc:pc[key0]=parse(T,A,Z,L.sign,bs,r,a)
   tr=pc[key0]
   if tr is None:continue
   # Whole mapping is safe, not input-specific semantics.
   key1=(tr,bs,ids)
   if key1 not in ec:ec[key1]=evaluate(tr,{q:O[v]for q,v in zip(bs,ids)})
   if ec[key1]==z:new.append((A,Z,bs,r,a,ids))
  C=new;used=i+1
  if i<20 or i+1==len(Y):events.append(dict(records=i+1,survivors=len(C),asts=len(pc),evals=len(ec)))
  if not C:break
 return dict(scope='finite syntax candidate class, source only; exact all-source hard consistency if complete',records=len(R),expression=len(Y),bad=bad,brackets=br,initial_syntax=len(roles),ops=len(O),wrappers=[([a.hex(),b.hex()],n)for (a,b),n in sorted(wrap.items())],checked=used,complete=used==len(Y),survivors=[(A,Z,list(bs),list(r),list(a),list(ids))for A,Z,bs,r,a,ids in C],events=events,seconds=perf_counter()-t)

if __name__=='__main__':
 t=perf_counter();M=Model.read(Path('dm_math_phase69_selected.bin').read_bytes());R=list(records(Path('dm_math_phase70_fit.raw').read_bytes()));J=json.load(open('dm_math_phase70_rational_source.json'));Z=tuple(sorted(set(M.ops)|{bytes.fromhex(x['wire'])for x in J['direct']}));O=tuple(map(decodeop,Z));J=fit_syntax(M,R,O,t+83.843);J['operator_code']=[z.hex()for z in Z];J['total_seconds']=perf_counter()-t;Path('dm_math_phase70_syntax_result.json').write_text(json.dumps(J,indent=2));print({k:J[k]for k in ('records','expression','bad','brackets','initial_syntax','ops','checked','complete','survivors','total_seconds')},flush=True)
