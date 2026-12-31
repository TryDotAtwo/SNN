from weighted_grammar_codec import *
from weighted_grammar_renewal import Grammar
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,json
def val(m,e):
    e=int(e);return F(int(m))*(F(2)**e)
N=0
with TemporaryDirectory()as td:
    p=Path(td)/'raw';z=Path(td)/'table'
    for C in (2,3):
      W=Weighted(Model(tuple(bytes([c])for c in range(C)),normalize(range(1,C+1)),{(0,1):(0,3,(1,5))}),{(0,1):2,(1,0):-1})
      A=RawGrammar(W,tuple(i%C for i in range(256)),tuple(1+i%5 for i in range(256)),{2:1,3:2},(3,2))
      A=RawGrammar.read(A.pack());b,s=compile_table(A,1000000);z.write_bytes(b)
      E=A.emission();emit=tuple(tuple(E[i]if A.types[i]==c else F(0)for i in range(256))for c in range(C))
      G=Grammar(W,emit,(F(1,C),)*C,{2:F(1,3),3:F(2,3)})
      for w in (b'abbaaab',b'aaaaaa',b'abcabcab',b'\x00\x01\xff\x00'):
        p.write_bytes(w)
        for d in (0,1,3):
          cap=12*(2+len(w)*(3*d+1));P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(p),str(d),str(cap)],text=True).splitlines()]
          r=[json.loads(s)for s in subprocess.check_output(['./weighted_grammar_native',str(p),str(d),str(cap),'10',str(z)],text=True).splitlines()]
          q=G.stream(w,lambda hist,a:P[len(hist)],F(2,5))[0]
          v=q
          for x in P:v/=x
          x=r[2];assert val(x['lo_m'],x['lo_e'])<=v<=val(x['hi_m'],x['hi_e']), (w,d,C,r)
          N+=1
print(dict(status='PASS',native_exact_enclosures=N))
