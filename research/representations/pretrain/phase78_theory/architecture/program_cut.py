"""Joint raw framing/program-table support cut. Both grammar and program
choices tied in actual model; adaptive local choices only upper bounds.
"""
from latent_program import *
from cut_upper import Cut,CutContext
from first_native import Envelope,ONE,ZERO

class ProgramCut(Cut):
 """One shadow-only frame support across all grammar options. Native
 offers are unknown learned VM programs, not inherited operation bank.
 Per actual capture/read root, build reusable payoff-parametric union
 program graph once, truncated only by exact fuel output length bound."""
 def __init__(self,frame_menu,program_menu,w,base,meter=None):
  P=program_menu.P
  if frame_menu.M.R!=P.R:raise ValueError("capture/program interface")
  ids={a.provider for row in frame_menu.arms.values()for a in row if a.provider}
  if any(not 1<=i<=len(P.roots)for i in ids):raise ValueError("provider root")
  self.Pmenu=program_menu
  # Frame shadow support needs no native capture destinations. Generic
  # proper word upper is handled by Cut.envelope; actual VM law below.
  super().__init__(frame_menu,w,base,{i:(lambda h,caps:None)for i in ids},meter)
  self.program_graphs={}
 def graph(self,i,a,caps):
  P=self.Pmenu.P;A=P.prepare(caps);key=i,a.provider,A.fuel,A.words
  if key not in self.program_graphs:
   self.meter.charge("program_offer_graphs")
   # Max emitted nonempty word length <=fuel (forced fallback only if
   # nothing emitted). Prefix at truncated fuel horizon equals complete
   # word; no hidden suffix after max output length.
   w=self.w[i:min(self.n,i+A.fuel)]
   C=PChart(self.Pmenu,A,a.provider-1,w,meter=self.meter)
   self.meter.charge("program_offer_cache_records");self.program_graphs[key]=C
  return self.program_graphs[key]
 def evaluate(self,R,G,H,PR,endpoint,upper=True):
  C=self.chart;D=self.M.D;V=[ZERO]*len(C.states)
  if C.root==-1:return ONE
  def child(y):return ONE if y==-1 else ZERO if y is None else V[y]
  for x in reversed(C.order):
   i,phase,s=C.states[x]
   if phase:
    h,v,f,c=C.rec[x];a=child(f);b=child(c);O=(v,)if h is None else H[h]
    p=F((max(O)if a>=b else min(O))if upper else O[0],D);V[x]=p*a+(1-p)*b
   else:
    k,A=C.rec[x];q,caps=s;Q={}
    for a,(p,N,bonus)in A.items():
     sh=V[p]
     if not a.provider or not max(G[a.gate]):Q[a]=sh;continue
     P=self.graph(i,a,caps)
     def payoff(r):
      if not r:return ZERO
      j=i+r;return endpoint(j,a.dst)*self.pref[i]/self.pref[j]
     nv=P.upper(PR,payoff)if upper else P.value(PR,payoff=payoff)
     O=G[a.gate];g=F((max(O)if nv>=sh else min(O))if upper else O[0],D)
     Q[a]=(1-g)*sh+g*nv
    V[x]=max(sum((F(t,D)*Q[a]for a,t in row),ZERO)for row in R[k])
   self.meter.charge("joint_cut_nodes")
  return V[C.root]
 def upper_joint(self,R,G,H,PR,mode="coarse"):
  return self.evaluate(R,G,H,PR,self.envelope(R,G,H,mode),True)
 def leaf_joint(self,M,P,envelope_mode="auto"):
  old=self.Pmenu.P
  if any(getattr(P,k)!=getattr(old,k)for k in ("K","R","b","base","coeff","fallback","roots","keys"))or any(P.rows[k]not in O for k,O in self.Pmenu.rows.items()):raise ValueError("program leaf outside menu")
  R={k:(r,)for k,r in M.rows.items()};G={g:(v,)for g,v in enumerate(M.gates)if g}
  H={(i,k):(v,)for i,s in enumerate(M.hazards,1)for k,v in s.rows}
  E=Envelope(CutContext(self,M),envelope_mode)
  l=self.evaluate(R,G,H,P.rows,lambda j,q:E.boundary(j,q)[0],False)
  u=self.evaluate(R,G,H,P.rows,lambda j,q:E.boundary(j,q)[1],False)
  if not ZERO<l<=u:raise AssertionError("joint leaf")
  return l,u
 def fee_lower(self,R,G,H,PR):
  return self.menu.fee(R,G,H)+self.Pmenu.fee(PR)

class ProgramMatcher:
 """Exact observed-tape endpoint scorer, not deployment provider.
 Reuses payoff-parametric program graph for all-use outer posterior."""
 def __init__(self,P,meter=None,menu=None,retain=True):
  self.P=P;self.menu=PMenu(P)if menu is None else menu;self.meter=Meter()if meter is None else meter;self.retain=retain;self.cache={}
  old=self.menu.P
  if any(getattr(P,k)!=getattr(old,k)for k in ("K","R","b","base","coeff","fallback","roots","keys"))or any(P.rows[k]not in O for k,O in self.menu.rows.items()):raise ValueError("program matcher outside menu")
 def graph(self,i,provider,caps,w):
  A=self.P.prepare(caps);h=w[i:min(len(w),i+A.fuel)];key=i,provider,A.fuel,A.words,h
  if key in self.cache:return self.cache[key]
  self.meter.charge("program_offer_graphs")
  C=PChart(self.menu,A,provider-1,h,meter=self.meter)
  if self.retain:
   self.meter.charge("program_offer_cache_records");self.cache[key]=C
  return C
 def __call__(self,i,provider,caps,w,pref):
  C=self.graph(i,provider,caps,w);V=C.endpoint_vector(self.P.rows)
  return {i+r:p*pref[i]/pref[i+r]for r,p in V.items()if r>0}

def full_program_credit(C,M,P,matcher,visited=False):
 """Exact all-use program posterior counts on existing FULL outer
 FRH1 chart scored using this ProgramMatcher (same fixed P and tape).
 Endpoint payoff uses ACTUAL outer suffix likelihood, so integrates
 every latent operation output length and shared call site exactly."""
 if C.seed or matcher.P.cp!=P.cp:raise ValueError("full matched chart")
 H={(i,k):v for i,s in enumerate(M.hazards,1)for k,v in s.rows}
 V,Q,t=C._back(M.rows,M.gates,H);D=M.D
 if C.root==-1:return ONE,{}, {},ZERO
 Z=V[C.root]
 if not Z:raise ValueError("impossible raw prefix")
 A=[ZERO]*len(V);A[C.root]=ONE;N=defaultdict(F);U=defaultdict(F);calls=ZERO
 def add(y,p):
  if y is not None and y!=-1:A[y]+=p
 def val(y):return ONE if y==-1 else ZERO if y is None else V[y]
 for x in C.order:
  i,phase,s=C.states[x]
  if phase:
   h,v,f,c=C.rec[x];p=F(v if h is None else H[h],D);add(f,A[x]*p);add(c,A[x]*(1-p));continue
  k,E=C.rec[x];q,caps=s
  for a,w in M.rows[k]:
   p,Ncoef,b=E[a];m=A[x]*F(w,D);g=F(M.gates[a.gate],D)
   add(p,m if Ncoef is None else m*(1-g))
   if Ncoef is None:continue
   for y,z in Ncoef:add(y,m*g*z)
   if not m*g or not Ncoef:continue
   dest={C.n if y==-1 else C.states[y][0]:val(y)for y,z in Ncoef}
   T=matcher.graph(i,a.provider,caps,C.w)
   def payoff(r):
    j=i+r;return dest.get(j,ZERO)*C.pref[i]/C.pref[j]
   v=sum((z*val(y)for y,z in Ncoef),ZERO)
   if not v:continue
   zz,K=T.value(P.rows,credit=True,visited=visited,payoff=payoff)
   if zz!=v:raise AssertionError("outer endpoint identity")
   pcall=m*g*v/Z;calls+=pcall
   for key,cnt in K["counts"].items():N[key]+=pcall*cnt
   for slot,prob in K.get("read_probability",{}).items():U[slot]+=pcall*prob
 return Z,dict(N),dict(U),calls

def compact_dead_slots(M,P):
 """Exact whole raw-law projection for frame using ONLY this program
 bank. Remove control states unreachable from all program roots under
 all last-symbol rows; remove captures not accessed and not in fuel.
 All frame shadow dispatch/effects factor through kept captures.
 """
 from latent_hazard import HModel,HA
 if M.R!=P.R or any(a.provider>len(P.roots)for row in M.rows.values()for a,t in row):raise ValueError("program bank")
 S=set(P.roots);todo=list(S)
 while todo:
  q=todo.pop()
  for (r,last),row in P.rows.items():
   if r!=q:continue
   for a,t in row:
    if a.kind!=HALT and a.dst not in S:S.add(a.dst);todo.append(a.dst)
 Q={q:i for i,q in enumerate(sorted(S))}
 slots={j for j,c in enumerate(P.coeff)if c}
 for (q,last),row in P.rows.items():
  if q in S:
   slots.update(a.arg for a,t in row if a.kind in (READ_F,READ_B,SEEK_F,SEEK_B))
 R={j:i for i,j in enumerate(sorted(slots))}
 rows={}
 for (q,last),row in P.rows.items():
  if q not in Q:continue
  rows[Q[q],last]=tuple((Ins(a.kind,R[a.arg]if a.kind in (READ_F,READ_B,SEEK_F,SEEK_B)else a.arg,0 if a.kind==HALT else Q[a.dst]),t)for a,t in row)
 Y=Program(len(Q),len(R),P.b,P.base,tuple(P.coeff[j]for j in sorted(slots)),P.fallback,tuple(Q[q]for q in P.roots),rows)
 def arm(a):
  if a.effect in (1,2,4):
   e,j=(a.effect,R[a.slot])if a.slot in R else (0,0)
  else:e,j=a.effect,0
  return HA(a.dst,e,j,a.kind,a.duration,a.provider,a.gate)
 X=HModel(M.K,len(R),M.b,M.gates,{k:tuple((arm(a),t)for a,t in row)for k,row in M.rows.items()},M.hazards)
 return X,Y,{"control_map":Q,"slot_map":R}
