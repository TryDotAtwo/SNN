"""Raw deterministic predictive-state merge with exact observed-transition congruence closure.
Two-part wire cost fixed id width derived from initial PTA size, actual fitted count law.
Local red-blue search, no guaranteed global optimum. Shared BG residual optional.
"""
import base64,json,math,time,sys,struct,collections,gzip
from collections import Counter
from positive_position_kernel import bgtrain,bgtrace,load
def uv(n):
    if n<0:raise ValueError(n)
    b=bytearray()
    while n>=128:b.append((n&127)|128);n>>=7
    b.append(n);return bytes(b)
def readv(buf,i):
    z=0;s=0
    while True:
        b=buf[i];i+=1;z|=(b&127)<<s
        if not b&128:return z,i
        s+=7
class Automaton:
    def __init__(self,docs):
      E=[{}];C=[Counter()]
      for d in docs:
        u=0
        for y in d:
            C[u][y]+=1
            if y not in E[u]:E[u][y]=len(E);E.append({});C.append(Counter())
            u=E[u][y]
      self.G={i:(e,c) for i,(e,c) in enumerate(zip(E,C))}
      self.initial=len(E);self.width=max(1,((self.initial-1).bit_length()+7)//8)
      self.par={};self.red={0};self.cost={i:self.row(e,c) for i,(e,c) in self.G.items()};self.plans=0
    def root(self,a):
      while a in self.par:a=self.par[a]
      return a
    def row(self,e,c):
      s=sum(c.values());lp=math.fsum(n*(math.log(n+.5)-math.log(s+128)) for n in c.values())
      B=self.width+len(uv(len(e)))+sum(1+self.width+len(uv(c[x])) for x in e)
      assert set(e)==set(c)
      return lp-B*8*math.log(2),lp,B
    def plan(self,a,b):
      # Candidate-local quotient, includes conflicts created on descendants.
      a,b=self.root(a),self.root(b)
      local={};groups={};pend=[(a,b)]
      def find(x):
        x=self.root(x)
        while x in local:x=local[x]
        return x
      def get(x):
        if x not in groups:
            e,c=self.G[x];groups[x]=(e.copy(),c.copy(),{x})
        return groups[x]
      while pend:
        a,b=map(find,pend.pop())
        if a==b:continue
        if a>b:a,b=b,a
        ea,ca,ma=get(a);eb,cb,mb=get(b);local[b]=a
        for y,v in eb.items():
            if y in ea:pend.append((v,ea[y]))
            else:ea[y]=v
        ca.update(cb);ma.update(mb);del groups[b]
      affected=set(x for e,c,m in groups.values() for x in m);old=sum(self.cost[x][0] for x in affected)
      new=sum(self.row(e,c)[0] for e,c,m in groups.values());self.plans+=1
      return new-old,groups
    def commit(self,groups):
      for a,(e,c,m) in groups.items():
        for x in m:
            if x!=a:self.par[x]=a;del self.G[x];del self.cost[x]
        self.G[a]=(e,c);self.cost[a]=self.row(e,c)
      self.red={self.root(x) for x in self.red}
    def frontier(self):
      return {self.root(v) for u in self.red for v in self.G[u][0].values()}-self.red
    def fit(self,deadline):
      nmerge=nred=0;gain=0.;ticks=0;start=time.perf_counter()
      while True:
        blue=self.frontier()
        if not blue:break
        if time.perf_counter()>=deadline:break
        b=max(blue,key=lambda x:(sum(self.G[x][1].values()),-x))
        best=(0.,None)
        complete=True
        for a in sorted(self.red):
            # Time-bound stops before new plan; one closure can overrun, always finish it.
            if time.perf_counter()>=deadline:complete=False;break
            z,g=self.plan(a,b)
            if z>best[0]:best=(z,g)
        if not complete:break
        if best[1] is None:self.red.add(b);nred+=1
        else:self.commit(best[1]);gain+=best[0];nmerge+=1
        ticks+=1
      return dict(elapsed=time.perf_counter()-start,plans=self.plans,merges=nmerge,promotions=nred,steps=ticks,total_net_gain_nats=gain,complete=not self.frontier(),retained_states=len(self.G),initial_states=self.initial)
    def pack(self):
      # Actual wire includes sparse old representative IDs and target IDs (both fixed width).
      w=self.width;out=bytearray(b'PA1'+bytes([w])+len(self.G).to_bytes(w+1,'little'))
      for u,(e,c) in sorted(self.G.items()):
        out+=u.to_bytes(w,'little')+uv(len(e))
        for y,v in sorted(e.items()):out+=bytes([y])+self.root(v).to_bytes(w,'little')+uv(c[y])
      return bytes(out)
def unpack(b):
    assert b[:3]==b'PA1';w=b[3];n=int.from_bytes(b[4:5+w],'little');p=5+w;G={}
    for _ in range(n):
      u=int.from_bytes(b[p:p+w],'little');p+=w;d,p=readv(b,p);e={};c=Counter()
      for j in range(d):
        y=b[p];p+=1;v=int.from_bytes(b[p:p+w],'little');p+=w;k,p=readv(b,p);e[y]=v;c[y]=k
      G[u]=(e,c,sum(c.values()))
    assert p==len(b) and 0 in G and all(v in G for e,c,z in G.values() for v in e.values())
    return G
def score(G,ds,B,n,gates=(0,.25,.5,.75)):
    scores=[0.]*len(gates);pure=0.;miss=0;base=0.
    for d in ds:
      q=0;lpB=bgtrace(B,d,n)
      for t,y in enumerate(d):
        e,c,z=G[q];p=(c[y]+.5)/(z+128);u=math.exp(lpB[t]);pure+=math.log(p);base+=lpB[t]
        for j,g in enumerate(gates):scores[j]+=math.log((1-g)*u+g*p)
        if y not in e:miss+=1
        q=e.get(y,0)
    return scores,pure,base,miss
def main(tr,ev,budget):
    ds=load(tr);te=load(ev);t=time.perf_counter();A=Automaton(ds);prep=time.perf_counter()-t
    diag=A.fit(time.perf_counter()+budget);b=A.pack();G=unpack(b)
    # Verify original TRAIN strings' quotient paths exactly match aggregate counts.
    cc={u:Counter() for u in G}
    for d in ds:
      q=0
      for y in d:cc[q][y]+=1;assert y in G[q][0];q=G[q][0][y]
    assert all(cc[u]==r[1] for u,r in G.items())
    # Actual model bytes and frozen likelihood; choose one global residual rate from TRAIN only.
    B=bgtrain(ds,4);s,p,z,m=score(G,ds,B,4);j=max(range(4),key=lambda j:s[j] if j else z)
    if s[j]-z<8*math.log(2)*(len(b)+1):adopt=0
    else:adopt=j
    a,ep,eb,em=score(G,te,B,4);div=sum(map(len,te))*math.log(2)
    print(json.dumps(dict(prep_s=prep,search=diag,checkpoint_bytes=len(b),pure_train_bpb=-p/(sum(map(len,ds))*math.log(2)),WB4_train_bpb=-z/(sum(map(len,ds))*math.log(2)),best_residual_tick=j,residual_train_raw_gain=s[j]-z,residual_train_net_gain=s[j]-z-8*math.log(2)*(len(b)+1),adopted_tick=adopt,previous_used_other_rows=dict(pure_bpb=-ep/div,WB4_bpb=-eb/div,unpriced_candidate_residual_bpb=-a[j]/div,actual_selected_bpb=-a[adopt]/div,missing_transition=em),total_s=time.perf_counter()-t,official_test_opened=False),indent=2))
if __name__=='__main__':main(sys.argv[1],sys.argv[2],float(sys.argv[3]))

