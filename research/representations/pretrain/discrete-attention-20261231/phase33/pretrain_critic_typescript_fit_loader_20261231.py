import json,collections,re,posixpath,hashlib
from pathlib import Path
def tr(n):
 x=json.loads(Path('critic_typescript_'+n+'_tree.json').read_bytes());return {a['path']:a for a in x['tree'] if a['type']=='blob'}
C=tr('compiler');F=tr('conformance');B=tr('reference')
src=lambda p:bool(re.search(r'\.tsx?$',p))
stem=lambda p:re.sub(r'\.tsx?$','',posixpath.basename(p)).lower()
by=collections.defaultdict(list)
for s,t in [('compiler',C),('conformance',F)]:
 for p,x in t.items():
  if src(p):by[stem(p)].append((s,p,x))
base=collections.defaultdict(list);var=collections.defaultdict(list);errs=set()
for p,x in B.items():
 if '/' in p:continue
 if p.endswith('.js'):
  z=p[:-3].lower();base[z].append((p,x));m=re.fullmatch(r'(.+)\([^()]+\)',z)
  if m:var[m.group(1)].append((p,x))
 if p.endswith('.errors.txt'):errs.add(p[:-11].lower())
P=[]
for p,x in sorted(C.items()):
 if not src(p):continue
 k=stem(p)
 if len(by[k])!=1 or len(base.get(k,[]))!=1 or var.get(k):continue
 q,y=base[k][0]
 if re.sub(r'\.tsx?$','.js',posixpath.basename(p))!=q:continue
 P.append({'source':{'path':p,'sha':x['sha'],'size':x['size']},'baseline':{'path':q,'sha':y['sha'],'size':y['size']},'error_metadata':k in errs})
assert len(P)==5943
Q=[p for p in P if not p['error_metadata']]
assert len(Q)==3412
def union_groups(P,keys):
 U=list(range(len(P)))
 def find(i):
  while U[i]!=i:U[i]=U[U[i]];i=U[i]
  return i
 for f in keys:
  d={}
  for i,p in enumerate(P):
   k=f(i,p)
   if k in d:U[find(i)]=find(d[k])
   else:d[k]=i
 groups=collections.defaultdict(list)
 for i in range(len(P)):groups[find(i)].append(i)
 return list(groups.values())
sha=lambda b:hashlib.sha256(b).hexdigest()
rank_salt=b'typescript5.9.3-direct-no-errors-panel-v1\0'
G=union_groups(Q,[lambda i,p:p['source']['sha'],lambda i,p:p['baseline']['sha']])
def key(t):
 return sha(rank_salt+b''.join(bytes.fromhex(x) for x in sorted(set(Q[i]['source']['sha'] for i in t))))
N=0;Sel=[]
for ix in sorted(G,key=key):
 z=sum(Q[i]['source']['size']+Q[i]['baseline']['size'] for i in ix)
 if N+z<=262144:
  N+=z;Sel.extend(Q[i] for i in ix)
Sel.sort(key=lambda p:p['source']['path'])

import base64,concurrent.futures as cf,urllib.request,urllib.parse,time
assert len(Sel)==127 and N==262069
ROOT='https://raw.githubusercontent.com/microsoft/TypeScript/c63de15a992d37f0d6cec03ac7631872838602cb/'
SALT=b'typescript5.9.3-raw-equality-orbit-v1\0'
def gitsha(x):return hashlib.sha1(b'blob '+str(len(x)).encode()+b'\0'+x).hexdigest()
def fetch(v,root):
 url=ROOT+root+urllib.parse.quote(v['path'])
 for j in range(3):
  try:
   with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'source-audit'}),timeout=30)as f:b=f.read(v['size']+1)
   assert len(b)==v['size'] and gitsha(b)==v['sha'];return b
  except Exception:
   if j==2:raise
   time.sleep(j+1)
def fetch_list(vv,root):
 m={}
 for v in vv:m.setdefault(v['sha'],v)
 with cf.ThreadPoolExecutor(max_workers=8) as e:
  z=dict(zip(m,e.map(lambda v:fetch(v,root),m.values())))
 return [z[v['sha']]for v in vv]
def u(x):return x.to_bytes(4,'big')
def orbit(b):
 M={};s=[];j=0
 for a in re.finditer(rb'[A-Za-z_$][A-Za-z0-9_$]*',b):
  p=b[j:a.start()];g=a.group();M.setdefault(g,len(M));s.extend((b'L'+u(len(p))+p,b'N'+u(M[g])));j=a.end()
 p=b[j:];s.append(b'L'+u(len(p))+p);return b''.join(s)
start=time.monotonic()
X=fetch_list([p['source']for p in Sel],'tests/cases/compiler/')
print('inputs fetched',len(X),time.monotonic()-start,flush=True)
S=list(map(orbit,X));G=union_groups(Sel,[lambda i,p:S[i],lambda i,p:p['source']['sha'],lambda i,p:p['baseline']['sha']])
fit=[];reserve=[];gid={}
for ix in G:
 k=min(S[i]for i in ix);h=sha(SALT+u(len(k))+k);dest=reserve if int(h,16)%5==0 else fit;dest.extend(ix)
 for i in ix:gid[i]=h
fit.sort();reserve.sort();assert sorted(fit+reserve)==list(range(len(Sel)))
for K in [lambda i:S[i],lambda i:Sel[i]['source']['sha'],lambda i:Sel[i]['baseline']['sha']]:
 assert not ({K(i)for i in fit}&{K(i)for i in reserve})
manifest={'commit':'c63de15a992d37f0d6cec03ac7631872838602cb','metadata_pair_total':len(P),'metadata_no_errors':len(Q),'panel_count':len(Sel),'panel_bytes':N,'panel_groups_after_orbit':len(G),'fit_count':len(fit),'reserve_count':len(reserve),'fit_groups':len(set(gid[i]for i in fit)),'reserve_groups':len(set(gid[i]for i in reserve)),'records':[{'metadata':p,'component':gid[i],'orbit_sha256':sha(S[i]),'split':'fit'if i in fit else'reserve'}for i,p in enumerate(Sel)]}
Path('critic_typescript_split_manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2))
print({k:v for k,v in manifest.items()if k!='records'},flush=True)
# Source-only strict extraction eligibility. Preserve original raw input for model.
def nl(b):return b.replace(b'\r\n',b'\n').replace(b'\r',b'\n')
OPT=re.compile(rb'^//\s*@(\w+)\s*:\s*([^\r\n]*)')
def echo(x):
 if x.startswith(b'\xef\xbb\xbf'):x=x[3:]
 if not x:return None,'empty_source'
 acc=b''
 for l in nl(x).split(b'\n'):
  m=OPT.match(l)
  if m:
   if m.group(1).lower() in (b'filename',b'link'):return None,'virtual_file_or_link'
   continue
  if acc:acc+=b'\n'
  acc+=l
 return acc,None
E={};bad=collections.Counter()
for i in fit:
 e,b=echo(X[i])
 if b:bad[b]+=1
 else:E[i]=e
eligible=sorted(E)
Y=fetch_list([Sel[i]['baseline']for i in eligible],'tests/baselines/reference/')
print('fit baselines fetched',len(Y),'source excluded',dict(bad),'elapsed',time.monotonic()-start,flush=True)
HEADER=re.compile(rb'^//// \[[^\r\n]*\] ////\r?\n\r?\n')
MARK=re.compile(rb'^//// \[([^\]\r\n]+)\]\r?\n',re.M)
def extract(i,b):
 a=HEADER.match(b)
 if not a:return None,'header'
 v=b[a.end():];m=list(MARK.finditer(v))
 if len(m)!=2 or m[0].start()!=0:return None,'extra_or_missing_sections'
 source=Sel[i]['source']['path'].encode();target=Sel[i]['baseline']['path'].encode()
 if m[0].group(1)!=source or m[1].group(1)!=target:return None,'section_name_mismatch'
 between=v[m[0].end():m[1].start()]
 z=nl(between)
 if not z.endswith(b'\n\n'):return None,'echo_separator'
 if z[:-2]!=E[i]:return None,'source_echo_mismatch'
 y=v[m[1].end():]
 if not y:return None,'empty_emit'
 if b'!!!! File 'in y or b'DtsFileErrors'in y:return None,'diagnostic_or_diff'
 return y,None
rec=[]
for i,y in zip(eligible,Y):
 z,e=extract(i,y)
 if e:bad[e]+=1
 else:rec.append({'source_base64':base64.b64encode(X[i]).decode(),'target_base64':base64.b64encode(z).decode()})
f=json.dumps({'records':rec},separators=(',',':')).encode();Path('critic_typescript_fit.json').write_bytes(f)
R={'manifest_sha256':sha(Path('critic_typescript_split_manifest.json').read_bytes()),'fit_sha256':sha(f),'fit_count_before_extraction':len(fit),'fit_valid':len(rec),'fit_invalid':sum(bad.values()),'exclusion_reasons':dict(bad),'fit_input_bytes':sum(len(base64.b64decode(p['source_base64']))for p in rec),'fit_output_bytes':sum(len(base64.b64decode(p['target_base64']))for p in rec),'fit_baseline_bodies_retrieved':len(Y),'reserve_baseline_bodies_retrieved':0,'elapsed_seconds':time.monotonic()-start}
assert R['fit_valid']+R['fit_invalid']==len(fit)
Path('critic_typescript_fit_result.json').write_text(json.dumps(R,sort_keys=True,indent=2));print(R,flush=True)
