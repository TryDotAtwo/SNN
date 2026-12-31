import base64,hashlib,itertools,json,random,math,sys
from record_fold_deploy import unpack,Decoder
CP=json.load(open(sys.argv[1]))['checkpoint_base64']
blob=base64.b64decode(CP);B,m=unpack(blob)
out={};D=hashlib.sha256()
for n in (3,4):
 good=total=allgroups=0
 for k in range(3):
  R=random.Random('critic-middle-orbit-v1/'+str(n)+'/'+str(k))
  names=R.sample([f'{x:02x}' for x in range(256)],4*n+3)
  A=[names[j*n:(j+1)*n] for j in range(4)];rel=names[4*n:]
  p0=list(range(n));p2=list(range(n));R.shuffle(p0);R.shuffle(p2)
  order=list(itertools.product(range(3),range(n)));R.shuffle(order);w=0;Ys=set()
  for p1 in itertools.permutations(range(n)):
   perms=(p0,p1,p2)
   facts=''.join(' '.join((A[j][i],rel[j],A[j+1][perms[j][i]]))+'\n' for j,i in order)
   prompt=(facts+' '.join([A[0][0],*rel,'?'])+'\n').encode()
   # Independent literal dictionary read from serialized raw bytes, not decoder state.
   *rs,qr=prompt.decode().strip().split('\n');db={}
   for r in rs:
    a,b,c=r.split(' ');db[a,b]=c
   a,*rr,mark=qr.split(' ');assert mark=='?'
   for r in rr:a=db[a,r]
   y=(a+'\n').encode();Ys.add(y);D.update(len(prompt+y).to_bytes(8,'little'));D.update(prompt+y)
   d=Decoder(B,m)
   for x in prompt:d.observe(x)
   pred=b''
   for _ in range(11):
    z=max(range(256),key=d.prob);pred+=bytes([z]);d.observe(z)
    if z==10:break
   w+=pred==y;good+=pred==y;total+=1
  assert len(Ys)==n
  allgroups+=w==math.factorial(n)
 out[str(n)]=dict(correct=good,total=total,all_orbits_correct=allgroups,orbits=3,distinct_targets_per_orbit=n)
print(json.dumps(dict(checkpoint_sha=hashlib.sha256(blob).hexdigest(),raw_digest=D.hexdigest(),results=out,greedy_cap=11,no_refit=True,final_opened=False),indent=2))
