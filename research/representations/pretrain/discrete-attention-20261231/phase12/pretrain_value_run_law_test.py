import random,math
from pretrain_value_run_law import Run,DIG,logratio
def run():
 rng=random.Random(281);A=[b'1',b'11',b'3',b'352',b'1000'];E=0.;norm=0.
 for i in range(300):
  g=Run();dl=b'';Lc=0.;v=b'';r=0.;direct=0.;event=0.;saved=0.
  for x in rng.choices([49,51,53,32,10,50,48],k=1+i%23):
   f=[1+rng.random() for j in range(256)];z=sum(f);B=[a/z for a in f];d=sum(B[j] for j in DIG)
   if not g.inside:v=rng.choice(A);r=rng.choice((0.,.25,.5,.99609375))
   if not dl and x in DIG:Lc=-math.log(d)
   if x in DIG:dl+=bytes([x]);Lc+=math.log(B[x])
   elif dl:event+=logratio(Lc+math.log1p(-d),v,dl,r,True);dl=b''
   norm=max(norm,abs(sum(g.vec(B,v,r))-1));direct+=math.log(g.observe(x,B,v,r)/B[x])
  if dl:event+=logratio(Lc,v,dl,r,False)
  E=max(E,abs(direct-event))
 assert E<2e-11 and norm<2e-13
 return {'cases':300,'max_absolute_logratio_error':E,'max_mass_error':norm}
if __name__=='__main__':print(run())
