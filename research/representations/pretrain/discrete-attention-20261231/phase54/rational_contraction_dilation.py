"""Exact rational minimal auxiliary-dimension isometric dilation of any
G-contraction. A^T G A<=G is verified; no square roots or eigenvectors.
"""
from signed_hankel_native import F,mm,tr,spd,psd
from rational_positional_shift import realize_gram,metric,mv,reflection,partial_reflections

def compile(A,G):
 A=tuple(tuple(map(F,row))for row in A);G=tuple(tuple(map(F,row))for row in G);d=len(G)
 if any(len(row)!=d for row in A+G)or len(A)!=d or not spd(G):raise ValueError('SPD shape')
 X=mm(mm(tr(A),G),A);D=tuple(tuple(a-b for a,b in zip(x,y))for x,y in zip(G,X))
 if not psd(D):raise ValueError('not nonexpansive')
 M=realize_gram(D,());H=M.G;r=M.rank;n=d+r
 # columns of C are exact coordinates of the slack Gram vectors
 C=tuple(zip(*M.V));assert len(C)==r
 K=tuple(tuple(G[i][j]if i<d and j<d else H[i-d][j-d]if i>=d and j>=d else F(0)for j in range(n))for i in range(n))
 R=partial_reflections(K,((tuple(F(i==k)for i in range(n)),tuple(A[i][k]for i in range(d))+tuple(C[i][k]for i in range(r)))for k in range(d)))
 assert len(R)<=d
 return dict(G=G,H=H,K=K,A=A,C=C,R=tuple(R),dimension=d,aux_rank=r)

def apply(M,x):
 d=M['dimension'];z=tuple(x)+(F(0),)*M['aux_rank']
 for w,l in M['R']:z=reflection(z,w,l)
 return z[:d],z[d:]

def control():
 from random import Random
 r=Random(13);N=0;mx=0
 for d in range(1,7):
  for _ in range(5):
   # rational SPD metric and a diagonal contraction in rational coordinates
   G=tuple(tuple(F(r.randrange(1,8))if i==j else F(0)for j in range(d))for i in range(d))
   A=tuple(tuple(F(r.randrange(-3,4),3)if i==j else F(0)for j in range(d))for i in range(d))
   M=compile(A,G);x=tuple(F(r.randrange(-6,7),r.randrange(1,8))for i in range(d))
   y,z=apply(M,x);assert y==mv(A,x)
   assert metric(G,x,x)==metric(M['K'],y+z,y+z)
   assert len(z)==sum(abs(A[i][i])<1 for i in range(d));N+=1;mx=max(mx,len(M['R']))
 # Actual SHN1-derived contraction: equal mixture of rotation and identity.
 from signed_hankel_native import read
 from pathlib import Path
 B=read(Path('signed_hankel_rotation_model.bin').read_bytes());A=B['ops'][0][1];d=len(A)
 A=tuple(tuple((a+int(i==j))/2 for j,a in enumerate(row))for i,row in enumerate(A))
 M=compile(A,B['G'])
 assert M['aux_rank']==2
 for i in range(d):
  x=tuple(F(j==i)for j in range(d));assert apply(M,x)[0]==mv(A,x)
 return dict(controls=N,max_reflections=mx,actual_derived={'rank':M['aux_rank'],'dimension':d+M['aux_rank'],'reflections':len(M['R'])})
if __name__=='__main__':print(control())
