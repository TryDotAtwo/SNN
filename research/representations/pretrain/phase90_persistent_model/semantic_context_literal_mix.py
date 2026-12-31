"""Exact literal mixtures with external causal integer target probabilities."""
import ctypes as C
from semantic_context_copy_dual import U,I,Z,R,Score,structure,Unresolved,cap
from semantic_context_multi import BatchStats
class Offer(C.Structure):_fields_=[('a',U),('b',U),('la',U),('lb',U),('fee',I)]
def ppm_probs(P):
 if not P.h:raise Unresolved('closed')
 N=P.plan['raw_bytes'];z=(R*N)();f=P.lib.sio_context_ppm_probs;f.restype=C.c_int;f.argtypes=[Z,Z,U]
 if f(P.h,z,N):raise Unresolved('PPM probability export')
 return z
def score(M,offers,num,den,memory,seconds):
 from numpy import ascontiguousarray,uint64
 if len(num)!=M.bank.plan['bytes']or len(den)!=len(num):raise ValueError('literal probabilities')
 n=ascontiguousarray(num,dtype=uint64);d=ascontiguousarray(den,dtype=uint64)
 if (n==0).any() or (n>d).any():raise ValueError('invalid literal counts')
 ids,available=M.ready(memory);v=[];o=[]
 for tickets,a,b,la,lb,fee in offers:
  assert len(tickets)==M.R and all(type(x)is int and 0<=x<1<<64 for x in (*tickets,a,b,la,lb))
  assert a>0 and a+b<1<<64 and 0<la+lb<1<<64
  v.extend(tickets);o.append(Offer(a,b,la,lb,fee))
 if not o:raise ValueError('empty candidates')
 T=(U*len(v))(*v);A=(Offer*len(o))(*o);Q=(Score*len(o))();s=BatchStats()
 f=M.bank.lib.sio_context_literal_score;f.restype=C.c_int;f.argtypes=[Z,U,Z,Z,Z,Z,U,U,C.c_double,Z,Z]
 if f(ids,M.R,T,A,n.ctypes.data,d.ctypes.data,len(o),available,seconds,Q,C.byref(s)):raise Unresolved('literal mixture score')
 return tuple(structure(q)for q in Q),structure(s)
