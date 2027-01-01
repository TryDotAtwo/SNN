"""Complete JQG2 source/query/answer stream; original decoded JDL1 answer law.
No hidden target length, answer is never fed into old input learner.
"""
from time import perf_counter
from predictive_state_operations import Work,Refused
from causal_query_library_online import QueryLibraryReader,restore as restore_input,STOP
from phase190_structural_direct import features
from jmr_online import Answer,categorical

class JointReader:
 def __init__(self,input_reader,answer_records):
  self.X=input_reader;self.L=self.X.L;self.S,self.k,self.threshold,self.rows,self.B=self.X.answer
  self.answer_records=answer_records;self.A=None;self.poison=False;self.answers=0
 @property
 def phase(self):return 2 if self.A is not None else self.X.phase
 def ready(self):
  if self.poison or self.X.poison:raise Refused('actual joint reader fail-stop')
  self.X.old.R.ready()
  if self.A is not None:self.L.at(self.L.resident+self.A.named)
 def prepare_answer(self):
  self.ready();L=self.L;remaining=L.end-perf_counter()
  if remaining<=0:raise Refused('actual answer provider deadline')
  W=Work(L.work-L.n,self.answer_records,remaining)
  s=bytes(self.X.source);q=bytes(self.X.qprefix);L.check(0,len(s)+len(q),'actual completed input copy for answer')
  try:r=self.rows[int(features(self.S,s,q,W).get(self.k,0)>self.threshold)]
  finally:L.check(W.n,kind='actual answer provider work')
  A=Answer(self.B,r,L);L.check(0,A.named,'actual selected stopped answer row')
  return A
 def law(self):
  self.ready();return self.A.law()if self.A is not None else self.X.law()
 def probability(self,y):
  if type(y)is not int or not 0<=y<=STOP:raise ValueError("actual byte or STOP")
  self.ready();return self.A.law()[y]if self.A is not None else self.X.probability(y)
 def observe(self,y):
  if type(y)is not int or not 0<=y<=STOP:raise ValueError("actual byte or STOP")
  self.ready()
  try:
   if self.A is not None:
    p=self.A.law()[y]
    if y==STOP:self.A=None;self.answers+=1
    else:self.A=self.A.advance(y)
    return p
   A=self.prepare_answer()if self.X.phase==1 and y==STOP else None
   p=self.X.observe(y)
   if A is not None:self.A=A
   return p
  except BaseException:self.poison=True;raise
 def sample(self,entropy):return categorical(enumerate(self.law()),self.L,entropy)
 def close(self):self.X.close();self.A=None;self.poison=True

def restore(w,L,provider_cells,answer_records):
 X,S,B,old=restore_input(w,L,provider_cells)
 return JointReader(X,answer_records),S,old
