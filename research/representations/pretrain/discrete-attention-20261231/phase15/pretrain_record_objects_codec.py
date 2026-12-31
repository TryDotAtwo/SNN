"""Portable structural base count wire; maxima/record/field history is dynamic and resets per document. No fixed cross-document full-field or player-name dictionary. Only frozen bounded order-4 byte counts and source-type ordinal table."""
from pretrain_value_base_codec import pack as wbpack,unpack as wbunpack
from pretrain_value_selector import vi,getv
from pretrain_record_objects_base import BG
def pack(B):
 vals=sorted(B.tags,key=B.tags.get);return b'OB1'+bytes([B.sep])+vi(len(vals))+b''.join(vi(len(v))+v for v in vals)+wbpack(B.wb)
def unpack(b):
 if b[:3]!=b'OB1':raise ValueError('header')
 sep=b[3];n,i=getv(b,4);labels=[]
 for _ in range(n):
  k,i=getv(b,i);labels.append(b[i:i+k]);i+=k
 if len(set(labels))!=n:raise ValueError('duplicate kinds')
 return BG(wbunpack(b[i:]),sep,{s:i+3 for i,s in enumerate(labels)})
