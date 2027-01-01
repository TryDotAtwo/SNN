"""Canonical typed contextual composition for dynamic clause answer CP.
Shared JXL3 input+Bare body exactly once; outer type determines DCL1
and RMH1 child tags. Same semantics, no target-specific identification.
"""
from pathlib import Path
from fractions import Fraction as F
from phase194_joint_local import read_local,read_jml
from phase165_joint_raw_grammar import blob,readblob
from raw_lexical_odds import get,put
from dynamic_clause_memory import Model
from latent_relation_head import Head
from latent_static_rule_fee import nonneutral_head_min

def base_boundary(z):
    # Actual owner same local JXR/JXL body: PPM, gate, canonical
    # role mode and G/core/role/answer blobs. Owner validates contents.
    p,i=readblob(z,4);a,i=get(z,i);b,i=get(z,i)
    if z[i]!=0:raise ValueError('actual contextual canonical role base')
    i+=1
    for _ in range(4):w,i=readblob(z,i)
    base=b'JXL3'+z[4:i];jml,B=read_local(base);_,_,M=read_jml(jml)
    return i,base,jml,B,M.G

def prefix(base,M):
    if base[:4]!=b'JXL3':raise ValueError('actual canonical local input Bare base')
    w=M.wire()
    if w[:4]!=b'DCL1':raise ValueError('actual dynamic clause model')
    return b'JDC2'+base[4:]+blob(w[4:])

def encode(base,M,H):
    h=H.wire()
    if not h:return base
    if h[:4]!=b'RMH1':raise ValueError('actual nonempty relative answer head')
    return prefix(base,M)+blob(h[4:])

def decode(z):
    if z[:4]!=b'JDC2':raise ValueError('actual contextual dynamic clause CP')
    i,base,jml,B,G=base_boundary(z);m,i=readblob(z,i);h,i=readblob(z,i)
    if i!=len(z)or not h:raise ValueError('actual complete contextual dynamic clause CP')
    M=Model.read(b'DCL1'+m,G);H=Head.read(b'RMH1'+h,M,B.answers)
    if encode(base,M,H)!=z:raise ValueError('actual contextual canonical code')
    return base,M,H,B

def lower(base,M,answers):
    # Head physical lower includes RMH1's four tag bytes; those are
    # determined by the outer contextual tag and not encoded.
    h=nonneutral_head_min(M.queries,len(answers))-4
    if h<1:raise ValueError('actual nonneutral head lower')
    return len(prefix(base,M))+len(put(h))+h
