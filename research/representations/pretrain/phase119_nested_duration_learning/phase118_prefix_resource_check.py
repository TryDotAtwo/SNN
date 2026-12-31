"""Focused overflow/resource refusal control; exact reference remains general."""
from phase118_prefix_provider import *
from phase88_frozen_context import wire as fw
from phase89_smoothing import cpwire
base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4))},True),F(1))
N=2**63+1;inc=direct_wire(provider_wire(base,N,{0:2}),1,N)
truth=exact(inc,1,N,b'ababa',(0,5));assert truth>0
try:run('./libprefix_provider.so',inc,1,N,b'ababa',(0,5),2**28,60)
except Unresolved:print('Overflow explicitly refused; exact arbitrary integer fallback positive')
else:raise AssertionError('unchecked triple ticket')
