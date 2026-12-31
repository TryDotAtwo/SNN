
import json
from phase72_grounding_source import *
D=tuple(b'XY');N=NumSource(D,45,46,(1,1),(3,1),(1,2),(3,1),(1,2))
A=tuple(sorted(b'ab?-.c'));L=LexicalBank(tuple(sorted((b'a',b'ab',b'b',b'?'))),((4,4,4,4),));G=GateBank(((1,3),),{});B=GapBank(1,A,(1,)*len(A),(1,1),L,G);Q=QuestionSource((B,B,B),(N,N))
# Same exact complete-frame source; longer arbitrary lexical surroundings
# plus ambiguous sign. No fit/stored corpus, full block credit comparison.
w=b'cababa-X?Ybc';m=Meter();E=GapEngine(m);X=QuestionChart(Q,w,E,False,True,m,route='generic')
n=Meter();F0=GapEngine(n);Y=QuestionChart(Q,w,F0,False,True,n)
assert X.stop==Y.stop and Y.route=='digit'and X.credit((F(1),))==Y.credit((F(1),))
print(json.dumps({'status':'PASS','generic_block_cells':m.count['question_block_cells'],'digit_block_cells':n.count['question_block_cells'],'generic_gap_records':m.count['gap_records'],'digit_gap_records':n.count['gap_records'],'raw_bytes':len(w)}))
