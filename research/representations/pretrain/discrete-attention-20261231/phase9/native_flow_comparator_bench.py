from native_flow_bench import data
from native_flow import prepare,baserows
from native_flow_comparator import sourcecat
import json,os
def run(head):
 tr,te=data();B=baserows(tr);D=set(head['mask']);r=head['rate'];X=prepare(tr,B,D);out={}
 for mode in ('source','blend'):
    h=sourcecat(X,r,mode);out[mode]=h
 del X
 Y=prepare(te,B,D)
 for mode,h in out.items():h['eval_gain']=sourcecat(Y,r,mode,model=h['entries'])
 return out
