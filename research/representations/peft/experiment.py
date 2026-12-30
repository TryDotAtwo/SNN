"""Fit on train, choose length on validation, optionally evaluate frozen plans."""
import argparse
from pathlib import Path
import torch
from corpus import event,memory,sync_time
from moves import Grid,Cache,Layout,fit,partition,evaluate,frontier,split_retry,FAMILIES


def actions(stats):
    for name,fams,bias in (
        ("axis",(0,1),False), ("second",(2,3),False), ("sparse",(0,1,2,3),False),
        ("null",(4,),False), ("union",(0,1,2,3,4),False),
        ("joint",tuple(range(len(FAMILIES))),False),("bias",(),True),
        ("bias_joint",tuple(range(len(FAMILIES))),True)):
        yield name,stats.plan(fams,bias)


def describe(p):
    return dict(shape={key:int((p.kind==i).sum()) for i,key in enumerate(FAMILIES)},
                bias=int(p.bias.count_nonzero()),gain=float(p.gain.double().sum()))


def output(root, collection, params, device, workspace, do_test):
    t = sync_time()
    g = Grid.from_weight(torch.load(root/"head.pt",mmap=True,weights_only=True,map_location="cpu"),
                         params.bits,device)
    cache = root/collection
    out = Path(params.result)
    out.mkdir(exist_ok=True,parents=True)
    run = dict(data=collection,prefix=str(root),bits=params.bits)
    event("grid",**run,bytes=g.nbytes,setup=sync_time()-t)
    if not do_test:
        train = Cache.load(cache,"train",device)
        t0 = sync_time()
        stats,layout,loss = fit(g,train,workspace=workspace)
        fit_s = sync_time()-t0
        event("fit",**run,layout=vars(layout),nll=loss,fit_s=fit_s,elapsed=sync_time()-t,**memory())
        del train
        valid = Cache.load(cache,"validation",device)
        t0 = sync_time()
        layout = Layout.choose(g,len(valid),workspace=workspace)
        lz,true = split_retry(lambda l: partition(g,valid,l),layout)
        vbase = float((lz-true).double().mean())
        event("base",**run,valid=vbase,seconds=sync_time()-t0)
        for name,plan in actions(stats):
            start = sync_time()
            selected,k,change,possible = split_retry(
                lambda l: frontier(g,valid,l,lz,plan,params.slots),layout)
            tscan = sync_time()
            loss = float(evaluate(g,valid,layout,selected).double().mean()) if k else vbase
            event("plan",**run,name=name,valid=loss,frontier=vbase+change,slots=k,
                  eligible=possible,select_s=tscan-start,elapsed=sync_time()-t,
                  **describe(selected),**memory())
            torch.save(vars(selected),out/(name+".pt"))
    else:
        from moves import Plan
        test = Cache.load(cache,"test",device)
        layout = Layout.choose(g,len(test),workspace=workspace)
        for name in do_test:
            p = None if name=="base" else Plan(**torch.load(out/(name+".pt"),map_location=device,
                                                          weights_only=True))
            start = sync_time()
            per = evaluate(g,test,layout,p)
            event("test",**run,name=name,nll=float(per.double().mean()),seconds=sync_time()-start,**memory())
            torch.save(per.cpu(),out/(name+".loss"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("data")
    ap.add_argument("result")
    ap.add_argument("--bits",type=int,required=True)
    ap.add_argument("--slots",type=int)
    ap.add_argument("--workspace",type=int)
    ap.add_argument("--test",nargs="+")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output(args.root,args.data,args,device,args.workspace,args.test)
