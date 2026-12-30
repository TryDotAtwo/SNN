# SPDX-License-Identifier: Apache-2.0
"""Commissioned crossed study with a reusable fit-and-infer interface."""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import cupy as cp
from threadpoolctl import threadpool_limits

from device import Device, Bundle, wait
import address, choice, compact_panel, evaluate, learn, reference_panel, service_panel

clock=time.perf_counter


def plain(a):
    if isinstance(a,np.generic): return a.item()
    raise TypeError(str(type(a)))


def save(path,report):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,default=plain,allow_nan=False,sort_keys=True))
    tmp.replace(path)


def show(stage,**kw):
    print(json.dumps(dict(stage=stage,**kw),default=plain,allow_nan=False),flush=True)


class Trained:
    def __init__(self,device,affine,recipe,model):
        self.device=device
        self.affine=affine
        self.recipe=recipe
        self.model=model

    def predict(self,data):
        # The public execution path includes H2D, scaling, projection, the
        # actual population, hidden spike dynamics and the decoded D2H answer.
        a=self.affine
        x=cp.asarray(data,dtype=cp.float32)
        x=learn.encode(x,a)
        z=self.device.job(x,**self.recipe)
        self.device.run(z)
        out=self.device.read(z,self.model)
        if z.j.first: out=out[:,-1:]
        return out.get()


class Study:
    def __init__(self,name,task,seed,device,report,checkpoint):
        self.name=name
        self.task=task
        self.report=report
        self.checkpoint=checkpoint
        self.seed=seed
        self.dev=device
        self.end=task["family"]=="end_class"
        self.classification=task["family"]!="regression"
        self.n=task["ntrain"]
        self.fit=int(task["fit_count"]) if "fit_count" in task else choice.split(self.n)
        # Respect groups instead of splitting one speaker or one mixture pair.
        if "episodes" in task["private"]:
            groups=task["meta"]["train_speakers"]//(1 if self.classification else 2)
            self.fit=(groups-1)*(self.n//groups)
        self.count,self.t,self.d=task["x"].shape
        self.k=task["y"].shape[-1]
        self.emit,self.interval=learn.quantize_time(self.t,self.end)
        self.trainmask=cp.asarray(task["mask"][:self.fit])
        self.testmask=cp.asarray(task["mask"][self.n:])
        self.Y=cp.asarray(task["y"][:self.fit][task["mask"][:self.fit]])
        self.Ytest=cp.asarray(task["y"][self.n:][task["mask"][self.n:]])
        self.labels={}
        self.candidates=[]
        self.best=None
        self.best_key=None
        start=clock()
        self.x,self.affine=learn.design(task["x"],self.fit,seed)
        wait()
        report.update(shape=[self.count,self.t,self.d,self.k],fit=self.fit,
                      validation=self.n-self.fit,test=self.count-self.n,
                      encoder_s=clock()-start,encoder_bytes=int(self.affine.nbytes),
                      emit=self.emit,interval=self.interval,architectures={},rows=[],stream={})

    def fitrows(self,z):
        if self.end: return cp.ascontiguousarray(z[:self.fit,-1])
        return z[:self.fit][self.trainmask]

    def testrows(self,z):
        if self.end: return cp.ascontiguousarray(z[self.n:,-1])
        return z[self.n:][self.testmask]

    def paired(self,row,scores,head):
        if not self.classification: return
        y=self.task["y"][self.n:]
        pred=scores[self.n-self.fit:]
        if self.end:
            hit=pred[:,-1].argmax(-1)==y[:,-1].argmax(-1)
        else:
            use=self.task["mask"][self.n:]
            hit=pred[use].argmax(-1)==y[use].argmax(-1)
        if row["id"]=="compact": self.labels["compact"]=hit
        if row["id"].startswith("connected/"): self.labels[head]=hit
        paired={}
        for key in ("compact",head):
            base=self.labels.get(key)
            if base is None or base is hit: continue
            paired[key]=dict(gain=int((hit&~base).sum()),loss=int((base&~hit).sum()),
                             both_wrong=int((~hit&~base).sum()))
        row["paired"]=paired

    def compact(self):
        scores,trajectory,stats=compact_panel.run(self.name,self.task,self.fit,self.seed)
        row=dict(id="compact",timing=stats,latency_s=stats.get("rollout_first_input_s",stats["first_input_s"]))
        row.update(evaluate.evaluate(self.name,self.task,self.fit,scores,trajectory))
        self.paired(row,scores,"")
        self.report["rows"].append(row)
        self.checkpoint()
        show("compact",task=self.name,val=row["val_loss"],test=row["test_loss"])

    def raw(self):
        # Isolate the trained upper SNN and the shared input projection.
        # The raw control has no local hybrid dynamics. Only ordinary
        # observation-driven quality is compared on closed-loop tasks here.
        x=self.x
        if self.end:
            at=cp.minimum(cp.arange(self.emit,self.t+self.emit,self.emit),self.t)-1
            msg=cp.ascontiguousarray(x.cumsum(1)[:,at])
        else: msg=x
        z=Bundle(message=msg,w=32,n=len(x),slots=msg.shape[1],t=self.t,
                 leak=math.exp(-self.emit/math.sqrt(self.t)))
        models=learn.readouts(self.dev,z,self.fitrows(msg),self.Y,self.fitrows,1,
                              self.seed,self.classification,False)
        score=self.dev.read(z,models["spiking"])[self.fit:].get()
        if self.name in ("forecast","control"):
            truth=self.task["y"][self.n:]
            self.report["raw_upper"]=dict(teacher_mse=float(np.mean((score[self.n-self.fit:]-truth)**2)))
        else:
            self.report["raw_upper"]=evaluate.evaluate(self.name,self.task,self.fit,score)

    def execute(self,recipe):
        wait()
        start=clock()
        z=self.dev.job(self.x,**recipe)
        ready=clock()
        self.dev.run(z)
        wait()
        finish=clock()
        if z.p["mode"]==0:
            z.p["sms_used"]=int(len(np.unique(z["location"][0].get())))
        z.p.update(prepare_s=ready-start,forward_s=finish-ready,
                   slots=z.j.slots,records=z.j.n,logical_packet_bytes=int(z["message"].nbytes),
                   input_bytes=int(self.x.nbytes),job_live_bytes=z.live(),
                   return_packets_per_record=math.ceil(z.j.t/z.j.interval) if z.j.loop else 0,
                   useful_returns_per_record=(z.j.t-1)//z.j.interval if z.j.loop else 0,
                   updates_s=z.j.n*z.j.w*self.dev.areas*z.j.t/(finish-ready))
        return z

    def panel(self,key,recipe,all_heads=True,service=False,pre=None):
        z=pre if pre is not None else self.execute(recipe)
        train=clock()
        width=z.j.width or 1
        models=learn.readouts(self.dev,z,self.fitrows(z["message"]),self.Y,self.fitrows,width,
                              self.seed,self.classification,all_heads)
        wait()
        detail=dict(plan=z.p,fit_heads_s=clock()-train,model_count=len(models),
                    live_after_fit=int(cp.get_default_memory_pool().used_bytes()))
        if all_heads:
            detail["diversity"]=learn.diversity(self.testrows(z["message"]),self.Ytest,
                                                 z.local,self.classification)
        if z["commands"] is not None:
            sampled=z["commands"][:,(z.j.interval//z.j.emit)-1::(z.j.interval//z.j.emit)]
            detail["active_command_fraction"]=float(cp.unpackbits(sampled.copy().view(cp.uint8)).mean())
        self.report["architectures"][key]=detail
        if service:
            small=self.dev.job(self.x[self.fit:self.n],**recipe)
            stream=service_panel.compare(self.dev,small,models["spiking"])
            options={a:stream[a] for a in ("serial_event","ordinary","green")
                     if stream[a].get("exact_match")}
            evidence=dict(cost={a:b["resident_to_host_ns"]/1.e9/small.j.n for a,b in options.items()},
                          switch={a:(b["setup_ns"]+b["release_ns"])/1.e9 for a,b in options.items()})
            stream["decision"]=choice.schedule([evidence],list(options),self.count-self.n,
                                               probes=["extra_burst"])
            self.report["stream"][key]=stream
            del small
        for head,m in models.items():
            wait()
            start=clock()
            out=self.dev.read(z,m)
            scores=out[self.fit:].get()
            read_s=clock()-start
            runner=Trained(self.dev,self.affine,recipe,m)
            sample=self.task["x"][self.fit:self.fit+1]
            start=clock()
            reply=runner.predict(sample)
            latency=clock()-start
            # Guard thresholded dynamics against batch-dependent projection.
            ref=scores[:1,-1:] if self.end else scores[:1]
            delta=float(np.max(np.abs(ref-reply)))
            if delta!=0: raise RuntimeError("single/batch disagreement in "+key+"/"+head)
            closed,extra=evaluate.simulate(self.dev,self.name,self.task,self.fit,self.x,self.affine,recipe,m)
            result=evaluate.evaluate(self.name,self.task,self.fit,scores,closed)
            row=dict(id=key+"/"+head,latency_s=latency,read_batch_s=read_s,
                     first_max_abs_delta=delta,parameters=int(sum(m[q].size for q in ("syn","coeff","stats") if q in m)),
                     model_bytes=int(sum(m[q].nbytes for q in ("syn","coeff","stats") if q in m)),
                     output_bytes=int(reply.nbytes),design_lambda=m.get("lam"),**extra,**result)
            self.paired(row,scores,head)
            if closed is not None:
                row["teacher_latency_s"]=latency
                row["latency_s"]=extra["trajectory_s"]/extra["trajectory_records"]
                row["latency_scope"]="amortized closed trajectory"
            self.report["rows"].append(row)
            self.candidates.append({k:row[k] for k in ("id","val_loss","latency_s")})
            rank=(row["val_loss"],row["latency_s"])
            if self.best is None or rank<self.best_key:
                self.best_key=rank
                self.best=runner
        self.checkpoint()
        show("model",task=self.name,variant=key,heads=len(models),
             rows=len(self.report["rows"]),forward_s=z.p["forward_s"])
        return z,models["spiking"]

    def ensemble(self,width):
        label="warp" if width==1 else "cta"+str(width)
        w=self.dev.w
        common=dict(width=width,emit=self.emit,interval=self.interval,terminal=self.end)
        if label+"_fixed" in self.report["architectures"]:
            # Counts were private volatile GPU state. Rebuild only the features
            # needed to recover the gradient, retaining all measured answers.
            base=self.execute(common)
        else:
            base,_=self.panel(label+"_fixed",common,service=True)
        start=clock()
        inverted=self.dev.weights_for(cp.ones(w,dtype=cp.bool_))
        other=self.execute(dict(common,weights=inverted))
        a,b=self.fitrows(base["message"]),self.fitrows(other["message"])
        local,joint=learn.flags(a,b,self.Y,width)
        wait()
        info=dict(negative_local=int(local.sum())//width,negative_joint=int(joint.sum())//width,
                  differing_assignments=int((local!=joint).sum())//width,
                  switched_synapses_per_expert=width*self.dev.cap[0][0]["return_count"],
                  training_s=clock()-start,alternative_forward_s=other.p["forward_s"])
        self.report.setdefault("adaptation",{})[label]=info
        del a,b,inverted,other
        independent=dict(common,weights=self.dev.weights_for(local))
        if label+"_independent" not in self.report["architectures"]:
            self.panel(label+"_independent",independent)
        if label+"_views" not in self.report["architectures"]:
            self.panel(label+"_views",dict(common,filters=learn.views(w,width,self.t)))
        joint_recipe=dict(common,weights=self.dev.weights_for(joint))
        trained,spike=self.panel(label+"_joint",joint_recipe)
        assignment=learn.specialize(self.fitrows(trained["message"]),
                                    self.fitrows(trained["hidden"]),width)
        info["specialist_channels"]=int(cp.unique(assignment).size)
        del base
        # Controller and receiver are trained on the same observation cut.
        controller=dict(joint_recipe,syn=spike["syn"],assignment=assignment)
        opened,_=self.panel(label+"_open",dict(controller,loop=1),False)
        if not bool(cp.array_equal(opened["message"],trained["message"])):
            raise RuntimeError("communication-only control changed the population")
        info["open_equals_joint"]=True
        replay=opened["commands"][0].copy()
        del opened,trained
        self.panel(label+"_return",dict(controller,loop=2),False)
        self.panel(label+"_replay",dict(controller,loop=3,replay=replay),False)
        self.panel(label+"_dynamic",dict(controller,loop=4))
        # Next nontrivial rate in a geometric search. No optional sweeps.
        slower=2*self.interval
        if slower<self.t:
            self.panel(label+"_return_sparse",dict(controller,loop=2,interval=slower),False)
        # One hardware wave with at most one expert per available SM, for the
        # scale contrast. Actual placements are independently observed.
        small=min(w,self.dev.sms*width)
        if small<w:
            self.panel(label+"_small",dict(common,w=small))
        if width==1:
            self.panel(label+"_deleted",dict(common,drop=True),False)

    def run(self):
        if "reference" not in self.report:
            self.report["reference"]=reference_panel.compare(self.dev,self.x)
            self.checkpoint()
        if self.name=="memory" and "limited" not in self.report: self.report["limited"]=address.limited(self.task)
        if not self.report["rows"]: self.compact()
        if "raw_upper" not in self.report: self.raw()
        if "connected" not in self.report["architectures"]:
            self.panel("connected",dict(width=0,emit=self.emit,interval=self.interval,terminal=self.end))
        widths=self.dev.widths(self.dev.w)
        if not widths: raise RuntimeError("no multi-warp factor fits the archived population")
        # Distinct physical scales with equal-size experts. Each legal divisor
        # is a candidate; add intermediate case only when hardware admits it.
        for width in [1]+widths:
            self.ensemble(width)
            gc.collect()
        remaining=self.count-self.n
        self.report["selected_snn"]=choice.decide(self.candidates,remaining)
        self.report["selected_all"]=choice.decide(self.report["rows"],remaining)
        self.report["selected_test"]=next(row["test"] for row in self.report["rows"]
                                  if row["id"]==self.report["selected_all"]["choice"])
        self.report["used_device_bytes"]=int(cp.get_default_memory_pool().used_bytes())
        self.report["reserved_device_bytes"]=int(cp.get_default_memory_pool().total_bytes())
        self.report["status"]="complete"
        self.checkpoint()
        if self.report.get('restored') and self.report['selected_snn']['choice'] not in {r['id'] for r in self.report['rows'][self.report['restored']['rows']:]}:
            return None  # restored summaries are not checkpoints of private parameters
        return self.best


def run(name,seed,revision,destination):
    start=clock()
    report=dict(task=name,revision=revision,seed=seed,status="preparing",
                versions=dict(numpy=np.__version__,cupy=cp.__version__,
                              runtime=cp.cuda.runtime.runtimeGetVersion(),
                              driver=cp.cuda.runtime.driverGetVersion()))
    def checkpoint():
        report["elapsed_s"]=clock()-start
        save(destination,report)
    device=Device(seed)
    report.update(device=device.constraints)
    before=clock()
    task=evaluate.adapters[name].load(name,seed)
    report.update(source=task["meta"],prepare_task_s=clock()-before,status="in_progress")
    study=Study(name,task,seed,device,report,checkpoint)
    previous=os.environ.get("RESUME_PREFIX")
    if previous and Path(previous).is_file():
        prior=json.loads(Path(previous).read_text())
        assert all(prior[k]==report[k] for k in ("source","task","shape","fit","seed"))
        assert prior["device"]["gpu"]==report["device"]["gpu"]
        allowed={"connected","warp_fixed","warp_independent","warp_views"}
        if set(prior["architectures"])<=allowed:
            for key in ("reference","limited","raw_upper","architectures","rows","stream"):
                if key in prior: report[key]=prior[key]
            report["restored"]=dict(source_revision=prior["revision"],elapsed_s=prior["elapsed_s"],
                rows=len(prior["rows"]),private_predictions_restored=False)
            study.candidates.extend([{k:row[k] for k in ("id","val_loss","latency_s")}
                                      for row in report["rows"] if row["id"]!="compact"])
    checkpoint()
    show("ready",task=name,shape=report["shape"],gpu=device.name)
    trained=study.run()
    show("complete",task=name,rows=len(report["rows"]),seconds=report["elapsed_s"],
         selection=report["selected_all"]["choice"],snn=report["selected_snn"]["choice"])
    return trained


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("task",choices=sorted(evaluate.adapters))
    p.add_argument("--seed",type=int,default=42,help="archived region graph seed")
    p.add_argument("--revision",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    with threadpool_limits(limits=1):
        run(args.task,args.seed,args.revision,args.out)
