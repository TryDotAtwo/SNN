# SPDX-License-Identifier: Apache-2.0
"""Equal-size hybrid assemblies with optional global edges and causal returns."""
import gc
import math
from time import perf_counter as clock

import cupy as cp
import numpy as np

from device import wait
from device2 import Array
from auto import Plan
from matrix import Study, show
import choice, learn, evaluate, reference_panel, service_panel, evolve2, head2
from summarize2 import summarize


class Deployment(Plan):
    def predict(self,data,*,history=(),probes=(),observe=None):
        # Only an independent producer with a spiking head admits the service
        # schedules. A barrier-dependent policy must run its exact joint plan.
        if (self.recipe.get("link")!="local" or self.recipe.get("loop") or
                self.model["kind"]!=3):
            history=()
        return super().predict(data,history=history,probes=probes,observe=observe)


class Trial(Study):
    def configure(self,requested=None,metric=None,max_loss=None,require_spikes=False):
        self.w=self.dev.population(requested)
        self.sizes=[1]+self.dev.widths(self.w)
        self.max_loss=max_loss
        self.metric=metric
        self.require_spikes=require_spikes
        self.archive=self.name is not None
        self.report.update(warps=self.w,cells=self.w*self.dev.areas,widths=self.sizes,
                           initial_decay=self.dev.decay,genetics={},structure={},feedback={})
        self.recipes={}
        self.best_key=None
        self.best=None
        self.target_clock=math.exp(-math.sqrt(self.emit/self.t))
        self.candidates=[]
        self.baseline_hits={}

    def recipe(self,width,link="local",**extra):
        return dict(w=self.w,width=width,emit=self.emit,interval=self.interval,
                    terminal=self.end,link=link,leak=self.target_clock,**extra)

    def execute(self,recipe):
        z=super().execute(recipe)
        period=z.j.interval
        packets=((z.j.t-1)//period)*min(32,z.p["experts"]) if z.j.loop else 0
        z.p.update(return_packets_per_record=packets,
                   return_bytes_per_record=4*32*((z.j.t-1)//period) if z.j.loop else 0,
                   model_weight_bytes=int(z["weights"].nbytes),
                   allocated_device_bytes=int(cp.get_default_memory_pool().used_bytes()))
        return z

    def validation(self,scores):
        y=self.task["y"][self.fit:]
        mask=self.task["mask"][self.fit:]
        if self.end: y,mask,scores=y[:,-1:],mask[:,-1:],scores[:,-1:]
        if self.metric is not None:
            return float(self.metric(y,scores,mask))
        if self.classification:
            return float(np.mean(y[mask].argmax(-1)!=scores[mask].argmax(-1)))
        return float(np.mean((y[mask].astype(float)-scores[mask])**2))

    def score(self,tag,width,recipe,z,kind,*,use=None,deploy=True,source=None):
        name=f"{tag}/{width}"
        start=clock()
        model=use if use is not None else head2.model(self,z,width,kind)
        wait()
        fit=clock()-start
        runner=Deployment(self.dev,self.affine,recipe,model)
        runner.shape=(self.t,self.d)
        runner.name=name
        start=clock()
        out=self.dev.read(z,model)
        scores=out[self.fit:].get()
        read_s=clock()-start
        # No data staging in this clock. Includes host features to host answer.
        sample=self.task["x"][self.fit:self.fit+1]
        start=clock()
        reply=runner.predict(sample)
        latency=clock()-start
        ref=scores[:1,-1:] if self.end else scores[:1]
        delta=float(np.max(np.abs(reply-ref)))
        if delta!=0: raise RuntimeError(f"single-batch discrepancy {name} {delta}")
        closed=None
        extra={}
        if self.archive:
            closed,extra=evaluate.simulate(self.dev,self.name,self.task,self.fit,
                                            self.x,self.affine,recipe,model)
            metrics=evaluate.evaluate(self.name,self.task,self.fit,scores,closed)
            if closed is not None:
                # Also price one trajectory, rather than mixing batch yield
                # with the first completed trajectory of the compact model.
                one=dict(self.task,x=sample)
                _,single=evaluate.simulate(self.dev,self.name,one,0,self.x[self.fit:self.fit+1],
                                           self.affine,recipe,model)
                extra.update(teacher_latency_s=latency,
                             single_trajectory_s=single["trajectory_s"])
                latency=single["trajectory_s"]
        else:
            metrics=dict(val_loss=self.validation(scores))
        fitmeta={k:v for k,v in model.items() if k not in ("syn","coeff")}
        row=dict(id=name,width=width,variant=tag,deploy=deploy,latency_s=latency,
                 train_head_s=fit,first_max_abs_delta=delta,head=kind,head_stats=fitmeta,
                 read_batch_s=read_s,output_bytes=int(reply.nbytes),
                 head_bytes=sum(int(v.nbytes) for v in model.values() if hasattr(v,"data") and isinstance(v,cp.ndarray)),
                 trajectory_source=source or name,**extra,**metrics)
        if self.archive and self.classification:
            pred=scores[self.n-self.fit:]
            truth=self.task["y"][self.n:]
            mask=self.task["mask"][self.n:]
            hit=(pred[:,-1].argmax(-1)==truth[:,-1].argmax(-1) if self.end else
                 pred[mask].argmax(-1)==truth[mask].argmax(-1))
            paired={}
            for key in ("connected/0",f"baseline/{width}",f"full_open/{width}"):
                if key in self.baseline_hits:
                    base=self.baseline_hits[key]
                    paired[key]=dict(gained=int((hit&~base).sum()),lost=int((~hit&base).sum()),
                                     shared_misses=int((~hit&~base).sum()))
            if tag in ("connected","baseline","full_open"): self.baseline_hits[name]=hit
            row["paired_frame_correctness"]=paired
        self.report["rows"].append(row)
        if name not in self.report["architectures"]:
            self.report["architectures"][name]=dict(plan=z.p) if source is None else dict(reused=source)
        if deploy and (not self.require_spikes or model["kind"]==3):
            candidate={k:row[k] for k in ("id","val_loss","latency_s")}
            self.candidates.append(candidate)
            loss=row["val_loss"]
            if math.isfinite(loss) and (self.max_loss is None or loss<=self.max_loss):
                key=(loss,latency,name) if self.max_loss is None else (latency,loss,name)
                if self.best_key is None or key<self.best_key:
                    self.best_key=key
                    self.best=runner
        return model

    def diversity(self,z,width):
        if not self.archive: return None
        a=self.fitrows(z["message"])
        _,vote,best=learn.local_models(a,self.Y,width)
        return learn.diversity(self.testrows(z["message"]),self.Ytest,
                               (vote,width,best),self.classification)

    def finish_section(self,key):
        self.report.setdefault("finished",[]).append(str(key))
        self.report["status"]="in_progress"
        self.checkpoint()
        if self.archive:
            show("section",task=self.name,section=str(key),rows=len(self.report["rows"]),
                 elapsed_s=self.report.get("elapsed_s"))

    def controls(self):
        if self.archive:
            self.report["reference"]=reference_panel.compare(self.dev,self.x)
            self.compact()
            self.report["rows"][-1].update(variant="compact",width=0,deploy=True)
            r=dict(self.recipe(0,"archive"),w=self.dev.w)
            z=self.execute(r)
            self.score("archive",0,r,z,"ring",deploy=False)
            del z
        r=self.recipe(0,"connected")
        z=self.execute(r)
        self.score("connected",0,r,z,"ring")
        if not self.require_spikes:
            self.score("connected_linear",0,r,z,"linear",source="connected/0")
        self.score("connected_upper",0,r,z,"upper",source="connected/0")
        self.score("connected_hierarchy",0,r,z,"hierarchy",source="connected/0")
        self.finish_section("controls")

    def ensemble(self,width):
        key=str(width)
        r=self.recipe(width)
        z=self.execute(r)
        self.score("baseline",width,r,z,"ring")
        if not self.require_spikes:
            self.score("linear",width,r,z,"linear",source=f"baseline/{width}")
        self.score("upper",width,r,z,"upper",source=f"baseline/{width}")
        hier=self.score("hierarchy",width,r,z,"hierarchy",source=f"baseline/{width}")
        if self.archive:
            self.report["architectures"][f"baseline/{width}"]["diversity"]=self.diversity(z,width)
            if z.p["mode"]==0:
                small=self.dev.job(self.x[self.fit:self.n],**r)
                burst=service_panel.compare(self.dev,small,hier)
                options={a:burst[a] for a in ("serial_event","ordinary","green")
                         if burst[a].get("exact_match")}
                evidence=dict(cost={a:b["resident_to_host_ns"]/1e9/small.j.n for a,b in options.items()},
                              switch={a:(b["setup_ns"]+b["release_ns"])/1e9 for a,b in options.items()})
                burst["decision"]=choice.schedule([evidence],list(options),self.count-self.n,
                                                   probes=["extra_burst"])
                self.report["stream"][key]=burst
                del small
        if width<self.w:
            start=clock()
            donors,detail=evolve2.bridges(self,z,width)
            detail["seconds"]=clock()-start
            self.report["structure"][key]=detail
        genes,gen=evolve2.population(self,z,r)
        self.report["genetics"][key]=gen
        del z
        for tag in ("local","marginal","evolution"):
            rr=dict(r,**evolve2.express(self.dev,genes[tag]))
            z=self.execute(rr)
            self.score(tag,width,rr,z,"ring")
            if self.archive:
                self.report["architectures"][f"{tag}/{width}"]["diversity"]=self.diversity(z,width)
            if tag=="evolution":
                self.score("evolved_tree",width,rr,z,"hierarchy",source=f"evolution/{width}")
            del z
        # The same evolved CUDA parameters transfer to connected, sparse and
        # learned graphs. Grouping for the readout and CTA remains identical.
        transferred=dict(rr,link="connected")
        z=self.execute(transferred)
        self.score("connected_transfer",width,transferred,z,"hierarchy")
        del z
        if width==self.w:
            self.finish_section(key)
            return
        for link in ("sparse","learned","dense"):
            graph=dict(r,link=link,donors=donors if link=="learned" else None)
            z=self.execute(graph)
            self.score(link,width,graph,z,"ring")
            del z
        full=dict(rr,link="learned",donors=donors)
        z=self.execute(full)
        core=self.score("combined",width,full,z,"hierarchy")
        if self.interval>=self.t:
            self.report["feedback"][key]=dict(reason="no subsequent tick")
            self.finish_section(key)
            return
        info={}
        self.report["feedback"][key]=info
        for period in (self.interval,2*self.interval):
            if period>=self.t: continue
            ctrl,detail=head2.controller(self,z,width,core,period)
            info[str(period)]=detail
            modes=[("full_open",1),("full",2),("wrong_address",3),("wrong_content",4)]
            if period!=self.interval:
                modes=[("full_sparse",2)]
            first=None
            for tag,mode in modes:
                if not self.archive and mode!=2: continue
                act=dict(full,loop=mode,syn=ctrl,interval=period)
                other=self.execute(act)
                if mode==1 and not bool(cp.array_equal(other["message"],z["message"])):
                    raise RuntimeError("communication-only return affected local spikes")
                # No metric gets to fit a decoder on validation or test data.
                # First use the same frozen readout to isolate causal effects.
                self.score(tag,width,act,other,"hierarchy",use=core,deploy=mode==2)
                details=self.report["architectures"][f"{tag}/{width}"]
                changes=other["message"]!=z["message"]
                details["changed_fraction"]=float(changes.mean())
                cut=period//self.emit
                if bool(changes[:,:cut].any()): raise RuntimeError("noncausal command")
                words=other["commands"][:,cut-1:other.j.slots-1:cut]
                valid=words!=np.uint32(0xffffffff)
                details["address_count"]=int(cp.unique(words[valid]>>1).size)
                details["positive_fraction"]=float((words[valid]&1).mean())
                if mode==1: first=words[:,0].copy()
                if first is not None and mode!=1:
                    initial=words[:,0]
                    if mode==3:
                        expected=cp.where(first==np.uint32(0xffffffff),first,
                                          ((((first>>1)+1)%(self.w//width))<<1)|(first&1))
                    elif mode==4:
                        expected=cp.where(first==np.uint32(0xffffffff),first,first^1)
                    else: expected=first
                    if not bool(cp.array_equal(initial,expected)):
                        raise RuntimeError("initial command control mismatch")
                    details["first_command_control"]=True
                if mode==2 and period==self.interval:
                    start=clock()
                    refit=head2.decoder(self,other,core["syn"])
                    wait()
                    duration=clock()-start
                    self.score("readapt",width,act,other,"hierarchy",use=refit,
                               source=f"{tag}/{width}")
                    self.report["rows"][-1]["train_head_s"]=duration
                del other,words,changes,valid
        self.finish_section(key)

    def run(self):
        done=set(self.report.get("finished",()))
        if "controls" not in done:
            self.controls()
        for width in self.sizes:
            if str(width) in done: continue
            self.ensemble(width)
            gc.collect()
        self.report["active_gpu_bytes_after"]=int(cp.get_default_memory_pool().used_bytes())
        self.report["reserved_gpu_bytes_after"]=int(cp.get_default_memory_pool().total_bytes())
        self.report["status"]="complete"
        if self.archive:
            self.report["summary"]=summarize(self.report)
            rows=[row for row in self.report["rows"] if row["deploy"] and row["variant"]!="compact"]
            # Expose only the information available at the time of choice.
            candidates=[{k:r[k] for k in ("id","val_loss","latency_s")} for r in rows]
            self.report["selected_snn"]=choice.decide(candidates,self.count-self.n)
        self.checkpoint()
        return self.best


def fit(x,y,*,family,seed,mask=None,max_loss=None,metric=None,require_spikes=False,
        device=None,fit_count=None,warps=None):
    """Fit on new arrays. No task name, test examples or GPU model switch.

    Input shape [record,tick,feature], y [record,tick,output]. metric returns
    a validation loss for (y,scores,mask). Pass ordered groups and a fit cut
    to avoid splitting entities. For model-based control supply an explicit
    validation loss. Timing in this entry point is for observed-input prediction.
    """
    x=np.ascontiguousarray(x,dtype=np.float32)
    y=np.ascontiguousarray(y,dtype=np.float32)
    if family not in {"end_class","step_class","regression"}: raise ValueError("family")
    if x.ndim!=3 or y.ndim!=3 or x.shape[:2]!=y.shape[:2] or not x.size or not y.size:
        raise ValueError("need matching record,tick axes")
    n=len(x)
    if mask is None:
        mask=np.ones(x.shape[:2],bool)
        if family=="end_class": mask[:,:-1]=False
    mask=np.asarray(mask,dtype=bool)
    if mask.shape!=x.shape[:2] or not mask.any(1).all(): raise ValueError("mask")
    if family=="end_class" and (mask[:,:-1].any() or not mask[:,-1].all()):
        raise ValueError("one terminal target")
    data=dict(x=x,y=y,mask=mask,ntrain=n,private={},family=family)
    if fit_count is not None:
        if not 2<=fit_count<n: raise ValueError("fit_count")
        data["fit_count"]=int(fit_count)
    start=clock()
    trainer=Trial(None,data,seed,device or Array(seed),{},lambda:None)
    trainer.configure(warps,metric,max_loss,require_spikes)
    best=trainer.run()
    if best is None: raise ValueError("no plan meets the validation contract")
    best.evidence=trainer.candidates
    best.fit_seconds=clock()-start
    return best
