#pragma once
#include "decision.hpp"
vector<Trial> plans(const Bench& b) {
    auto& d=runner().device;
    vector<Trial> all;
    auto add=[&](string path,const void* kernel,bool bias_shared=true){
        // No timing or scoring eliminates widths or selects a candidate.
        for(int w=1;w<=d.maxThreadsPerBlock/d.warpSize;w++){
            Trial t(path,kernel,w,(warps+w-1)/w,1,bias_shared?size_t(2)*tiles*d.warpSize*w*sizeof(U):0);
            if(t.fits()){t.describe();all.push_back(t);}
        }
    };
    if(b.m.packed){
        add("sync",sync_fn());
        add("regs",regs_fn(),false);
        add("lanes",lanes_fn());
    }
    if(b.outgoing)add("push",push_fn());
    if(b.incoming){
        add("gather",gather_fn());
        add("paged",paged_fn());
    }
    return all;
}

// In the absence of matched evidence, minimize an explicit structural
// objective, not a fabricated distribution over kernel runtimes. Count
// global payload words per step before cache hits or transaction rounding,
// with all non-empty source counts active. Resident local state is omitted.
// Then prefer less launch-local storage per thread, fewer warps on the
// busiest SM under balanced placement, fewer CTAs and less shared memory.
// No candidate is removed from the empirical model by this ordering.
auto structural(const Trial& t,const Model& m,U ticks){
    A route=nr+m.slots;
    if(t.name=="gather"||t.name=="paged")route=nr+2*nr+2*m.unique;
    if(t.name=="push")route=nr+2*nr+3*m.unique;
    A extra=t.name=="paged"?(A(ticks)-1)*(A(weight_stride+plan_stride)*warps+4*total_cells):0;
    auto busy=((t.ctas+t.cfg.sms-1)/t.cfg.sms)*t.width;
    return std::make_tuple(A(ticks)*route+extra,t.cfg.local_bytes,busy,t.ctas,t.shared);
}
size_t structural_choice(const vector<Trial>& all,const Model& m,U ticks,const string& family=""){
    size_t a=all.size();
    for(size_t j=0;j<all.size();j++){
        if(!family.empty()&&all[j].name!=family)continue;
        if(a==all.size()||structural(all[j],m,ticks)<structural(all[a],m,ticks))a=j;
    }
    require(a<all.size(),"no executable plan");
    return a;
}
struct Decision {
    size_t action;
    vector<double> device;
    double wall=0;
};

Decision adapt(Bench& b,const vector<Trial>& all,U ticks,A work,A spend,const string& path){
    auto start=StudyClock::now();
    auto cold=structural_choice(all,b.m,ticks);
    auto rows=history(path,b,all,ticks);
    Policy policy(rows,all.size(),cold);
    Decision result{cold,{},0};
    double overhead=0,filter=0;
    std::ostringstream trail;
    trail<<std::setprecision(12);
    for(;;){
        auto then=StudyClock::now();
        auto opt=policy.step(work,spend>0);
        result.action=policy.choice;
        auto& incumbent=all[policy.choice];
        auto& probe=all[opt.action];
        trail<<"DECIDE,"<<work<<','<<policy.support.size()<<','<<incumbent.name<<','<<incumbent.width
             <<','<<policy.best<<','<<policy.minimum<<','<<policy.maximum<<','<<policy.perfect<<','<<policy.bound
             <<','<<(opt.gain>0?probe.name:"none")<<','<<(opt.gain>0?probe.width:0)<<','<<opt.information
             <<','<<opt.increment<<','<<opt.gain;
        // All paths already exist in this executable. Setup, memory and
        // transfers are common sunk costs. There is no compilation, second
        // rental, or extra request for this action. Charge another decision
        // at the slowest measured duration in this invocation (including
        // previous filtering and recording). The actual bill is reported.
        overhead=std::max(overhead,elapsed(then)+filter);
        trail<<','<<overhead<<'\n';
        if(opt.gain<=overhead)break;
        auto at=StudyClock::now();
        auto us=b.run(probe,ticks);
        double wall=elapsed(at);
        at=StudyClock::now();
        result.device.push_back(us);result.wall+=wall;
        --work;--spend;
        policy.see(opt,wall);
        trail<<"OBSERVE,"<<probe.name<<','<<probe.width<<','<<opt.threshold<<','<<wall<<','
             <<us<<','<<policy.support.size()<<'\n';
        filter=elapsed(at);
    }
    std::cout<<trail.str();
    logrow("SELECT",all[result.action].name,all[result.action].width,rows.size(),
           result.device.size(),elapsed(start)-result.wall);
    return result;
}

// Separate research question: for one fixed function, what does each
// change of arithmetic, storage, width or delivery cost? Collect two
// independent random permutations per panel. Observe at most one call
// per plan in the first permutation. Never score it as its future time.
int compare_layouts(Bench& b,vector<Trial>& all,U ticks,U count,const string& path) {
    const unsigned mw=power_limit();
    string key=signature(b,all,ticks,mw);
    std::ifstream old(path);
    if(old){
        string header;
        require(bool(std::getline(old,header))&&header==key,"use another evidence file for a different experiment");
    }
    const bool append=bool(old);
    old.close();
    std::ofstream out(path,std::ios::app);
    require(bool(out),"cannot create evidence");
    if(!append)out<<key<<'\n';
    out<<std::setprecision(17);
    logrow("PANEL_BEGIN",ticks,b.seed,all.size(),mw,STRING_STUDY(STUDY_BUILD_ID));
    std::mt19937 random(b.seed);
    vector<size_t> order(all.size());
    std::iota(order.begin(),order.end(),0);
    // Every measured action must be numerically admissible for this input.
    // Make one reference comparison per distinct launch; this is not part
    // of the ordinary selection path.
    Last answer;
    for(auto& t:all){
        Last z;b.run(t,ticks,&z);
        if(answer.s.empty())answer=std::move(z);
        else z.compare(answer,t.name+"_"+std::to_string(t.width),true);
    }
    for(U i=0;i<count;++i){
        Panel row(all.size());
        std::ostringstream lines;lines<<std::setprecision(12);
        for(int phase=0;phase<2;phase++){
            std::shuffle(order.begin(),order.end(),random);
            auto& v=phase?row.future:row.observe;
            for(size_t j:order) {
                auto& t=all[j];
                auto start=StudyClock::now();
                auto us=b.run(t,ticks);
                v[j]=elapsed(start);
                lines<<"PAIRED,"<<i<<','<<phase<<','<<j<<','<<t.name<<','<<t.width<<','<<us<<','<<v[j]<<'\n';
            }
        }
        for(auto v:{&row.observe,&row.future})for(double x:*v)out<<x<<' ';
        out<<'\n';out.flush();
        require(bool(out),"cannot store paired timings");
        std::cout<<lines.str();
    }
    logrow("PANEL_END",count);
    return 0;
}

int check_prefixes(Bench& b,const vector<Trial>& all,U ticks){
    vector<size_t> reps;
    std::set<string> seen;
    for(auto& t:all)if(seen.insert(t.name).second)reps.push_back(structural_choice(all,b.m,ticks,t.name));
    A firing=0;
    reference(b.m,b.hostw,ticks,[&](U step,const Last& ref){
        firing+=std::accumulate(ref.s.begin(),ref.s.end(),A(0));
        for(auto j:reps){
            Last z;
            b.run(all[j],step,&z);
            if(z.s!=ref.s||z.v!=ref.v)
                z.compare(ref,all[j].name+"_step"+std::to_string(step),true);
        }
    });
    for(auto j:reps)logrow("TRAJECTORY",all[j].name,all[j].width,ticks,ticks*A(total_cells),firing,0,0);
    return 0;
}
