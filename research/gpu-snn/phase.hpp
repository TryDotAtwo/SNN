#pragma once
// Included by measure.cu in namespace study. Isolate this audit from
// selection, clocks, and every semantic path in normal execution.
int audit_phase(U ticks,U seed,const char* dest){
    require(ticks>=2 && ticks-1<=(UINT32_MAX>>5) && A(ticks)*portal_lanes<=UINT32_MAX,
            "need a publication, 27-bit tag and 32-bit per-address sums");
    require(portal_lanes<=31,"five-bit count");
    using Moment=relay_timing::Moment;
    Model m;
    require(m.sheets==1&&!m.explicit_graph,"phase audit uses the archived network");
    const auto r=dispatch(true,false);
    Trial plain("stamp",stamp_fn(),r.physical_warps,blocks,1,r.shared);
    Trial phase("phase",phase_fn(),r.physical_warps,blocks,1,r.shared);
    plain.describe();phase.describe();
    require(phase.fits(),"phase diagnostic not resident for this input");
    Bench b(m,seed,1);
    const size_t count=size_t(warps)*64;
    DeviceBuffer<U> buffer(count*(sizeof(Moment)/sizeof(U))+nr);
    // Count-only control: identical input and power limit. The two
    // independently scheduled runs need not have identical spike trains.
    if(plain.fits()){
        double t=b.run(plain,ticks);
        logrow("CONTROL",seed,ticks,t);
        b.report_delivery(ticks);
    }
    double us=b.run(phase,ticks,nullptr,buffer.data);
    vector<Moment> rows(count);
    vector<U> sent(nr);
    CUDA(cudaMemcpy(rows.data(),buffer.data,count*sizeof(Moment),cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(sent.data(),buffer.data+count*(sizeof(Moment)/sizeof(U)),nr*sizeof(U),cudaMemcpyDeviceToHost));
    std::ofstream out(dest);
    require(bool(out),"cannot create phase observation file");
    out<<"ticks,seed,src,dst,remote,fresh,held,empty,regress,sent,distinct,used,on_time,same_step,future,peak_gen,peak_tick,peak_count,max_age\n";
    A arcs=0,remote_count=0;
    for(int w=0;w<warps;++w){
        const U* p=m.plan.data()+w*plan_stride;
        for(int lane=0;lane<64;++lane){
            const U route=p[4+lane];
            if(!route)continue;
            const bool remote=route&remote_flag;
            const U src=((route>>route_slot_shift)&route_slot_limit)+(remote?0:p[2]);
            const auto& x=rows[size_t(w)*64+lane];
            require(src<nr&&A(x.fresh)+x.held+x.empty+x.regress==ticks,"packet tags");
            require(A(x.on_time)+x.same_step+x.future<=x.used_spikes&&
                    x.peak_tick<ticks&&x.peak_gen<ticks&&x.peak_count<=portal_lanes&&
                    bool(x.peak_count)==bool(x.used_spikes)&&(!x.peak_count||x.peak_gen>0),
                    "phase fields");
            if(!x.regress)
                require(x.distinct_spikes<=sent[src]&&x.distinct_spikes<=x.used_spikes&&
                        x.fresh<ticks,"monotone tag sequence");
            U unassigned=route&route_multiplier_mask;
            for(U r=0;r<(p[0]&255);++r){
                U bit=U(1)<<(r*current_bits);
                if(!(unassigned&bit))continue;
                unassigned^=bit;
                const U dst=p[1]+r;
                require(dst<nr&&m.g.warp[dst]==w&&
                        (m.g.block[src]!=m.g.block[dst])==remote,"edge endpoint");
                ++arcs;remote_count+=remote;
                out<<ticks<<','<<seed<<','<<src<<','<<dst<<','<<int(remote)<<','
                   <<x.fresh<<','<<x.held<<','<<x.empty<<','<<x.regress<<','
                   <<sent[src]<<','<<x.distinct_spikes<<','<<x.used_spikes<<','
                   <<x.on_time<<','<<x.same_step<<','<<x.future<<','
                   <<x.peak_gen<<','<<x.peak_tick<<','<<x.peak_count<<','<<x.max_age<<'\n';
            }
            require(!unassigned,"undecoded destination");
        }
    }
    out.close();
    require(bool(out)&&arcs==m.arcs&&remote_count==m.remote,"phase arc accounting");
    logrow("PHASE",seed,ticks,us,arcs,remote_count);
    return 0;
}
