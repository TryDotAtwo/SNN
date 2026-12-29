// Direct comparison of execution paths. The single-device program uses
// its own cold structural decision, not a user-selected slow control.
#pragma once
int transport(Bench& b,const vector<Trial>& all,U ticks,U rounds,U warm,double ready,Admission& admission){
    vector<Trial> one,group;
    for(auto& t:all)(t.linked?group:one).push_back(t);
    require(!one.empty()&&!group.empty(),"comparison needs both execution paths");
    Trial a=one.at(structural_choice(one,b.m,ticks));
    Trial d=group.at(structural_choice(group,b.m,ticks));
    auto cold=structural_choice(all,b.m,ticks);
    logrow("TRANSPORT",a.name,a.width,d.name,d.width,ticks,rounds,warm,b.seed,b.m.neurons,ready,
           d.linked->setup,all[cold].name,STRING_STUDY(STUDY_BUILD_ID));
    vector<double> single,multi;
    std::mt19937 random(b.seed);
    vector<int> order{0,1};
    std::ostringstream raw;
    raw<<std::setprecision(12);
    for(int64_t i=-int64_t(warm);i<int64_t(rounds);++i){
        std::shuffle(order.begin(),order.end(),random);
        for(int mode:order){
            auto& path=mode?d:a;
            auto then=StudyClock::now();
            double us=b.run(path,ticks);
            double wall=elapsed(then);
            if(i>=0){
                path.times.push_back(us);
                (mode?multi:single).push_back(wall);
            }
            raw<<"TRANSFER,"<<i<<','<<mode<<','<<us<<','<<wall<<'\n';
        }
    }
    std::cout<<raw.str();
    Last x,y;b.run(a,ticks,&x);b.run(d,ticks,&y);y.compare(x,"distributed_end",true);
    for(int mode:order){
        auto& t=mode?d:a;
        auto& wall=mode?multi:single;
        double gpu=median(t.times),total=median(wall);
        logrow("SERVICE",t.name,gpu,total,ticks*1.e-6*b.m.neurons/total);
    }
    admission.record(d,bool(all[cold].linked),single,multi);
    logrow("TRANSPORT_END",rounds);
    return 0;
}
