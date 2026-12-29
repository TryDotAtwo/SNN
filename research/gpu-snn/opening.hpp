// Joint decision over the cost of materializing a frontier and the
// value of its measurements. Prices are cumulative, once per session.
// Only --panel builds every prefix; normal execution buys at most one.
#pragma once
struct Opening {
    vector<double> ready;
    vector<Panel> rows;
    size_t limit=1, width=0;
    unsigned mw=0;
    string expected;
    bool paid=false;

    // A prefix means all local plans and j successive distinct cut points.
    // The initial no-history policy may deliberately keep all work local.
    static size_t initial(const vector<Trial>& local,const Model& m){
        auto same=m.packed?"sync":"gather";
        for(auto& t:local)if(t.name==same)return 0;
        return 1;
    }
    void record(const string& file,const Admission& meta,const Bench& b,
                const vector<Trial>& all,U ticks){
        if(ready.empty()||ready.size()>=all.size()||meta.caps.empty()||meta.key.empty())return;
        for(auto& t:all)if(t.linked&&!t.linked->identity_valid)return;
        string tag,line;
        std::ifstream panel(file);
        unsigned power=0;
        if(!std::getline(panel,line)||!(std::istringstream(line)>>power)||!power||
           !std::getline(panel,tag)||tag!=signature(b,all,ticks,power))return;
        const size_t local=all.size()-ready.size();
        vector<Trial> prefix(all.begin(),all.begin()+local);
        auto fallback=initial(prefix,b.m);
        auto base=signature(b,prefix,ticks,power);
        std::ostringstream out;
        prefix.push_back(all[local]);
        size_t cold=structural_choice(prefix,b.m,ticks);
        if(!fallback){prefix.pop_back();cold=structural_choice(prefix,b.m,ticks);}
        out<<"opening-v1 "<<ready.size()<<' '<<fallback<<' '<<cold<<'\n'
           <<meta.key<<'\n'<<meta.caps<<'\n';
        if(prefix.size()>local)prefix.pop_back();
        for(size_t i=local;i<all.size();++i){
            prefix.push_back(all[i]);
            out<<signature(b,prefix,ticks,power).substr(base.size())<<'\n';
        }
        const string dst=file+".opening",header=out.str();
        std::ifstream old(dst);
        bool append=bool(old);
        if(append){
            string h(header.size(),'\0');
            if(!old.read(h.data(),h.size())||h!=header){
                logrow("OPENING_MISS","earlier_header");
                return;
            }
        }
        old.close();
        std::ofstream prices(dst,std::ios::app);
        if(!append)prices<<header;
        prices<<std::setprecision(17)<<meta.fee;
        for(auto x:ready)prices<<' '<<x;
        prices<<'\n';prices.flush();require(bool(prices),"saving preparation prices");
        logrow("OPENING_SAVED",ready.size(),fallback,cold,meta.fee,ready.front(),ready.back());
    }

    bool choose(const string& path,const Bench& b,const vector<Trial>& local,
                U ticks,U requests,StudyClock::time_point start){
        if(local.empty())return false;
        std::ifstream prices(path+".opening"),panel(path);
        string header,context,caps,tag,x,line;
        size_t k=0,fallback=0,cold=0;
        if(!std::getline(prices,header)||!std::getline(prices,context)||
           !std::getline(prices,caps)||caps.empty()||
           !std::getline(panel,line)||!(std::istringstream(line)>>mw)||!mw||
           !std::getline(panel,tag))return false;
        std::istringstream spec(header);
        if(!(spec>>x>>k>>fallback>>cold)||x!="opening-v1"||!k||k>tag.size()||
           fallback!=initial(local,b.m)||cold>=local.size()+fallback)return false;
        string base=signature(b,local,ticks,mw);
        if(tag.compare(0,base.size(),base)!=0)return false;
        vector<string> suffix(k+1);
        for(size_t j=1;j<=k;j++)
            if(!std::getline(prices,suffix[j])||suffix[j].empty())return false;
        if(tag!=base+suffix.back())return false;
        vector<double> expense(k+1);
        double fee=0;
        size_t n=0;
        while(std::getline(prices,line)){
            std::istringstream values(line);
            double y=0,previous=0;
            if(!(values>>y)||!(y>0&&std::isfinite(y)))return false;
            fee+=y;
            for(size_t j=1;j<=k;++j){
                if(!(values>>y)||!(y>=previous&&y>0&&std::isfinite(y)))return false;
                previous=y;expense[j]+=y;
            }
            if(values>>x)return false;
            ++n;
        }
        if(!prices.eof()||!n)return false;
        for(auto& y:expense)y/=n;
        vector<Panel> full;
        while(std::getline(panel,line)){
            std::istringstream input(line);
            Panel observation(local.size()+k);
            for(auto col:{&observation.observe,&observation.future})
                for(double& y:*col)if(!(input>>y)||!(y>0&&std::isfinite(y)))return false;
            if(input>>x)return false;
            full.push_back(std::move(observation));
        }
        if(!panel.eof()||full.empty())return false;
        double baseline=0;
        for(auto& row:full)baseline+=row.future[cold];
        baseline=expense[fallback]+requests*(baseline/full.size());
        double best=INFINITY;
        size_t winner=0;
        // Price one cold useful call and at most one subsequent
        // information acquisition at this stage. Replan after each
        // observation in adapt(). Use a separate oracle per prefix.
        for(size_t j=0;j<=k;++j){
            auto then=StudyClock::now();
            auto part=full;
            for(auto& r:part){
                r.observe.resize(local.size()+j);r.future.resize(local.size()+j);
            }
            Policy policy(part,local.size()+j,0);
            auto opt=policy.after_start(requests,requests-1);
            double value=std::max(0.,opt.gain-elapsed(then));
            double loss=expense[j]+requests*policy.best-value;
            logrow("MENU",j,expense[j],policy.best,policy.choice,value,loss);
            if(loss<best){winner=j;best=loss;rows=std::move(part);}
        }
        double query=fee/n,read=elapsed(start),gain=baseline-best;
        // Reading this file has already happened. Report it in the total
        // forecast, but do not charge it again to just one of the actions.
        logrow("OPENING",n,full.size(),fallback,winner,baseline,best,gain,query,read,
               gain>0?query/gain:INFINITY);
        if(gain<=query){logrow("OPENING_SKIP","not_amortized");return false;}
        auto then=StudyClock::now();
        Admission now;
        node::checked(cudaGetDeviceCount(&now.n));
        if(now.context(b,local,ticks)!=context||now.limits(now.n)!=caps){
            logrow("OPENING_MISS","graph_devices_or_power");
            return false;
        }
        limit=winner;width=local.size()+winner;
        expected=base+suffix[winner];
        paid=true;
        logrow("OPENING_BUY",limit,width,elapsed(then));
        return true;
    }
    const vector<Panel>* match(const Bench& b,const vector<Trial>& all,U ticks)const{
        if(!paid)return nullptr;
        if(width!=all.size()||signature(b,all,ticks,mw)!=expected){
            logrow("OPENING_MISS","actual_placement");
            return nullptr;
        }
        logrow("OPENING_MATCH",rows.size(),all.size());
        return &rows;
    }
};
