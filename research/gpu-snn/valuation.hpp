// Finite empirical Bayes policy for repeated requests. Included in the
// study namespace. No CUDA calls and no device or graph identities here.
#pragma once

struct Panel {
    vector<double> observe, future;
    explicit Panel(size_t n):observe(n),future(n){}
};
struct Option {
    size_t action=0;
    double threshold=0, information=0, increment=0, gain=0;
};
// The allocator and the caller must price the same horizon. A paid
// first request initializes a warm profile but supplies no observation.
// spend is supplied by the application: warmups for the legacy path and
// at most work-1 in --auto, which must still return a committed result.
struct WarmScope {
    A first, remaining, budget;
    constexpr WarmScope(A work,A spend):
        first(work>1 && spend!=0 ? 1 : 0),
        remaining(work-first),budget(spend-first){}
    constexpr bool can_observe()const{return budget>0 && remaining>1;}
};
// A single allowed setup call cannot be both cold and informative.
static_assert(!WarmScope(2,1).can_observe() &&
              !WarmScope(3,1).can_observe() &&
              WarmScope(3,2).can_observe() &&
              WarmScope(3,2).remaining==2 &&
              WarmScope(1,0).remaining==1);
struct Policy {
    const vector<Panel>& data;
    vector<size_t> support;
    vector<unsigned char> spent;
    size_t choice;
    double best=0, perfect=0, bound=0, minimum=0, maximum=0;
    explicit Policy(const vector<Panel>& rows, size_t count, size_t cold):
        data(rows),support(rows.size()),spent(count),choice(cold){
        std::iota(support.begin(),support.end(),size_t(0));
    }
    // Make no observation when only selecting from prior evidence. Request
    // times are measured in wall microseconds. The panel's observation and
    // deployment columns are distinct. A plan is a path plus a CTA layout.
    Option step(A remaining,bool can_learn){
        Option next;
        if(support.empty())return next;
        const size_t actions=spent.size();
        const double n=support.size();
        vector<double> cost(actions),probe(actions),regret(actions);
        double oracle=0;
        for(auto i:support){
            auto& row=data[i];
            const double lo=*std::min_element(row.future.begin(),row.future.end());
            oracle+=lo;
            for(size_t a=0;a<actions;a++){
                cost[a]+=row.future[a];
                probe[a]+=row.observe[a];
                regret[a]=std::max(regret[a],row.future[a]-lo);
            }
        }
        choice=std::min_element(cost.begin(),cost.end())-cost.begin();
        best=cost[choice]/n;
        minimum=INFINITY;maximum=0;
        for(auto i:support){
            minimum=std::min(minimum,data[i].future[choice]);
            maximum=std::max(maximum,data[i].future[choice]);
        }
        perfect=std::max(0.,(cost[choice]-oracle)/n);
        bound=*std::min_element(regret.begin(),regret.end());
        if(!can_learn||remaining<=1||!bound||support.size()==1)return next;
        vector<double> below(actions),above(actions);
        // Counterfactual: execute all remaining requests with the best
        // available action. A probe itself produces one requested output.
        // Feedback is the sign of its timing innovation relative to the
        // predictive mean. We model only that bit, never round a duration
        // to an exact scenario. No pseudocounts, thresholds or odds fitted
        // to a winning device. Outcomes with identical signs give no value.
        for(size_t e=0;e<actions;e++){
            if(spent[e])continue;
            const double observed=probe[e]/n;
            const double premium=std::max({0.,observed-best,cost[e]/n-best});
            if((remaining-1)*perfect<=premium)continue;
            std::fill(below.begin(),below.end(),0.);
            std::fill(above.begin(),above.end(),0.);
            size_t yes=0;
            for(auto i:support){
                auto& row=data[i];bool event=row.observe[e]<=observed;
                auto& side=event?below:above;
                yes+=event;
                for(size_t a=0;a<actions;a++)side[a]+=row.future[a];
            }
            if(!yes||yes==support.size())continue;
            double future=(*std::min_element(below.begin(),below.end())+
                           *std::min_element(above.begin(),above.end()))/n;
            double info=std::max(0.,best-future);
            double gain=(remaining-1)*info-premium;
            if(gain>next.gain)next={e,observed,info,premium,gain};
        }
        return next;
    }
    // Forecast the first possible decision of adapt() before deciding
    // whether to buy the operating-point check at all.
    Option after_start(A work,A spend){
        const WarmScope w(work,spend);
        return step(w.remaining,w.can_observe());
    }
    void see(const Option& e,double wall){
        spent[e.action]=true;
        const bool event=wall<=e.threshold;
        auto end=std::remove_if(support.begin(),support.end(),[&](size_t i){
            return (data[i].observe[e.action]<=e.threshold)!=event;
        });
        support.erase(end,support.end());
        require(!support.empty(),"empty posterior");
    }
};

