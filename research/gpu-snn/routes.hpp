// The arithmetic contract is the existing per-warp population. Repetition
// changes the input size only when explicitly requested. SNN_ARCS always
// names the complete labelled graph, including any inter-sheet arcs.
#pragma once

const char* setting(const char* name){
    const char* x=std::getenv(name);
    return x&&*x ? x : nullptr;
}
U natural(const char* arg);
struct Routes {
    region_graph::Graph g{};
    int sheets=1;
    U regions=nr,neurons=total_cells,idbits=0;
    vector<U> plan=vector<U>(plan_words),clock_plan,incoming,outgoing;
    vector<vector<int>> rows;
    bool packed=true, exact_input=false, explicit_graph=false;
    A unique=0, push_words=0, slots=0, max_in=0, max_out=0;
    A connected=0;
    string identity;

    // Bits for the source or destination identity depend on the input.
    // Split a run longer than the remaining field can represent.
    vector<U> csr(const vector<vector<int>>& lists) const {
        const size_t cap=size_t(1)<<(32-idbits);
        vector<U> z(regions+1);
        for(U i=0;i<regions;i++){
            z[i]=U(z.size());
            auto& row=lists[i];
            for(size_t j=0;j<row.size();){
                size_t to=j+1;
                while(to<row.size()&&row[to]==row[j]&&to-j<cap)to++;
                require(z.size()<UINT32_MAX,"CSR offset range");
                z.push_back(U(row[j])|(U(to-j-1)<<idbits));
                j=to;
            }
        }
        z[regions]=U(z.size());
        return z;
    }

    // Iterative Kosaraju. The local regions are internally strongly
    // connected under the synthetic generator, including the two bridges.
    void components(const vector<vector<int>>& forward){
        vector<size_t> next(regions);vector<int> order,q;
        vector<char> seen(regions);
        for(U i=0;i<regions;i++)if(!seen[i]){
            q.push_back(int(i));seen[i]=1;
            while(!q.empty()){
                int j=q.back();
                if(size_t(next[j])==forward[j].size()){
                    order.push_back(j);q.pop_back();continue;
                }
                int v=forward[j][next[j]++];
                if(!seen[v]){seen[v]=1;q.push_back(v);}
            }
        }
        std::fill(seen.begin(),seen.end(),0);
        U parts=0;
        for(auto it=order.rbegin();it!=order.rend();++it)if(!seen[*it]){
            A size=0;++parts;
            q.clear();q.push_back(*it);seen[*it]=1;
            for(size_t i=0;i<q.size();++i){
                int j=q[i];size+=g.size[j%nr];
                for(int v:rows[j])if(!seen[v]){seen[v]=1;q.push_back(v);}
            }
            connected=std::max(connected,size);
        }
        logrow("ROI_SCC",parts,connected,neurons);
    }

    void input(bool exact){
        exact_input=exact;
        auto file=setting("SNN_ARCS");
        auto owner=setting("SNN_GROUPS");
        auto count=setting("SNN_SHEETS");
        require(exact||(!file&&!owner&&!count),"custom networks require a clocked execution mode");
        U k=count?natural(count):1;
        // The archived host side uses signed 32-bit cell offsets.
        require(k&&k<=U(INT_MAX/total_cells),"network exceeds signed cell index range");
        sheets=int(k);neurons=k*total_cells;regions=k*nr;
        idbits=32-__builtin_clz(regions-1);
        require(idbits<=29,"route label range");
        rows.resize(regions);
        explicit_graph=file!=nullptr;
        if(!file)g=region_graph::build_matched();
        else{
            std::ifstream f(file);
            require(f.good(),"cannot read SNN_ARCS");
            string line;
            while(std::getline(f,line)){
                std::istringstream in(line);in>>std::ws;
                if(in.eof())continue;
                A s,t;string rest;
                require((in>>s>>t)&&s<regions&&t<regions&&!(in>>rest),"invalid SNN_ARCS record");
                rows[t].push_back(int(s));
            }
            require(f.eof(),"reading SNN_ARCS");
        }
        if(file||owner){
            std::ifstream stream;
            if(owner){stream.open(owner);require(stream.good(),"cannot read SNN_GROUPS");}
            int i=0;
            for(int w=0;w<warps;w++){
                if(w%block_warps==0)g.block_roi_start[w/block_warps]=i;
                // Balanced contiguous partition, unless the input defines
                // neuron ownership explicitly. Ownership changes the model.
                int r=int((A(w+1)*nr)/warps)-i;
                if(owner)require(bool(stream>>r),"incomplete SNN_GROUPS");
                require(r>=1&&r<=3&&r<=int(nr)-i&&tiles%r==0&&pairs>=r,"unsupported local cell partition");
                for(int j=i;j<i+r;j++)g.block[j]=w/block_warps;
                region_graph::matched_detail::assign_warp(g,w,r,i);
            }
            string rest;
            require(i==int(nr)&&(!owner||!(stream>>rest)),"SNN_GROUPS length or sum");
            g.warp_roi_start[warps]=i;g.block_roi_start[blocks]=i;
        }
        if(!exact)require(region_build_plan(plan.data(),plan.size())==0,"historical routing plan");
    }

    void encode(){
        vector<vector<int>> to(regions);
        std::ostringstream key;key<<sheets<<':';
        for(U i=0;i<regions;i++){
            auto& row=rows[i];
            std::sort(row.begin(),row.end());
            require(row.size()<=UINT32_MAX/portal_lanes,"regional count outside uint32");
            U upper=U(row.size())*portal_lanes;
            // Monotone integer -> FP32 -> scaled half. The maximum
            // finite half current 65504 still has half an ulp of headroom
            // (16) before overflow. With this generator all remaining
            // positive terms combined, including subthreshold leak, are < 16.
            require(std::isfinite(fast_reference::half_round(float(upper)*region_snn::scale)),
                    "regional drive can overflow FP16");
            packed &= upper<=current_limit;
            max_in=std::max<A>(max_in,row.size());
            for(int s:row)to[s].push_back(int(i));
            key<<g.warp[i%nr]<<'/'<<g.size[i%nr]<<':';
            for(int s:row)key<<s<<',';
            key<<'.';
        }
        for(auto& row:to)max_out=std::max<A>(max_out,row.size());
        identity=key.str();
        incoming=csr(rows);outgoing=csr(to);
        unique=incoming.size()-(regions+1);push_words=outgoing.size()-(regions+1);
        components(to);
        clock_plan.resize(size_t(sheets)*compute_plan_words);
        for(int w=0;w<warps*sheets;w++){
            const int offset=(w/warps)*int(nr);
            const int begin=offset+g.warp_roi_start[w%warps],end=offset+g.warp_roi_start[w%warps+1];
            U* p=clock_plan.data()+size_t(w)*plan_stride;
            p[0]=end-begin;p[1]=begin;p[2]=idbits;
            if(!packed)continue;
            // One membership bit for each of at most three recipients,
            // not a 21-bit expanded multiplier. The remaining bits identify
            // the absolute source in the labelled, possibly lifted network.
            std::map<int,vector<U>> masks;
            for(int i=begin;i<end;i++){
                int prev=-1;size_t j=0;
                for(int s:rows[i]){
                    if(s!=prev){prev=s;j=0;}
                    auto& list=masks[s];
                    if(j==list.size())list.push_back(0);
                    list[j++]|=U(1)<<(i-begin);
                }
            }
            unsigned used=0;
            for(auto& item:masks)for(U mask:item.second){
                if(used<plan_stride-4)p[4+used]=(U(item.first)<<3)|mask;
                used++;
            }
            packed &= used<=plan_stride-4;
            slots+=used;p[3]=(used+31)/32;
        }
        logrow("ROUTES",int(packed),packed?slots:0,unique,max_in,max_out,incoming.size(),outgoing.size(),idbits);
    }
};
