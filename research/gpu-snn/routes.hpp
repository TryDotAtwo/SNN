// Included in the study namespace. The local cell contract is fixed. Regional
// input is a directed multigraph of unit contributions with one-step delay.
#pragma once

const char* setting(const char* name){
    const char* x=std::getenv(name);
    return x&&*x ? x : nullptr;
}
struct Routes {
    region_graph::Graph g{};
    vector<U> plan=vector<U>(plan_words);
    vector<U> incoming,outgoing;
    bool packed=true, exact_input=false;
    A unique=0, slots=0, max_in=0, max_out=0;
    A connected=0;
    string identity;

    // CSR stores (multiplicity-1, region) in a word. Split large multiplicities
    // across words without dropping their high bits.
    static vector<U> csr(const vector<vector<int>>& rows) {
        constexpr unsigned bits=31-route_slot_shift;
        constexpr size_t cap=size_t(1)<<(32-bits);
        vector<U> z(nr+1);
        for(U i=0;i<nr;i++){
            z[i]=U(z.size());
            auto& row=rows[i];
            for(size_t j=0;j<row.size();){
                size_t to=j+1;
                while(to<row.size()&&row[to]==row[j]&&to-j<cap)to++;
                require(z.size()<UINT32_MAX,"CSR offset range");
                z.push_back(U(row[j])|(U(to-j-1)<<bits));
                j=to;
            }
        }
        z[nr]=U(z.size());
        return z;
    }
    void components(const vector<vector<int>>& forward, const vector<vector<int>>& back){
        vector<U> order;
        vector<char> seen(nr);
        std::function<void(int)> visit=[&](int i){
            if(seen[i])return;
            seen[i]=1;
            for(int j:forward[i])visit(j);
            order.push_back(i);
        };
        for(U i=0;i<nr;i++)visit(i);
        std::fill(seen.begin(),seen.end(),0);
        A size=0;
        std::function<void(int)> count=[&](int i){
            if(seen[i])return;
            seen[i]=1;
            size+=g.size[i];
            for(int j:back[i])count(j);
        };
        U parts=0;
        for(auto it=order.rbegin();it!=order.rend();++it)if(!seen[*it]){
            size=0;count(*it);connected=std::max(connected,size);parts++;
        }
        logrow("ROI_SCC",parts,connected,total_cells);
    }
    void input(bool exact){
        exact_input=exact;
        auto file=setting("SNN_ARCS");
        auto owner=setting("SNN_GROUPS");
        require(exact||(!file&&!owner),"custom graphs require a clocked execution mode");
        if(!file)g=region_graph::build_matched();
        else {
            std::ifstream f(file);
            require(f.good(),"cannot read SNN_ARCS");
            // Two whitespace-delimited IDs per line, any order. Equal rows
            // represent parallel edges. Never infer a reverse edge.
            string line;
            while(std::getline(f,line)){
                std::istringstream in(line);in>>std::ws;
                if(in.eof())continue;
                A s,t;string rest;
                require((in>>s>>t)&&s<nr&&t<nr&&!(in>>rest),"invalid SNN_ARCS record");
                g.neighbors[t].push_back(int(s));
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
        vector<vector<int>> from(nr),to(nr);
        std::ostringstream key;
        for(U i=0;i<nr;i++){
            auto& row=g.neighbors[i];
            std::sort(row.begin(),row.end());
            // Integer counts fit in the selected accumulator. Include a
            // margin from the actual largest finite local drive before
            // half conversion and reset. Reject invalid model inputs.
            A upper=A(portal_lanes)*row.size();
            require(upper<=UINT32_MAX,"regional count outside uint32");
            require(double(upper)*region_snn::scale<=65504.-(tensor_fanin+inputs+3),
                    "possible FP16 overflow in regional drive");
            packed &= upper<=current_limit;
            max_in=std::max<A>(max_in,row.size());
            from[i]=row;
            for(int s:row)to[s].push_back(i);
            key<<g.warp[i]<<'/'<<g.size[i]<<':';
            for(int s:row)key<<s<<',';
            key<<'.';
        }
        for(auto& row:to)max_out=std::max<A>(max_out,row.size());
        identity=key.str();
        incoming=csr(from);outgoing=csr(to);
        unique=incoming.size()-(nr+1);
        components(to,from);
        if(!file&&!owner){
            require(region_build_plan(plan.data(),plan.size())==0,"input routing plan");
            for(int w=0;w<warps;w++)for(int j=4;j<plan_stride;j++)slots+=plan[w*plan_stride+j]!=0;
        } else for(int w=0;w<warps;w++){
            int begin=g.warp_roi_start[w],end=g.warp_roi_start[w+1];
            U* p=plan.data()+size_t(w)*plan_stride;
            p[0]=end-begin;p[1]=begin;p[2]=0;
            if(!packed)continue;
            // Layer j contains the j-th occurrence of each source for
            // every receiving ROI. Common terms are shared within a warp.
            std::map<int,vector<U>> masks;
            for(int i=begin;i<end;i++){
                int prev=-1;size_t j=0;
                for(int s:g.neighbors[i]){
                    if(s!=prev){prev=s;j=0;}
                    auto& list=masks[s];
                    if(j==list.size())list.push_back(0);
                    list[j++]|=U(1)<<(current_bits*(i-begin));
                }
            }
            unsigned used=0;
            for(auto& item:masks)for(U mask:item.second){
                if(used<plan_stride-4)p[4+used]=(U(item.first)<<route_slot_shift)|mask;
                used++;
            }
            packed &= used<=plan_stride-4;
            slots+=used;p[3]=(used+31)/32;
        }
        logrow("ROUTES",int(packed),packed?slots:0,unique,max_in,max_out,incoming.size(),outgoing.size());
    }
};
