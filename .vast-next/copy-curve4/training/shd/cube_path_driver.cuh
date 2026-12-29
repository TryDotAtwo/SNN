// Included inside FullModel. Train on four independent trajectories made of
// eight boards each. All losses share a single optimizer step every 32 boards.
path25::Router path_router_;
#ifdef SHD_CUBE_COUNTS
path25::State path_layers_[2];
CubeLayer path_previous_{};
int path_layer_=0, path_width_=0;
bool path_integrated_=false;
bool path_memory_=true;
path25::Stimulus path_stimulus_{};
unsigned event_ticks_=25;
bool path_skip_=false;
bool path_audit_=false;
Device<float> path_table_;
Device<uint8_t> turn_routing_, turn_state_[2];
Device<float> spike_synapses_;
Device<uint8_t> spike_wire_;
Device<uint32_t> spike_seed_;
#if defined(SHD_CUBE_HALF_SLAB) && SHD_CUBE_HALF_SLAB
Device<cube_half_slab::Warp> spike_half_slab_;
#endif
bool silence_previous_=false;
path25::Response response_{};
bool curve_only_=false, curve_root_=false, curve_full_input_=false;
std::ofstream calibration_;
uint64_t path_mask_[shape::blocks]{};
uint8_t path_slots_[path25::steps][shape::blocks]{};
uint64_t path_work_[3]{}; // roots, children, active child CTAs
// A move permutes firing sites. Estimate the variance of the resulting
// change in each region's input current under independent uniform colours.
// This is a scheduling proxy, not a prediction of a spike count or a score.
int event_blocks_=0;
uint64_t event_masks_[36]{};
void bind_event_masks(const uint8_t* wire) {
    constexpr int n=path25::n, B=shape::blocks;
    if(const char* file=std::getenv("CUBE_EVENT_MASKS")) {
        if(path25::read_event_masks(file,event_masks_)!=event_blocks_)
            throw std::invalid_argument("move mask size differs from event budget");
        std::fprintf(stderr,"event blocks=%d masks from %s\n",event_blocks_,file);
        return;
    }
    const char* scheme=std::getenv("CUBE_EVENT_SCHEDULE");
    const bool fixed=scheme && !std::strcmp(scheme,"fixed");
    if(scheme && !fixed && std::strcmp(scheme,"move"))
        throw std::invalid_argument("unknown event schedule");
    std::vector<shape::Region> regions(n);
    std::vector<float> w(577*n), head(cube_outputs*(cube_features+1));
    regions_.download(regions.data(),n);
    cube_input_.download(w.data(),w.size());
    cube_head_.download(head.data(),head.size());
    double importance[36][B]{}, global[B]{};
    for(int r=0;r<n;++r) {
        const int j=regions[r].warp/shape::warps_per_block;
        double gain=0;
        for(int o=0;o<cube_outputs;++o) for(int bin=0;bin<2;++bin) {
            const double v=head[o*cube_features+bin*n+r];
            gain+=v*v;
        }
        for(int a=0;a<36;++a) for(int d=0;d<96;++d) {
            const int s=wire[a*96+d];
            if(d==s) continue;
            double sum=0, sq=0;
            for(int c=0;c<6;++c) {
                const double v=w[(d*6+c)*n+r]-w[(s*6+c)*n+r];
                sum+=v;
                sq+=v*v;
            }
            importance[a][j]+=gain*(sq-sum*sum/6);
        }
    }
    for(const auto& row:importance) for(int j=0;j<B;++j) global[j]+=row[j];
    std::fprintf(stderr,"event blocks=%d schedule=%s masks=",event_blocks_,fixed?"fixed":"move");
    for(int a=0;a<36;++a) {
        const double* score=fixed?global:importance[a];
        int order[B-1];
        for(int j=1;j<B;++j) order[j-1]=j;
        std::sort(order,order+B-1,[&](int i,int j){
            return score[i]!=score[j]?score[i]>score[j]:i<j;
        });
        uint64_t mask=1; // The 576 route cells are part of physical block 0.
        for(int j=1;j<event_blocks_;++j) mask|=1ull<<order[j-1];
        event_masks_[a]=mask;
        std::fprintf(stderr," %llx",static_cast<unsigned long long>(mask));
    }
    std::fprintf(stderr,"\n");
}
void path_work(uint64_t* out) {
    if(out) std::memcpy(out,path_work_,sizeof(path_work_));
    std::memset(path_work_,0,sizeof(path_work_));
}

void path_bind() {
    if(std::getenv("CUBE_TURN_MAP") || std::getenv("CUBE_EVENT_BLOCKS") ||
        std::getenv("CUBE_SPIKE_PACK") || path25::local_mode()) throw std::runtime_error("4x4 only supports dense event cells");
    path_integrated_=path25::integral();
    path_stimulus_=path25::stimulus(path_integrated_);
    const char* reset=std::getenv("CUBE_EVENT_RESET");
    path_memory_=!reset || std::strcmp(reset,"1")!=0;
    event_ticks_=path25::event_ticks();
    std::fprintf(stderr,"event child_ticks=%u memory=%d onset=%g once=%d\n",event_ticks_,
                 int(path_memory_),path_stimulus_.onset,int(path_stimulus_.once));
    const int mode=path25::local_mode();
    path_router_.bind(false);
    if(path_router_.enabled() && mode)
        throw std::invalid_argument("learned gate needs dense inputs");
    const char* skip=std::getenv("CUBE_LOCAL_SKIP");
    path_skip_=skip && !std::strcmp(skip,"1");
    const char* limit=std::getenv("CUBE_EVENT_BLOCKS");
    if(!limit && std::getenv("CUBE_EVENT_MASKS"))
        throw std::invalid_argument("set CUBE_EVENT_BLOCKS when using saved move masks");
    event_blocks_=limit?std::atoi(limit):0;
    if(limit) {
        if(event_blocks_<1 || event_blocks_>shape::blocks || !path_memory_ || mode ||
           path_router_.enabled() || std::getenv("CUBE_RESPONSE_TABLE") || std::getenv("CUBE_TURN_MAP"))
            throw std::invalid_argument("event block count requires full memory and no other scheduler");
        path_skip_=true;
    }
    const char* audit=std::getenv("CUBE_LOCAL_AUDIT");
    path_audit_=path_skip_ && audit && !std::strcmp(audit,"1");
    if(const char* file=std::getenv("CUBE_CALIBRATION_OUTPUT")) {
        if(path_skip_ || !path_integrated_ || event_ticks_!=25 || path_memory_)
            throw std::invalid_argument("calibration needs integral, reset, dense input");
        calibration_.open(file,std::ios::binary);
        if(!calibration_) throw std::runtime_error("cannot write calibration");
    }
    if(const char* file=std::getenv("CUBE_RESPONSE_TABLE")) {
        const char* kind=std::getenv("CUBE_RESPONSE_MODE");
        if(!kind || !path_skip_ || path_audit_ || path_memory_ || mode)
            throw std::invalid_argument("response table needs mode, skip, dense inputs, reset, no hold audit");
        curve_full_input_=!std::strcmp(kind,"full");
        curve_only_=curve_full_input_ || !std::strcmp(kind,"only");
        curve_root_=!std::strcmp(kind,"root");
        if(!curve_root_ && !curve_only_ && !path_router_.enabled())
            throw std::invalid_argument("missing router for partial response");
        if(!std::strcmp(kind,"delta") || curve_root_) response_.residual=1;
        else if(!std::strcmp(kind,"damped")) response_.residual=.5f;
        else if(!curve_only_ && std::strcmp(kind,"replace")) throw std::invalid_argument("unknown response mode");
        std::vector<float> data(130*path25::n);
        std::ifstream in(file,std::ios::binary);
        if(!in.read(reinterpret_cast<char*>(data.data()),data.size()*4) || in.peek()!=EOF)
            throw std::runtime_error("bad response curve file");
        path_table_.upload(data.data(),data.size());
        response_.table=path_table_.get();
    }
    if(path_skip_ && (!SHD_CUBE_INDEXED_CARRY || (!mode && !event_blocks_ && !path_router_.enabled() && !response_.table) || !path_integrated_ || event_ticks_!=25))
        throw std::invalid_argument("local skipping requires packed carry, local projection, integral and 25 ticks");
    if(const char* file=std::getenv("CUBE_TURN_MAP")) {
        if(!path_stimulus_.turns || path_stimulus_.retention || path_stimulus_.amplitude!=1.f ||
           (path_skip_ && !curve_only_) || mode || path_router_.enabled() || event_ticks_!=25)
            throw std::invalid_argument("turn map requires turn input, no trace, 25 ticks and dense or table-only");
        uint8_t map[36*96];
        std::ifstream in(file,std::ios::binary);
        if(!in.read(reinterpret_cast<char*>(map),sizeof(map)) || in.peek()!=EOF)
            throw std::runtime_error("bad turn map");
        for(int a=0;a<36;++a) {
            uint64_t mask=0;
            for(int i=0;i<96;++i) {
                unsigned src=map[96*a+i];
                if(src>=96 || ((mask>>src)&1)) throw std::runtime_error("bad turn source");
                mask|=1ull<<src;
            }
        }
        turn_routing_.upload(map,sizeof(map));
        for(auto& bank:turn_state_) bank.resize(path25::steps*96);
    }
    if(const char* file=std::getenv("CUBE_SPIKE_WEIGHTS")) {
#if SHD_CUBE_INDEXED_CARRY && defined(SHD_CUBE_EVENT_CELLS)
        if(turn_routing_.get() || (path_skip_ && !event_blocks_) || path_router_.enabled() || mode ||
           !path_stimulus_.turns || path_stimulus_.retention || path_stimulus_.amplitude!=1.f || event_ticks_!=25)
            throw std::invalid_argument("event cells require turns without other input memory and 25 ticks");
        std::ifstream in(file,std::ios::binary);
        std::vector<float> w(path25::gate_elements);
        if(!in.read(reinterpret_cast<char*>(w.data()),w.size()*4) || in.peek()!=EOF ||
           !std::all_of(w.begin(),w.end(),[](float x){return std::isfinite(x);}))
            throw std::runtime_error("invalid spiking synapses");
        spike_seed_.resize(18*path25::steps);
#if defined(SHD_CUBE_HALF_SLAB) && SHD_CUBE_HALF_SLAB
        // cube_bind calls hybrid_begin first, so native_weights() already
        // contains the values actually used by the selected checkpoint.
        spike_half_slab_.resize(shape::warps);
        cube_pack_half_slab<<<shape::warps,32>>>(native_weights(),spike_half_slab_.get());
        CUDA_CHECK(cudaGetLastError());
        std::fprintf(stderr,"cube half slab bytes=%zu\n",shape::warps*sizeof(cube_half_slab::Warp));
#endif
        const char* compact=std::getenv("CUBE_SPIKE_PACK");
        if(compact && !std::strcmp(compact,"1")) {
            std::vector<uint8_t> wire(36*96);
            for(int row=0;row<36*96;++row) {
                int found=0;
                for(int j=0;j<96;++j) if(float u=w[row*96+j];u!=0.f) {
                    if(u<.5f || found++) throw std::runtime_error("cannot compact event synapses");
                    wire[row]=uint8_t(j);
                }
                if(!found) throw std::runtime_error("empty event row");
            }
            spike_wire_.upload(wire.data(),wire.size());
            if(event_blocks_) bind_event_masks(wire.data());
        } else spike_synapses_.upload(w.data(),w.size());
        const char* silent=std::getenv("CUBE_SILENCE_PREVIOUS");
        silence_previous_=silent && !std::strcmp(silent,"1");
        std::fprintf(stderr,"internal cells=576 synapses=%zu silence=%d\n",w.size(),int(silence_previous_));
#else
        throw std::invalid_argument("rebuild packed front with SHD_CUBE_EVENT_CELLS=1");
#endif
    }
    if(event_blocks_ && !spike_wire_.get())
        throw std::invalid_argument("event blocks require packed event synapses");
    for(int j=0;j<shape::blocks;++j) path_mask_[j]=path25::patch(mode,j);
    for(int i=0;i<2;++i) path_layers_[i].reserve(path_skip_,i);
    path_width_=0;
    const size_t extras=full_shd::native_mailbox_words()*4+full_shd::native_forward_relay_words()*4
                        +path25::n*(2+(path_integrated_?4:0)+(path_skip_?8:0));
    std::fprintf(stderr,"path input=%s bytes_per_board=%zu pair_banks_allocated=%zu\n",
        path_integrated_?"integral":"delta",path25::neuron_bytes+extras,
        16*(path25::neuron_bytes+extras+(path_integrated_?0:4*path25::n)));
}
void cube_path_many(const uint8_t* boards,const uint8_t* parents,float* scores,int n,bool root) {
    if (!boards || !parents || !scores || !cube_output_.get() || n<1 || n>256 ||
        (root && n!=1) || (!root && !path_width_))
        throw std::invalid_argument("invalid path frontier or missing root");
    if(path_skip_ || !spike_seed_.get()) throw std::runtime_error("requires dense spike path");
    for(int off=0;off<n;off+=8)
        path_tile(boards+off*sizeof(CubeBoard),parents+off,scores+off*cube_outputs,std::min(n-off,8),root,off);
    path_width_=n;
    path_layer_=1-path_layer_;
}
void path_tile(const uint8_t* boards,const uint8_t* parents,float* scores,int n,bool root,int off){
    auto& cur=path_layers_[path_layer_];
    auto& prev=path_layers_[1-path_layer_];
    auto& output=path_skip_?path_layers_[0]:cur;
    auto& input=path_skip_?path_layers_[0]:prev;
    path25::Events events{};
    path25::TurnPacket packet{};
    const bool resume=!root && path_memory_ && !std::getenv("CUBE_FRESH_CORE");
    full_shd::ForwardCarry carry{resume?input.voltage.get():nullptr,resume?input.spikes.get():nullptr,
                                 cur.activity.get()+off*path25::n,cur.relay.get()+off*full_shd::native_forward_relay_words()};
    carry.save_path=path_memory_;
    carry.event_ticks=root ? 25u : event_ticks_;
    carry.copies=n;
    carry.queue_ctas=true;
    for(int b=0;b<n;++b) {
        const int src=root ? 0 : parents[b];
        if(!root && src>=path_width_) throw std::invalid_argument("invalid previous parent index");
        carry.parents[b]=events.parent[b]=src;
        int m=0;
        uint64_t changed=0;
        if(turn_routing_.get() || spike_seed_.get()) {
            packet.parent[b]=src;
            if(root) {
                for(int p=0;p<96;++p) {
                    if(boards[p]>=6) throw std::invalid_argument("invalid initial color");
                    packet.initial[p]=boards[p];
                }
            } else {
                const uint8_t* code=boards+96*b;
                if(code[0]>=6 || code[1]>=6) throw std::invalid_argument("invalid incoming action");
                packet.action[b]=code[0]+6*code[1];
            }
        } else for(int p=0;p<96;++p) {
            const int v=boards[b*96+p], old=(root || path_stimulus_.turns) ? 0 : path_previous_.board[src].color[p];
            if(v>=6) throw std::invalid_argument("invalid path color");
            if(root || path_stimulus_.turns || curve_full_input_ || old!=v) {
                if(p<64) changed|=1ull<<p;
                events.changes[b][m++]=uint16_t(((p*6+v)<<3)|old);
            }
        }
        events.count[b]=m;
        uint64_t active=(1ull<<shape::blocks)-1;
        if(curve_only_ || (curve_root_ && !root)) {
            active=0;
        } else if(event_blocks_ && !root) {
            active=event_masks_[packet.action[b]];
        } else if(path_skip_ && !root && path_router_.enabled()) {
            active=path_router_.select(path_previous_.board[src].color,boards+b*96);
        } else if(path_skip_ && !root) {
            active=0;
            for(int j=0;j<shape::blocks;++j)
                active|=uint64_t(bool(changed & path_mask_[j]))<<j;
        }
        events.active[b]=active;
        path_work_[root?0:1]++;
        if(!root) path_work_[2]+=__builtin_popcountll(active);
    }
#if SHD_CUBE_INDEXED_CARRY
    if(path_skip_) {
        carry.indexed=1;
        carry.grid_width=1;
        for(int b=0;b<n;++b) {
            unsigned width=0;
            for(uint64_t mask=events.active[b];mask;mask&=mask-1)
                carry.block_map[b][width++]=__builtin_ctzll(mask);
            carry.grid_width=std::max(carry.grid_width,width);
            std::memset(carry.block_map[b]+width,255,shape::blocks-width);
        }
        // Copy on write per physical block. Reserve all live sources before
        // assigning the first destination, including siblings that stay frozen.
        if(path_memory_) for(int j=0;j<shape::blocks;++j) {
            unsigned avail=0xffffu;
            for(int b=0;b<n;++b) {
                const uint8_t src=root?0:path_slots_[events.parent[b]][j];
                carry.src_slot[b][j]=src;
                if(!root) avail &= ~(1u<<src);
            }
            for(int b=0;b<n;++b) {
                uint8_t dst=carry.src_slot[b][j];
                if((events.active[b]>>j)&1u) {
                    dst=__builtin_ctz(avail);
                    avail&=avail-1;
                }
                path_slots_[b][j]=carry.dst_slot[b][j]=dst;
            }
        }
    }
#endif
    if(resume){
        const int nb=full_shd::native_mailbox_words(), nr=full_shd::native_forward_relay_words();
        path25::gather<<<dim3(grid(nb+nr+path25::n),n),threads>>>(events,nb,nr,
            prev.boxes.get(),prev.relay.get(),prev.activity.get(),
            cur.boxes.get()+off*nb,cur.relay.get()+off*nr,cur.activity.get()+off*path25::n);
    }
    const bool check_counts=path_audit_ && !root && n==path25::steps && (events.count[0] || event_blocks_);
    if(check_counts) CUDA_CHECK(cudaMemsetAsync(cur.counts.get(),0xff,n*cube_features*sizeof(unsigned)));
#if SHD_CUBE_INDEXED_CARRY && defined(SHD_CUBE_EVENT_CELLS)
    if(spike_seed_.get()) {
        carry.event_spikes=output.spikes.get()+off*path25::s_words;
        carry.event_input=spike_seed_.get();
        if(event_blocks_) {
            // Packed ballots use the physical slot of block 0, while the
            // readout bins and relay still use the logical parent index.
            path25::HeldCounts held{};
            for(int b=0;b<n;++b) {
                packet.parent[b]=carry.src_slot[b][0];
                held.parent[b]=events.parent[b];
                held.active[b]=events.active[b];
            }
            held.regions=regions_.get();
            held.old_counts=prev.counts.get();
            held.counts=cur.counts.get();
            path25::spike_compact<true><<<dim3(grid(path25::n),n),threads>>>(packet,spike_wire_.get(),
                input.spikes.get(),spike_seed_.get(),cube_input_.get(),external_.get(),root,silence_previous_,held);
        } else if(spike_wire_.get()) {
            path25::spike_compact<false><<<dim3(grid(path25::n),n),threads>>>(packet,spike_wire_.get(),
                prev.spikes.get(),spike_seed_.get(),cube_input_.get(),external_.get(),root,silence_previous_);
        } else {
            path25::turn_synapses<<<n,576>>>(packet,spike_synapses_.get(),prev.spikes.get(),
                spike_seed_.get(),root,silence_previous_);
            path25::spike_drive<<<dim3(grid(path25::n),n),threads>>>(spike_seed_.get(),cube_input_.get(),external_.get());
        }
    } else
#endif
    if(turn_routing_.get()) {
        path25::relay_turn<<<dim3(grid(path25::n),n),threads>>>(packet,turn_routing_.get(),
            turn_state_[1-path_layer_].get(),turn_state_[path_layer_].get(),cube_input_.get(),
            external_.get(),root,regions_.get(),cur.counts.get(),response_);
    } else path25::prepare<<<dim3(grid(path25::n),n),threads>>>(events,cube_input_.get(),root || curve_full_input_,path_integrated_,
                       prev.projection.get(),cur.projection.get(),external_.get(),path_stimulus_,
                       regions_.get(),prev.counts.get(),path_skip_?cur.counts.get():nullptr,response_);
    half* counts=path_skip_?reinterpret_cast<half*>(cur.counts.get()):tape_.get();
    const float* path_weights = native_weights();
#if defined(SHD_CUBE_HALF_SLAB) && SHD_CUBE_HALF_SLAB
    // The unchanged forward ABI carries opaque storage only for event calls.
    if(carry.event_spikes) path_weights = reinterpret_cast<const float*>(spike_half_slab_.get());
#endif
    if(!curve_only_ && (!curve_root_ || root))
      CUDA_CHECK(full_shd::native_forward(path_weights,plan_.get(),cur.boxes.get()+off*full_shd::native_mailbox_words(),output.voltage.get()+off*path25::v_words,
        output.spikes.get()+off*path25::s_words,25,external_.get(),counts,nullptr,thresholds(),leaks(),dynamics(),{},{},carry));
    cube_head<<<dim3(cube_outputs,n),threads>>>(cube_head_.get(),hybrid_pooled_.get(),regions_.get(),
        reinterpret_cast<const unsigned*>(counts),cube_output_.get(),carry.event_ticks);
    cube_output_.download(scores,n*cube_outputs);
    if(calibration_.is_open()) {
        if(!root || n!=1) throw std::invalid_argument("calibration expects roots only");
        float x[path25::n];
        unsigned h[cube_features];
        cur.projection.download(x,path25::n);
        CUDA_CHECK(cudaMemcpy(h,counts,sizeof(h),cudaMemcpyDeviceToHost));
        calibration_.write(reinterpret_cast<char*>(x),sizeof(x));
        calibration_.write(reinterpret_cast<char*>(h),sizeof(h));
        calibration_.flush();
        if(!calibration_) throw std::runtime_error("failed to write calibration");
    }
    if(check_counts) {
        // Verify an actual full fan-out separately from the timing runs.
        std::vector<shape::Region> region(path25::n);
        regions_.download(region.data(),region.size());
        std::vector<unsigned> old(path_width_*cube_features), now(n*cube_features);
        prev.counts.download(old.data(),old.size());
        cur.counts.download(now.data(),now.size());
        int frozen=0,missing=0,overwritten=0;
        for(int b=0;b<n;++b) for(int i=0;i<cube_features;++i) {
            const int j=region[i%path25::n].warp/shape::warps_per_block;
            const unsigned result=now[b*cube_features+i];
            missing+=result==~0u;
            if(!(events.active[b] & (1ull<<j))) {
                ++frozen;
                overwritten+=result!=old[events.parent[b]*cube_features+i];
            }
        }
        std::fprintf(stderr,"counter_audit total=%d frozen=%d missing=%d overwritten=%d\n",
                     n*cube_features,frozen,missing,overwritten);
        if(missing || overwritten) throw std::runtime_error("local block counter mismatch");
        path_audit_=false;
    }
}
#endif

#ifdef SHD_CUBE_TRAIN
bool path_training_=false, path_integrated_=false;
path25::Stimulus path_stimulus_{};
int path_train_mode_=0;
int path_dense_steps_=0;
bool path_train_cache_=false;
uint64_t train_event_masks_[36]{};
bool train_event_hold_=false;
Device<unsigned> path_train_active_;
Device<float> route_fresh_,route_credit_;
bool event_fit_=false, event_joint_=false, next_ready_=false;
float next_weight_=0;
Device<uint8_t> next_labels_;
void cube_next_labels(const uint8_t* colors) {
    if(!colors || !next_weight_ || next_ready_) throw std::logic_error("unexpected transition labels");
    next_labels_.upload(colors,32*96);
    next_ready_=true;
}
Device<float> gate_logits_,gate_w_,gate_grad_,gate_m_,gate_v_,gate_bits_,gate_u_;
void save_event_fit() {
    path25::event_normalize(gate_logits_.get(),gate_w_.get());
    std::vector<float> w(path25::gate_elements);
    gate_w_.download(w.data(),w.size());
    int strong=0,changed=0;
    for(int i=0;i<int(w.size());++i) {
        if(!std::isfinite(w[i])) throw std::runtime_error("nonfinite gate fit");
        if(w[i]>=.5f) { ++strong; changed+=i%96!=i/96%96; }
    }
    std::fprintf(stderr,"step=%d event_rows_strong=%d moved=%d\n",step_,strong,changed);
    std::ofstream out(std::getenv("CUBE_EVENT_OUTPUT"),std::ios::binary);
    if(!out.write(reinterpret_cast<const char*>(w.data()),w.size()*4)) throw std::runtime_error("gate export failed");
}
void path_mask_input() {
    path25::mask_local_input<<<dim3(grid(path25::n),96),threads>>>(path_train_mode_,regions_.get(),
                                                                   cube_io_.input_bank.weights.get());
    CUDA_CHECK(cudaGetLastError());
}
void path_train_bind() {
    const char* on=std::getenv("CUBE_PATH_TRAIN");
    path_training_=on && !std::strcmp(on,"1");
    if(!path_training_) return;
    if(cube_core_samples_!=32)
        throw std::invalid_argument("path BPTT requires all 32 samples");
    if(cube_aux_weight_>0.f) cube_totals_.resize(path25::steps*5*path25::n);
    path_integrated_=path25::integral();
    path_stimulus_=path25::stimulus(path_integrated_);
    path_train_mode_=path25::local_mode();
    path_router_.bind(true);
    const char* joint=std::getenv("CUBE_EVENT_JOINT");
    event_joint_=joint && !std::strcmp(joint,"1");
    if(event_joint_ || std::getenv("CUBE_EVENT_FIT")) {
#ifndef SHD_CUBE_EVENT_TRAIN
        throw std::invalid_argument("rebuild train with SHD_CUBE_EVENT_TRAIN=1");
#endif
        if(!std::getenv("CUBE_EVENT_OUTPUT") || !path_stimulus_.turns || path_stimulus_.amplitude!=1.f ||
           path_train_mode_ || path_router_.enabled() || cube_aux_weight_>0.f)
            throw std::invalid_argument("event fit requires direct turns, dense model, output path");
        event_fit_=true;
        if(event_joint_) {
            if(const char* text=std::getenv("CUBE_NEXT_WEIGHT")) next_weight_=std::stof(text);
            if(!std::isfinite(next_weight_) || next_weight_<0) throw std::invalid_argument("bad transition weight");
            if(next_weight_) next_labels_.resize(32*96);
            std::fprintf(stderr,"joint event training, full segments, next_weight=%g\n",next_weight_);
        }
        constexpr int count=path25::gate_elements;
        std::vector<float> w(count);
        std::mt19937 rng(1);
        std::uniform_real_distribution<float> noise(-.01f,.01f);
        for(int i=0;i<count;++i) w[i]=float(i%96==i/96%96)*4.703746f+noise(rng);
        gate_logits_.upload(w.data(),count);
        gate_w_.resize(count); gate_grad_.resize(count);
        gate_m_.resize(count); gate_m_.zero(); gate_v_.resize(count); gate_v_.zero();
        gate_bits_.resize(32*576); gate_u_.resize(32*576);
    }
    if(const char* delay=std::getenv("CUBE_ROUTE_DENSE_STEPS")) {
        path_dense_steps_=std::atoi(delay);
        if(path_dense_steps_<0 || !path_router_.learning())
            throw std::invalid_argument("route delay requires a learned router and nonnegative steps");
        std::fprintf(stderr,"dense_steps=%d\n",path_dense_steps_);
    }
    if(path_router_.enabled() && path_train_mode_)
        throw std::invalid_argument("choose either learned routing or spatial masks");
    const char* use_cache=std::getenv("CUBE_LOCAL_CACHE");
    path_train_cache_=path_train_mode_>0 && use_cache && !std::strcmp(use_cache,"1");
    if(path_router_.enabled()) path_train_cache_=true;
    if(const char* file=std::getenv("CUBE_EVENT_MASKS")) {
        if(!event_joint_) throw std::invalid_argument("move masks require joint training");
        const int width=path25::read_event_masks(file,train_event_masks_);
        train_event_hold_=path_train_cache_=true;
        std::fprintf(stderr,"joint held readout, dense training dynamics, %d blocks\n",width);
    }
    if(path_train_mode_>0 || path_router_.enabled() || train_event_hold_) {
        if(!path_integrated_ || cube_aux_weight_!=0.f)
            throw std::invalid_argument("local path training requires integral input and CUBE_AUX_WEIGHT=0");
        if(path_train_mode_>0) path_mask_input();
        if(path_train_cache_) {
            path_train_active_.resize(32*shape::blocks);
            hybrid_pooled_.resize(path25::steps*cube_features);
            if(path_router_.enabled()) {
                route_fresh_.resize(path25::steps*cube_features);
                route_credit_.resize(32*shape::blocks);
            }
        }
        std::fprintf(stderr,"path train local_mode=%d local_cache=%d\n",path_train_mode_,int(path_train_cache_));
    }
    std::fprintf(stderr,"event train onset=%g once=%d\n",path_stimulus_.onset,int(path_stimulus_.once));
    tape_.resize(size_t(path25::frames)*shape::neurons);
    external_.resize(path25::frames*path25::n);
    external_.zero();
    std::fprintf(stderr,"path train input=%s max_reverse_ticks=%d max_steps=%d\n",
        path_integrated_?"integral":"delta",path25::frames,path25::steps);
}
void cube_path_train32(const full_shd::BackwardLayout& layout,float* scores,float core_lr,float io_lr,
                       uint32_t starts,const uint8_t* host_boards) {
    constexpr int n=path25::n;
    // Bit j starts a fresh trajectory. The four eight-board walks never share state.
    if ((starts & 0x01010101u) != 0x01010101u)
        throw std::invalid_argument("missing cube walk boundary");
    const bool route_now=path_router_.enabled() && int(step_)>=path_dense_steps_;
    const bool cache_now=path_train_cache_ && (!path_router_.enabled() || route_now);
    if(event_fit_) path25::event_rollout(cube_io_.boards.get(),starts,gate_logits_.get(),gate_w_.get(),
                                         gate_bits_.get(),gate_u_.get());
    if(train_event_hold_) {
        // local_rates and its transpose refer to the start of each segment.
        // BPTT still runs the dense core. Only the readout is held in training.
        unsigned mask[32*shape::blocks]{};
        int base=0;
        for(int t=0;t<32;++t) {
            uint64_t live=(1ull<<shape::blocks)-1;
            if(starts&(1u<<t)) base=t;
            else {
                const uint8_t* code=host_boards+96*t;
                if(code[0]>=6 || code[1]>=6) throw std::invalid_argument("bad turnover");
                live=train_event_masks_[code[0]+6*code[1]];
            }
            for(;live;live&=live-1)
                mask[base*shape::blocks+__builtin_ctzll(live)]|=1u<<(t-base);
        }
        path_train_active_.upload(mask,32*shape::blocks);
    } else if(route_now) {
        unsigned mask[32*shape::blocks]{};
        path_router_.masks(host_boards,starts,mask);
        path_train_active_.upload(mask,32*shape::blocks);
    }
    for(int base=0;base<32;) {
        int length=1;
        // Frozen-core ablation resets the core. Joint training inherits the full segment.
        while((!event_fit_ || event_joint_) && base+length<32 && !(starts & (1u<<(base+length)))) ++length;
        const int frames=length*path25::ticks;
        if(event_fit_) path25::event_drive(gate_bits_.get()+base*576,cube_io_.input_bank.weights.get(),external_.get(),length);
        else path25::drive<<<grid(n),threads>>>(cube_io_.boards.get()+base*96,
            cube_io_.input_bank.weights.get(),path_integrated_,external_.get(),length,path_stimulus_);
        full_shd::ForwardCarry carry{nullptr,nullptr,stream_activity_.get(),relay_carry_.get()};
#ifdef SHD_CUBE_EVENT_TRAIN
        if(event_fit_) carry.event_training=gate_bits_.get()+base*576;
#endif
        CUDA_CHECK(full_shd::native_forward(native_weights(),plan_.get(),boxes_.get(),
            final_v_.get(),final_spikes_.get(),frames,external_.get(),tape_.get(),nullptr,
            thresholds(),leaks(),dynamics(),dynamics_tape(),transport(),carry));
        auto* active=cache_now?path_train_active_.get()+base*shape::blocks:nullptr;
        if(route_now) {
            path25::local_rates<<<dim3(n,length,2),threads>>>(tape_.get(),regions_.get(),thresholds(),
                nullptr,length,route_fresh_.get());
            path25::route_features<<<grid(n),threads>>>(route_fresh_.get(),regions_.get(),
                                                        active,length,hybrid_pooled_.get());
        } else if(cache_now) {
            if(!train_event_hold_) path25::local_refresh<<<shape::blocks,32>>>(path_train_mode_,cube_io_.boards.get()+base*96,
                                                         length,active);
            path25::local_rates<<<dim3(n,length,2),threads>>>(tape_.get(),regions_.get(),thresholds(),
                active,length,hybrid_pooled_.get());
        }
        if(cube_aux_weight_>0.f)
            path25::prefix_counts<<<dim3(n,length),threads>>>(tape_.get(),regions_.get(),
                                                               thresholds(),cube_totals_.get());
        for(int step=0;step<length;++step) {
            const int origin=step*path25::ticks;
            if(cache_now) {
                float* cached_row=hybrid_pooled_.get()+step*cube_features;
                cube_io_.project(base+step,cached_row,cached_row);
                continue;
            }
            if(cube_aux_weight_>0.f) {
                cube_prefix_rates<<<grid(n),threads>>>(cube_totals_.get()+step*5*n,
                    regions_.get(),cube_prefix_rows_.get());
                for(int horizon=0;horizon<5;++horizon) {
                    float* row=cube_prefix_rows_.get()+horizon*cube_features;
                    cube_io_.project(base+step,row,row,horizon);
                }
                cube_prefix_adjoint<<<grid(n),threads>>>(cube_prefix_rows_.get(),regions_.get(),
                                                          regional_error_.get()+origin*n);
                continue;
            }
            float* row=hybrid_pooled_.get();
            for(int k=0;k<2;++k)
                pool_spikes<true,0><<<n,threads>>>(tape_.get()+size_t(origin+10*k)*shape::neurons,
                    regions_.get(),row+k*n,thresholds(),k?15:10);
            cube_io_.project(base+step,row,row);
            for(int k=0;k<2;++k)
                hybrid_regional_adjoint<<<grid(n),threads>>>(row+k*n,regions_.get(),
                    k?15:10,regional_error_.get()+(origin+10*k)*n);
        }
        if(route_now && path_router_.learning())
            path25::route_credit<<<dim3(shape::blocks,length),32>>>(route_fresh_.get(),
                hybrid_pooled_.get(),regions_.get(),active,length,route_credit_.get()+base*shape::blocks);
        if(cache_now)
            path25::local_adjoint<<<dim3(grid(n),length,2),threads>>>(hybrid_pooled_.get(),regions_.get(),
                active,length,regional_error_.get());
        backward_adaptive(layout,frames,0,{},!event_fit_ || event_joint_,0,cube_credit_sender_);
        path25::drive_grad<<<grid(n),threads>>>(current_adjoint_.get(),cube_io_.drive_gradient(base),path_integrated_,length,path_stimulus_);
        base+=length;
    }
    if(event_fit_) {
        path25::event_adjoint(cube_io_.boards.get(),starts,gate_w_.get(),gate_bits_.get(),gate_u_.get(),
            cube_io_.input_bank.weights.get(),cube_io_.drive_gradient(0),gate_grad_.get());
        if(next_weight_) {
            if(!next_ready_) throw std::logic_error("missing transition labels");
            path25::event_local(next_labels_.get(),cube_io_.boards.get(),starts,gate_w_.get(),gate_grad_.get(),next_weight_);
            next_ready_=false;
        }
        if(event_joint_) {
            optimizer_step(true,32,core_lr,0.f);
            cube_io_.update_event(step_,io_lr,gate_bits_.get());
        } else ++step_;
        path25::event_step(gate_logits_.get(),gate_m_.get(),gate_v_.get(),gate_grad_.get(),step_);
        cube_io_.scores.download(scores,32*cube_outputs);
        return;
    }
    optimizer_step(true,32,core_lr,0.f);
    cube_io_.update(step_,io_lr);
    if(path_train_mode_>0) path_mask_input();
    if(route_now && path_router_.learning()) {
        float credit[32*shape::blocks];
        route_credit_.download(credit,32*shape::blocks);
        path_router_.update(host_boards,starts,credit);
    }
    cube_io_.scores.download(scores,32*cube_outputs);
}
#endif
