// Included in FullModel. One update per 32 boards. Forward trajectories
// within a launch have separate mailboxes, tapes and reset states. Each
// BPTT reuses the same adjoint scratch and accumulates into common gradients.
CubeTrainIO cube_io_;
Device<unsigned> cube_totals_;
Device<float> cube_prefix_rows_;
float cube_aux_weight_ = 0.f;
CubeDriveEstimate cube_drive_estimate_;
int cube_core_samples_ = 32;
bool cube_credit_sender_ = true;
bool cube_drive_cv_ = false;
bool cube_correct_residual_ = true;
void cube_train_bind(const float* input, const float* head) {
    if(!input || !head || step_) throw std::invalid_argument("expected a fresh cube model");
    float blank[shape::regions_count]{};
    hybrid_begin(blank,true);
    hybrid_active_=false;
    cube_reserve(2);
    if(const char* value=std::getenv("CUBE_AUX_WEIGHT")) {
        char* end=nullptr;
        cube_aux_weight_=std::strtof(value,&end);
        if(end==value || *end || !std::isfinite(cube_aux_weight_) || cube_aux_weight_ < 0.f)
            throw std::invalid_argument("CUBE_AUX_WEIGHT expects a nonnegative finite number");
    }
    cube_io_.bind(input,head,cube_aux_weight_);
    if(const char* mode = std::getenv("CUBE_CREDIT")) {
        if(!std::strcmp(mode,"local")) cube_credit_sender_ = false;
        else if(std::strcmp(mode,"full")) throw std::invalid_argument("CUBE_CREDIT expects full or local");
    }
    if(const char* k=std::getenv("CUBE_CORE_SAMPLES")) cube_core_samples_=std::atoi(k);
    if(cube_core_samples_<1 || cube_core_samples_>32)
        throw std::invalid_argument("CUBE_CORE_SAMPLES expects 1..32");
    if(const char* cv=std::getenv("CUBE_DRIVE_CV")) {
        cube_correct_residual_=std::strcmp(cv,"impute")!=0;
        cube_drive_cv_=!cube_correct_residual_ || !std::strcmp(cv,"1");
        if (!cube_drive_cv_ && std::strcmp(cv,"0"))
            throw std::invalid_argument("CUBE_DRIVE_CV expects 0, 1 or impute");
    }
    if(cube_aux_weight_>0.f) {
        if(cube_core_samples_!=32)
            throw std::invalid_argument("prefix supervision needs all 32 input gradients");
        cube_prefix_rows_.resize(5*cube_features);
    }
    if(cube_core_samples_<32) cube_drive_estimate_.bind();
    std::fprintf(stderr,"cube_train credit=%s core_samples=%d drive_cv=%s forward_copies=%d\n",
                 cube_credit_sender_?"full":"local",cube_core_samples_,
                 cube_drive_cv_?(cube_correct_residual_?"1":"impute"):"0",cube_copies_);
    std::fprintf(stderr,"cube_train aux_weight=%g\n",cube_aux_weight_);
    cube_totals_.resize(2*(cube_aux_weight_>0.f ? 5 : 2)*shape::regions_count);
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
    path_train_bind();
#endif
    // hybrid_begin reserves 100 ticks. The two parents use disjoint 25-tick slices.
}

void cube_train_export(float* input, float* head) {
    cube_io_.export_weights(input,head);
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
    if(path_training_) path_router_.save();
    if(path_training_ && event_fit_) save_event_fit();
#endif
}

void cube_train32(const uint8_t* boards, const float* targets, float* scores, float core_lr,float io_lr,
                  uint32_t starts=0x01010101u) {
    if(!boards || !targets || !scores || !cube_totals_.get() || !(core_lr>0 && io_lr>0))
        throw std::invalid_argument("invalid cube batch");
    constexpr int batch=32, frames=25, n=shape::regions_count;
    for(int i=0;i<batch*48;++i) if(boards[i]>=6) throw std::invalid_argument("invalid cube color");
    cube_io_.boards.upload(boards,batch*48);
    cube_io_.targets.upload(targets,batch*cube_outputs);
    gradient_.zero();
    threshold_partials_.zero();
    leak_partials_.zero();
    changed_.zero();
    const full_shd::BackwardLayout layout{tiles_.get(), pairs_.get(), roi_.get(), targets_.get()};
#if defined(SHD_CUBE_PATH) && SHD_CUBE_PATH
    if(path_training_) return cube_path_train32(layout,scores,core_lr,io_lr,starts,boards);
#endif
    for(int first=0;first<batch;first+=cube_copies_) {
        for(int j=0;j<cube_copies_;++j)
            cube_io_.prepare(first+j,external_.get()+j*frames*n);
        full_shd::ForwardCarry carry{nullptr,nullptr,stream_activity_.get(),relay_carry_.get()};
        carry.cube_totals=cube_totals_.get();
        carry.cube_partial=cube_aux_weight_>0.f;
        carry.copies=cube_copies_;
        CUDA_CHECK(full_shd::native_forward(native_weights(),plan_.get(),boxes_.get(),
            final_v_.get(),final_spikes_.get(),frames,external_.get(),tape_.get(),nullptr,
            thresholds(),leaks(),dynamics(),dynamics_tape(),transport(),carry));
        for(int j=0;j<cube_copies_;++j) {
            const int sample=first+j;
            if(carry.cube_partial) {
                cube_prefix_rates<<<grid(n),threads>>>(cube_totals_.get()+j*5*n,
                    regions_.get(),cube_prefix_rows_.get());
                for(int horizon=0;horizon<5;++horizon) {
                    float* row=cube_prefix_rows_.get()+horizon*cube_features;
                    cube_io_.project(sample,row,row,horizon);
                }
                cube_prefix_adjoint<<<grid(n),threads>>>(cube_prefix_rows_.get(),regions_.get(),
                                                         regional_error_.get());
            } else {
                cube_normalize_counts<<<grid(cube_features),threads>>>(cube_totals_.get()+j*cube_features,
                    regions_.get(),hybrid_pooled_.get());
                float* pooled_grad = cube_core_samples_==batch ? hybrid_pooled_.get()
                                                              : cube_drive_estimate_.pooled(sample);
                cube_io_.project(sample,hybrid_pooled_.get(),pooled_grad);
                // The caller shuffles the entire epoch before forming batches.
                // The head still receives an update from every board.
                if(sample>=cube_core_samples_) continue;
                for(int k=0;k<2;++k)
                    hybrid_regional_adjoint<<<grid(n),threads>>>(pooled_grad+k*n,regions_.get(),
                        k ? 15 : 10,regional_error_.get()+k*10*n);
            }
            backward_adaptive(layout,frames,0,{},true,j*frames,cube_credit_sender_);
            hybrid_drive_adjoint<<<grid(n),threads>>>(current_adjoint_.get(),frames,cube_io_.drive_gradient(sample));
        }
    }
    if(cube_core_samples_<batch)
        cube_drive_estimate_.finish(cube_io_.drive_gradient(0),cube_core_samples_,cube_drive_cv_,cube_correct_residual_);
    optimizer_step(true,cube_core_samples_,core_lr,0.f);
    cube_io_.update(step_,io_lr);
    cube_io_.scores.download(scores,batch*cube_outputs);
}
