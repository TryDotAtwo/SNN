// SPDX-License-Identifier: Apache-2.0
// Shared by resident::step and resident::bank. Includes the closing brace.
    RowWeights row[M];
    P bias[J],edge[G][2],back[G];
    #pragma unroll
    for(int m=0;m<M;++m)row[m]=p->mm[m][l];
    #pragma unroll
    for(int s=0;s<J;++s)if constexpr(!adaptive)bias[s]=p->b[s][l];
    auto parameters=[&](int s){
#if ADAPTIVE_CURRENT && VECTOR_LAW
        if constexpr(adaptive){
            uint4 a;
#if BANK_PASS
            if constexpr(!Cached)return make_uint4(pack_half2(p->kinetics[0][s][l]),
                pack_half2(p->kinetics[1][s][l]),pack_half2(p->kinetics[2][s][l]),pack_half2(p->b[s][l]));
#endif
            unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(joint+32*s+l));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3},[%4];"
                       :"=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w):"r"(addr):"memory");
            return a;
        }
#elif ADAPTIVE_CURRENT
        if constexpr(adaptive)return make_uint4(0,0,0,pack_half2(delayed(3,s)));
#endif
        return make_uint4(0,0,0,pack_half2(bias[s]));
    };
    #pragma unroll
    for(int g=0;g<G;++g){
        edge[g][0]=p->edge[g][0][l];edge[g][1]=p->edge[g][1][l];back[g]=p->back[g][l];
    }
    P v[J]={},sp[J]={};
    unsigned count[J]={};
    float state[3]={};Feedback initial=0;
    if constexpr(Kind==CLOSED || team){
        if(j.world!=3)for(int k=0;k<j.channels;++k)state[k]=j.initial[r*j.channels+k];
#if !TOKEN_TABLE
        initial=j.x[r*32+l];
#endif
    }
#if BANK_PASS
    if constexpr(Split){
        if(begin){
            constexpr int planes=2+ADAPTIVE_CURRENT+(Kind==COUNT);
            unsigned *base=saved+((size_t(e)*j.batch+r)*planes*J*32)+l;
            #pragma unroll
            for(int h=0;h<J;h++){
                v[h]=unpack_half2(base[(0)*J*32+h*32]);
                sp[h]=unpack_half2(base[(1)*J*32+h*32]);
#if ADAPTIVE_CURRENT
                slow[h]=unpack_half2(base[(2)*J*32+h*32]);
#endif
                if constexpr(Kind==COUNT)count[h]=base[(2+ADAPTIVE_CURRENT)*J*32+h*32];
            }
        }
    }
#endif
#if BANK_PASS
    int start_tick=Split?begin:0,stop_tick=Split?end:j.ticks;
#else
    int start_tick=0,stop_tick=j.ticks;
#endif
    #pragma unroll 1
    for(int t=start_tick;t<stop_tick;++t){
        unsigned lo=0,hi=0;
        if(!team || threadIdx.x<32){
#if BANK_PASS && ROLL_BANK
        constexpr bool from_state=true;
        float projection=j.encoder[j.channels*32+l];
        for(int d=0;d<j.channels;d++)
            projection=fmaf(j.initial[size_t(r)*j.channels+d],j.encoder[d*32+l],projection);
        initial=tanhf(projection);
#else
        constexpr bool from_state=Kind==CLOSED || team;
#endif
        P drive=__float2half2_rn(0.f);
#if TOKEN_TABLE
        const P *incoming=t?j.token_drive+size_t(initial)*units:j.first_drive+size_t(r)*units;
        unsigned bits=__ballot_sync(ALL,l<region_snn::portal_lanes && (pack_half2(sp[A])&65535u));
        drive=__float2half2_rn(PORTAL_CURRENT(bits));
        auto current=[&](int h){return __hadd2(drive,incoming[(h%groups)*32+l]);};
#elif INPUT_BANKS
        cell_law::Input<from_state> feed;
        if constexpr(!bare){
            unsigned bits=__ballot_sync(ALL,l<region_snn::portal_lanes && (pack_half2(sp[A])&65535u));
            feed.start(j.x,j.mix,INPUT_BANKS,at(j,r,t),l,initial,PORTAL_CURRENT(bits));
        }
        auto current=[&](int h){return bare?drive:feed.get(h);};
#else
        if constexpr(!bare){
            float x=from_state?initial:j.x[at(j,r,t)*32+l];
            unsigned bits=__ballot_sync(ALL,l<region_snn::portal_lanes && (pack_half2(sp[A])&65535u));
            drive=__hadd2(__float2half2_rn(PORTAL_CURRENT(bits)),__floats2half2_rn(x,-x));
        }
        auto current=[&](int){return drive;};
#endif
        auto update=[&](int h,P input,uint4 params){
            P leak=__float2half2_rn(FAST_LIF_LEAK),threshold=__float2half2_rn(1.f);
            if constexpr(!literal){
                unsigned a,b;
#if BANK_PASS
                if constexpr(!Cached){uint2 pair=p->lt[h][l];a=pair.x;b=pair.y;}
                else
#endif
                {
                unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dyn+h*32+l));
                asm volatile("ld.shared.v2.u32 {%0,%1},[%2];":"=r"(a),"=r"(b):"r"(addr):"memory");
                }
                leak=unpack_half2(a);threshold=unpack_half2(b);
            }
#if ADAPTIVE_CURRENT
            if constexpr(adaptive)input=__hsub2(input,slow[h]);
#endif
            P value=__hfma2(leak,v[h],input);
            unsigned f=__hge2_mask(value,threshold);
            sp[h]=unpack_half2(f&0x3c003c00u);
            if constexpr(CELL_RESET==2)v[h]=__hfma2(__hneg2(threshold),sp[h],value);
            else v[h]=unpack_half2(pack_half2(value)&~f);
#if ADAPTIVE_CURRENT
            if constexpr(adaptive){
#if VECTOR_LAW
                P q=__hmul2(unpack_half2(params.x),slow[h]);
                q=__hfma2(unpack_half2(params.z),sp[h],q);
                slow[h]=__hfma2(unpack_half2(params.y),CELL_RESET==1?v[h]:value,q);
#else
                P q=__hmul2(delayed(0,h),slow[h]);
                q=__hfma2(delayed(2,h),sp[h],q);
                slow[h]=__hfma2(delayed(1,h),CELL_RESET==1?v[h]:value,q);
#endif
            }
#endif
            if constexpr(Kind==COUNT)count[h]+=f&0x00010001u;
            if constexpr(Kind==BITS || Kind==CLOSED || team){
                unsigned x=(f&0x00010001u)<<(h&15);
                if(h<16)lo|=x;else hi|=x;
            }
        };
        P old[G];
        #pragma unroll
        for(int g=0;g<G;++g){
            int u=region_snn::tensor_slot<1>(g);
            old[g]=sp[A+g];
            uint4 par=parameters(A+g);
            P y=__hadd2(unpack_half2(par.w),current(A+g));
            y=__hfma2(edge[g][0],sp[u],y);
            y=__hfma2(edge[g][1],sp[u+2],y);
            update(A+g,y,par);
        }
        // Follow the selected cycle, keeping exactly two words across the wrap.
        P first=sp[2*order[0]],second=sp[2*order[0]+1];
        #pragma unroll
        for(int i=0;i<M;++i){
            int m=order[i],src=order[(i+1)%M];
            P a=i==M-1?first:sp[2*src],b=i==M-1?second:sp[2*src+1];
            if constexpr(use_amplitude){
#if BANK_PASS
                if constexpr(!Cached){
                    a=__hmul2(a,p->gain[2*src][l]);b=__hmul2(b,p->gain[2*src+1][l]);
                }else
#endif
                {
                a=__hmul2(a,unpack_half2(amp[64*src+l]));
                b=__hmul2(b,unpack_half2(amp[64*src+32+l]));
                }
            }
            SpikeTile z={{pack_half2(a),pack_half2(b)}};
            uint4 left=parameters(2*m),right=parameters(2*m+1);
            SpikeTile acc={{left.w,right.w}};
            add_half_synapses(acc,row[m],z);
            #pragma unroll
            for(int k=0;k<2;++k){
                int h=2*m+k;
                P q=unpack_half2(acc.b[k]);
                if(h<G)q=__hfma2(back[h],old[h],q);
                update(h,__hadd2(q,current(h)),k?right:left);
            }
        }
        if constexpr(Kind==BITS){
#if BANK_PASS
            for(int k=0;k<j.classes;k++){
                const float *w=j.reader+size_t(k)*(C+1);
                float y=0;
                #pragma unroll
                for(int h=0;h<J;++h){
                    unsigned pair=(h<16?lo:hi)>>(h&15);
                    y=fmaf(float(pair&1),w[64*h+l],y);
                    y=fmaf(float((pair>>16)&1),w[64*h+32+l],y);
                }
                y=reduce(y)+w[C];
#if ROLL_BANK
                if(!l)j.answers[size_t(r)*j.classes+k]=y;
#else
                if(!l)j.answers[at(j,r,t)*j.classes+k]=y;
#endif
            }
#else
            unsigned *dst=j.z+at(j,r,t)*64+l;
            dst[0]=lo;dst[32]=hi;
#endif
        }
        if constexpr(Kind==CLOSED)initial=advance(j,r,t,state,lo,hi);
        }
        if constexpr(team)initial=parallel_token(j,r,t,&votes,lo,hi);
    }
#if BANK_PASS
    if constexpr(Split){
        if(end<j.ticks){
            constexpr int planes=2+ADAPTIVE_CURRENT+(Kind==COUNT);
            unsigned *base=saved+((size_t(e)*j.batch+r)*planes*J*32)+l;
            #pragma unroll
            for(int h=0;h<J;h++){
                base[(0)*J*32+h*32]=pack_half2(v[h]);
                base[(1)*J*32+h*32]=pack_half2(sp[h]);
#if ADAPTIVE_CURRENT
                base[(2)*J*32+h*32]=pack_half2(slow[h]);
#endif
                if constexpr(Kind==COUNT)base[(2+ADAPTIVE_CURRENT)*J*32+h*32]=count[h];
            }
        }
    }
#endif
    if constexpr(final_state || Kind==COUNT){
        #pragma unroll
        for(int h=0;h<J;++h){
            size_t a=size_t(r)*C+64*h+l;
            if constexpr(Kind==COUNT){
                float norm=rsqrtf(float(j.ticks));
                j.answers[a]=float(count[h]&65535u)*norm;j.answers[a+32]=float(count[h]>>16)*norm;
            }else{
                j.answers[a]=__half2float(__low2half(v[h]));j.answers[a+32]=__half2float(__high2half(v[h]));
                j.z[a]=(pack_half2(sp[h])&65535u)!=0;j.z[a+32]=(pack_half2(sp[h])>>16)!=0;
            }
        }
    }
}

