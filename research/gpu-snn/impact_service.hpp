// SPDX-License-Identifier: Apache-2.0
// Inserted into the batch-one service after definition of request.
    check(mode=="service"&&!fits&&argc==7&&std::string(argv[5])=="TEST","impact service arguments");
    auto arm=symbol<void(*)(int)>(so,"impact_arm");
    auto tape=symbol<int(*)(uint32_t*,int)>(so,"impact_read");
    const int size=ticks*r;
    check(r>0&&d>0&&ticks>=2&&size<(INT32_MAX-2)/2,"packet index");
    std::vector<uint32_t> reference(size),edited(size),c0(d),c1(d);
    uint64_t rng=1;
    auto rank=[&](uint64_t n){
        uint64_t y;
        do{
            y=(rng+=0x9e3779b97f4a7c15ULL);
            y=(y^(y>>30))*0xbf58476d1ce4e5b9ULL;
            y=(y^(y>>27))*0x94d049bb133111ebULL;
            y^=y>>31;
        }while(y<(uint64_t(0)-n)%n);
        return y%n;
    };
    std::ofstream result(prefix+".csv");
    result<<"i,y,base,published,rank,region,generation,amount,previous,mode,pred,changed_words,l1_words,regions,return_tick,first,last,changed_bins,l1_bins\n";
    auto pop=[](uint32_t w){return __builtin_popcount(w);};
    int correct=0,eligible=0,identical=0,flips[2]={};
    for(int i=0;i<n;i++){
        arm(1);
        int pred=request(i);
        check(!counts(c0.data())&&!tape(reference.data(),size),"unperturbed readback");
        uint64_t total=0;
        for(int j=0;j<size;j++){
            check(j>=r||!reference[j],"nonempty initial message");
            total+=pop(reference[j]);
        }
        int pos=-1;
        uint64_t chosen=0;
        if(total){
            ++eligible;
            chosen=rank(total);
            uint64_t skip=chosen;
            for(int j=r;j<size;j++){
                uint64_t howmany=pop(reference[j]);
                if(skip<howmany){pos=j;break;}
                skip-=howmany;
            }
            check(pos>=r,"rank");
        }
        correct+=pred==labels_raw[i];
        if(pos<0){
            result<<i<<','<<labels_raw[i]<<','<<pred<<",0,-1,-1,-1,0,0,-1,"<<pred<<",0,0,0,0,0,0,0,0\n";
            continue;
        }
        const int value=pop(reference[pos]),prior=pop(reference[pos-r]),s=pos%r,g=pos/r;
        for(int mode_id:{0,1}){
            arm(2+2*pos+mode_id);
            int perturbed=request(i);
            check(!counts(c1.data())&&!tape(edited.data(),size),"intervention readback");
            int words=0,regions=0,bins=0,ret=0,first=0,last=0;
            int64_t l1=0,lb=0;
            std::vector<int> seen(r);
            for(int j=0;j<size;j++){
                if(j/r<=g)check(reference[j]==edited[j],"noncausal response");
                int delta=std::abs(pop(reference[j])-pop(edited[j]));
                if(!delta)continue;
                if(!first)first=j/r;
                last=j/r;
                if(j%r==s&&!ret)ret=last;
                if(!seen[j%r]++)++regions;
                ++words;l1+=delta;
            }
            for(int j=0;j<d;j++){
                bins+=c0[j]!=c1[j];
                lb+=std::abs(int64_t(c0[j])-int64_t(c1[j]));
            }
            if(mode_id&&prior==value){
                ++identical;
                check(reference==edited&&c0==c1&&pred==perturbed,"equal-count hold changed inference");
            }
            if(!bins)check(pred==perturbed,"equal counts changed class");
            flips[mode_id]+=pred!=perturbed;
            result<<i<<','<<labels_raw[i]<<','<<pred<<','<<total<<','<<chosen<<','<<s<<','<<g
                  <<','<<value<<','<<prior<<','<<mode_id<<','<<perturbed<<','<<words<<','<<l1
                  <<','<<regions<<','<<ret<<','<<first<<','<<last<<','<<bins<<','<<lb<<'\n';
        }
    }
    result.close();check(bool(result),"result file");
    std::printf("SPEECH,%d,%d,%d,%d,%d,%d,%d,%d\n",r,d,n,correct,eligible,identical,flips[0],flips[1]);
    symbol<void(*)(void*)>(so,"shd_destroy")(handle);
    return 0;
