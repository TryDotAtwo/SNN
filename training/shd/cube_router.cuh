#pragma once
// Host selection shares exactly the same feature extractor and tie break in
// training and search. The selector never sees the label, successor or depth.
namespace path25 {
class Router {
    static constexpr int B=shape::blocks, D=48*6*2, N=B*D;
    static_assert(B==46);
    enum class Policy { off, learn, frozen, permute, constant };
    Policy kind=Policy::off;
    const char* filename=nullptr;
    int budget=0;
    unsigned updates=0;
    std::vector<float> w, m, v, grad;
    float usage[B]{};
    uint64_t fixed=0;
    struct Input {
        uint16_t id[96];
        int n=0;
        float scale=0.f;
        Input(const uint8_t* before,const uint8_t* after) {
            for(int p=0;p<48;++p) if(before[p]!=after[p]) {
                id[n++]=6*p+before[p];
                id[n++]=288+6*p+after[p];
            }
            if(n) scale=1.f/std::sqrt(float(n));
        }
    };
    uint64_t top(const float* logits) const {
        int idx[B];
        for(int i=0;i<B;++i) idx[i]=i;
        std::nth_element(idx,idx+budget,idx+B,[&](int a,int b) {
            return logits[a]!=logits[b] ? logits[a]>logits[b] : a<b;
        });
        uint64_t mask=0;
        for(int j=0;j<budget;++j) mask|=1ull<<idx[j];
        return mask;
    }
    void file(bool write) {
        if(!filename || !*filename) throw std::invalid_argument("set CUBE_ROUTE_FILE to the router checkpoint");
        auto* f=std::fopen(filename,write?"wb":"rb");
        if(!f) throw std::runtime_error("cannot open route weights");
        uint32_t h[3]={0x31525443u,static_cast<unsigned>(budget),N};
        auto io=[&](void* p,size_t n) {
            return write ? std::fwrite(p,1,n,f)==n : std::fread(p,1,n,f)==n;
        };
        const bool ok=io(h,sizeof h) && h[0]==0x31525443u && h[1]==unsigned(budget) && h[2]==N
             && io(w.data(),N*sizeof(float)) && io(usage,sizeof usage);
        if(std::fclose(f)!=0 || !ok) throw std::runtime_error("route checkpoint format or budget mismatch");
    }
public:
    bool enabled() const {return kind!=Policy::off;}
    bool learning() const {return kind==Policy::learn;}
    void bind(bool train) {
        const char* s=std::getenv("CUBE_ROUTE");
        if(!s || !std::strcmp(s,"off")) return;
        if(!std::strcmp(s,"learn")) kind=Policy::learn;
        else if(!std::strcmp(s,"frozen")) kind=Policy::frozen;
        else if(!train && !std::strcmp(s,"permute")) kind=Policy::permute;
        else if(!train && !std::strcmp(s,"static")) kind=Policy::constant;
        else throw std::invalid_argument("bad CUBE_ROUTE");
        const char* k=std::getenv("CUBE_ROUTE_K");
        budget=k?std::atoi(k):32;
        if(budget<1 || budget>=B) throw std::invalid_argument("CUBE_ROUTE_K must be 1..45");
        filename=std::getenv("CUBE_ROUTE_FILE");
        w.resize(N);
        if(train) {
            uint32_t z=0x51ed270bu;
            for(auto& x:w) {
                z^=z<<13; z^=z>>17; z^=z<<5;
                x=(float(z>>8)/8388608.f-1.f)*.055f;
            }
            for(float& x:usage) x=float(budget)/B;
            if(learning()) {m.resize(N);v.resize(N);grad.resize(N);}
        } else {
            file(false);
            fixed=top(usage);
        }
        std::fprintf(stderr,"route policy=%s K=%d parameters=%d train=%d\n",s,budget,N,int(train));
    }
    void save() { if(enabled()) file(true); }
    uint64_t select(const uint8_t* before,const uint8_t* after) const {
        if(kind==Policy::constant) return fixed;
        const Input in(before,after);
        if(!in.n) return 0;
        float score[B]{};
        for(int i=0;i<in.n;++i) {
            const float* row=w.data()+B*in.id[i];
            for(int j=0;j<B;++j) score[j]+=row[j];
        }
        const uint64_t mask=top(score);
        if(kind==Policy::permute)
            return ((mask<<17)|(mask>>(B-17)))&((1ull<<B)-1);
        return mask;
    }
    void masks(const uint8_t* boards,uint32_t starts,unsigned* active) {
        int total=0,cnt[B]{},base=0;
        for(int s=0;s<32;++s) {
            if(starts&(1u<<s)) {
                base=s;
                for(int j=0;j<B;++j) active[base*B+j]=1;
                continue;
            }
            const uint64_t mask=select(boards+48*(s-1),boards+48*s);
            ++total;
            for(int j=0;j<B;++j) if(mask&(1ull<<j)) {
                active[base*B+j]|=1u<<(s-base);
                ++cnt[j];
            }
        }
        if(total) for(int j=0;j<B;++j) usage[j]+=.005f*(float(cnt[j])/total-usage[j]);
    }
    void update(const uint8_t* boards,uint32_t starts,const float* credit) {
        // Hard top-k in forward. On the backward pass project the gate
        // derivative onto sum(g)=K. This is a straight-through estimator,
        // not the derivative of the discontinuous ranking operation.
        if(!learning()) return;
        std::fill(grad.begin(),grad.end(),0.f);
        for(int s=1;s<32;++s) if(!(starts&(1u<<s))) {
            Input in(boards+48*(s-1),boards+48*s);
            float mean=0.f,g[B];
            for(int j=0;j<B;++j) {
                g[j]=credit[s*B+j]+.025f*(usage[j]-float(budget)/B);
                mean+=g[j];
            }
            for(int j=0;j<B;++j) g[j]=(g[j]-mean/B)*(in.scale/32.f);
            for(int i=0;i<in.n;++i) {
                float* row=grad.data()+B*in.id[i];
                for(int j=0;j<B;++j) row[j]+=g[j];
            }
        }
        ++updates;
        const float lr=.001f*std::sqrt(1.f-std::pow(.999f,float(updates)))/(1.f-std::pow(.9f,float(updates)));
        for(int i=0;i<N;++i) {
            const float g=grad[i];
            m[i]=.9f*m[i]+.1f*g;
            v[i]=.999f*v[i]+.001f*g*g;
            w[i]-=lr*m[i]/(std::sqrt(v[i])+1.e-8f);
        }
    }
};
} // namespace path25
