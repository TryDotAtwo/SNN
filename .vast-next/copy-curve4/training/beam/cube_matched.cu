// Full FP32 cube baseline. One attended token per face. Each of its eight
// stickers has a private table of 6 color embeddings; no SNN or teacher.
// Matrices below are row major. cuBLAS sees the transposed views.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <algorithm>
#include "../shd/cube_rank.cuh"

namespace cube {
constexpr int B=32, F=6, D=512, H=8, L=D/H, E=D/16, M=2*D, J=736, O=37;
constexpr int T=B*F, R=F*D, EMB=96*6*E;
static_assert(L==64 && E==32);
constexpr int Q=EMB, A=Q+3*D*D, U=A+(D+1)*D, V=U+(D+1)*M;
constexpr int FC=V+(M+1)*D, OUT=FC+(R+1)*J, COUNT=OUT+(J+1)*O;
static_assert(COUNT==4406629);
constexpr unsigned MASK=0xffffffffu;

void ck(cudaError_t e){
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void ck(cublasStatus_t e){
    if(e!=CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr,"cuBLAS error %d\n",int(e));
        throw std::runtime_error("cuBLAS operation failed");
    }
}
template<typename T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n){ck(cudaMalloc(&p,n*sizeof(T)));}
    ~Buffer(){if(p) cudaFree(p);}
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    operator T*() const{return p;}
};
struct Handle {
    cublasHandle_t h;
    Handle(){ck(cublasCreate(&h));}
    ~Handle(){cublasDestroy(h);}
};
__device__ __forceinline__ float reduce(float x){
    #pragma unroll
    for(int s=16;s;s/=2) x+=__shfl_xor_sync(MASK,x,s);
    return x;
}
// One thread per slot/embedding coordinate. Backward sums all examples
// using a particular color, avoiding contended scatter updates.
__global__ void lookup(const uint8_t* board,const float* table,float* x,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n*R) return;
    int slot=(i/E)%96;
    x[i]=table[(slot*6+board[i/E])*E+i%E];
}
__global__ void unlookup(const uint8_t* board,const float* gx,float* grad){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=EMB) return;
    int slot=i/(6*E),color=(i/E)%6;
    float value=0;
    for(int b=0;b<B;++b) {
        int s=b*96+slot;
        if(board[s]==color) value+=gx[s*E+i%E];
    }
    grad[i]=value;
}
__global__ void norm(const float* x,float* out,float* inv){
    int row=blockIdx.x, start=row*D+threadIdx.x;
    float sum=0;
    #pragma unroll
    for(int j=0;j<D;j+=32) {float v=x[start+j];sum+=v*v;}
    float scale=rsqrtf(reduce(sum)/D+1e-5f);
    if(!threadIdx.x) inv[row]=scale;
    #pragma unroll
    for(int j=0;j<D;j+=32) out[start+j]=scale*x[start+j];
}
__global__ void dnorm(const float* out,const float* inv,const float* dy,
                     const float* bypass,float* dx){
    int row=blockIdx.x, start=row*D+threadIdx.x;
    float dot=0;
    #pragma unroll
    for(int j=0;j<D;j+=32) dot+=out[start+j]*dy[start+j];
    float proj=reduce(dot)/D;
    #pragma unroll
    for(int j=0;j<D;j+=32) {
        int k=start+j;
        dx[k]=inv[row]*(dy[k]-proj*out[k])+(bypass?bypass[k]:0.f);
    }
}
template<int N,bool relu> __global__ void finish(float* y,const float* bias,const float* residual,int rows){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<rows*N) {
        float v=y[i]+bias[i%N]+(residual?residual[i]:0.f);
        y[i]=relu?fmaxf(v,0.f):v;
    }
}
template<int N> __global__ void dbias(const float* dy,float* db,int rows){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<N) {
        float v=0;
        for(int r=0;r<rows;++r) v+=dy[r*N+i];
        db[i]=v;
    }
}
__global__ void drelu(float* dy,const float* y,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n && y[i]<=0.f) dy[i]=0.f;
}

// One warp per (board, query token, head), two coordinates per lane.
// No materialized [batch, heads, tokens, tokens] GEMM call sequence.
__global__ void attention(const float* qkv,float* probs,float* y){
    int row=blockIdx.x/H, h=blockIdx.x%H, offset=h*L+threadIdx.x;
    int base=(row/F)*F*(3*D)+offset;
    const float* q=qkv+row*3*D+offset;
    float s[F], maximum=-CUDART_INF_F, sum=0;
    #pragma unroll
    for(int j=0;j<F;++j){
        const float* k=qkv+base+j*3*D+D;
        s[j]=0.125f*reduce(q[0]*k[0]+q[32]*k[32]);
        maximum=fmaxf(maximum,s[j]);
    }
    #pragma unroll
    for(int j=0;j<F;++j){s[j]=expf(s[j]-maximum);sum+=s[j];}
    float a=0,b=0;
    #pragma unroll
    for(int j=0;j<F;++j){
        float p=s[j]/sum;
        if(!threadIdx.x) probs[blockIdx.x*F+j]=p;
        const float* v=qkv+base+j*3*D+2*D;
        a+=p*v[0]; b+=p*v[32];
    }
    y[row*D+offset]=a; y[row*D+offset+32]=b;
}
__global__ void dq_scores(const float* qkv,const float* probs,const float* dy,float* dqkv,float* ds){
    int row=blockIdx.x/H, h=blockIdx.x%H, offset=h*L+threadIdx.x;
    int base=(row/F)*F*(3*D)+offset;
    const float* g=dy+row*D+offset;
    const float* p=probs+blockIdx.x*F;
    float dp[F], dot=0;
    #pragma unroll
    for(int j=0;j<F;++j){
        const float* v=qkv+base+j*3*D+2*D;
        dp[j]=reduce(g[0]*v[0]+g[32]*v[32]);
        dot+=p[j]*dp[j];
    }
    float a=0,b=0;
    #pragma unroll
    for(int j=0;j<F;++j){
        float grad=p[j]*(dp[j]-dot)*0.125f;
        if(!threadIdx.x) ds[blockIdx.x*F+j]=grad;
        const float* k=qkv+base+j*3*D+D;
        a+=grad*k[0]; b+=grad*k[32];
    }
    dqkv[row*3*D+offset]=a; dqkv[row*3*D+offset+32]=b;
}
// Each key belongs to one warp. Gather rather than atomically scattering
// the six contributions to its key and value derivatives.
__global__ void dkv(const float* qkv,const float* p,const float* dy,const float* ds,float* dqkv){
    int row=blockIdx.x/H, h=blockIdx.x%H, offset=h*L+threadIdx.x;
    float ka=0,kb=0,va=0,vb=0;
    #pragma unroll
    for(int i=0;i<F;++i){
        int source=(row/F)*F+i, index=(source*H+h)*F+(row%F);
        const float* q=qkv+source*3*D+offset;
        const float* g=dy+source*D+offset;
        ka+=ds[index]*q[0]; kb+=ds[index]*q[32];
        va+=p[index]*g[0]; vb+=p[index]*g[32];
    }
    float* k=dqkv+row*3*D+D+offset;
    k[0]=ka; k[32]=kb; k[D]=va; k[D+32]=vb;
}
__global__ void objective(const float* scores,const float* target,float* grad,float rank_weight){
    const int j=threadIdx.x;
    const int base=blockIdx.x*O;
    float x=scores[base+j], y=j+32<O-1?scores[base+j+32]:-CUDART_INF_F;
    float mx=fmaxf(x,y);
    #pragma unroll
    for(int s=16;s;s/=2)mx=fmaxf(mx,__shfl_xor_sync(MASK,mx,s));
    float a=expf(x-mx),b=expf(y-mx),sum=reduce(a+b);
    grad[base+j]=(a/sum-target[base+j])/B;
    if(j+32<O-1)grad[base+j+32]=(b/sum-target[base+j+32])/B;
    if(j+32==O-1)grad[base+j+32]=8.f*(scores[base+j+32]-target[base+j+32])/B;
}
__global__ void adam(float* x,const float* grad,float* m,float* v,float c1,float c2){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=COUNT) return;
    // The embedding and the last linear projection correspond to SNN I/O.
    // Match the intervening block to the native recurrent group's Adam.
    #ifdef CUBE_MATCH_CORE
    const bool core = i >= Q && i < OUT;
    float g = core ? fminf(1.f, fmaxf(-1.f, grad[i])) : grad[i];
    float first=.9f*m[i]+.1f*g;
    float second=.999f*v[i]+.001f*g*g;
    #else
    float g=grad[i];
    float first=.9f*m[i]+(1.f-.9f)*g;
    float second=.999f*v[i]+(1.f-.999f)*g*g;
    #endif
    m[i]=first; v[i]=second;
    #ifdef CUBE_MATCH_CORE
    x[i]-=(core ? .0003f : .001f)*(first*c1)/(sqrtf(second*c2)+(core ? 1.e-7f : 1.e-8f));
    #else
    x[i]-=.001f*(first*c1)/(sqrtf(second*c2)+1e-8f);
    #endif
}

// One model scores a single frontier at a time. Stable pinned addresses and
// one workspace are shared by the shape-specific graphs. A blocking stream
// observes earlier default-stream weight uploads and optimizer steps.
struct Replay {
    static constexpr int limit=32;
    Handle blas;
    Buffer<uint8_t> workspace{8*1024*1024};
    cudaStream_t stream=nullptr;
    uint8_t* input=nullptr;
    float* output=nullptr;
    cudaGraphExec_t exec[limit+1]{};
    void init(){
        ck(cudaStreamCreate(&stream));
        ck(cudaMallocHost(&input,limit*96));
        ck(cudaMallocHost(&output,limit*O*sizeof(float)));
        ck(cublasSetMathMode(blas.h,CUBLAS_PEDANTIC_MATH));
        ck(cublasSetStream(blas.h,stream));
        ck(cublasSetWorkspace(blas.h,workspace.p,8*1024*1024));
    }
    ~Replay(){
        if(stream) cudaStreamSynchronize(stream);
        for(auto e:exec) if(e) cudaGraphExecDestroy(e);
        if(input) cudaFreeHost(input);
        if(output) cudaFreeHost(output);
        if(stream) cudaStreamDestroy(stream);
    }
};

struct Model {
    Handle blas;
    Buffer<float> w{COUNT}, dw{COUNT}, momentum{2*COUNT};
    Buffer<uint8_t> board{B*96};
    Buffer<float> target{B*O}, x{T*D}, nx{T*D}, qkv{T*3*D}, prob{T*H*F}, mixed{T*D};
    Buffer<float> y{T*D}, ny{T*D}, ff{T*M}, z{T*D}, nz{T*D}, hidden{B*J}, scores{B*O};
    Buffer<float> ix{T}, iy{T}, iz{T};
    Buffer<float> gs{B*O}, gh{B*J}, gff{T*M}, gn{T*D}, gz{T*D}, gy{T*D};
    Buffer<float> gm{T*D}, gqkv{T*3*D}, gp{T*H*F};
    unsigned steps=0;
    const float rank_weight=cube_rank::configured_weight();
    const bool graph=[](){const char* v=std::getenv("CUBE_GRAPH"); return v && !std::strcmp(v,"1");}();
    std::unique_ptr<Replay> replay;
    explicit Model(unsigned seed) {
        ck(cublasSetMathMode(blas.h,CUBLAS_PEDANTIC_MATH));
        std::vector<float> host(COUNT,0.f);
        uint64_t state=seed;
        auto init=[&](int off,int n,float range) {
            for(int i=0;i<n;++i) {
                uint64_t v=(state+=0x9e3779b97f4a7c15ull);
                v=(v^(v>>30))*0xbf58476d1ce4e5b9ull;
                v=(v^(v>>27))*0x94d049bb133111ebull;
                v^=v>>31;
                host[off+i]=(float(v>>40)/8388608.f-1.f)*range;
            }
        };
        init(0,EMB,sqrtf(3.f));
        init(Q,3*D*D,sqrtf(3.f/D));
        init(A,D*D,sqrtf(3.f/D));
        init(U,D*M,sqrtf(6.f/(D+M)));
        init(V,M*D,sqrtf(6.f/(M+D)));
        init(FC,R*J,sqrtf(6.f/(R+J)));
        init(OUT,J*O,.1f*sqrtf(6.f/(J+O)));
        host.back()=.5f;
        set_weights(host);
    }
    void set_weights(const std::vector<float>& host) {
        ck(cudaMemcpy(w,host.data(),COUNT*sizeof(float),cudaMemcpyHostToDevice));
        ck(cudaMemset(momentum,0,2*COUNT*sizeof(float)));
        steps=0;
    }
    static void validate(int n,const uint8_t* boards) {
        if(!boards) throw std::invalid_argument("missing boards");
        for(int i=0;i<n*96;++i) if(boards[i]>=6) throw std::invalid_argument("invalid color");
    }
    void input(int n,const uint8_t* boards,const float* targets=nullptr) {
        validate(n,boards);
        ck(cudaMemcpy(board,boards,n*96,cudaMemcpyHostToDevice));
        if(targets) ck(cudaMemcpy(target,targets,n*O*sizeof(float),cudaMemcpyHostToDevice));
    }
    template<int K,int N,bool activation=false,bool bias=true>
    void linear(cudaStream_t s,cublasHandle_t h,int n,int pos,const float* src,float* dst,const float* skip=nullptr){
        float one=1.f,zero=0.f;
        ck(cublasSgemm(h,CUBLAS_OP_N,CUBLAS_OP_N,N,n,K,&one,w.p+pos,N,src,K,&zero,dst,N));
        if constexpr(bias) finish<N,activation><<<(n*N+255)/256,256,0,s>>>(dst,w.p+pos+K*N,skip,n);
    }
    template<int K,int N,bool bias=true>
    void backward_linear(int n,int pos,const float* src,const float* grad,float* dsrc){
        float one=1.f,zero=0.f;
        ck(cublasSgemm(blas.h,CUBLAS_OP_N,CUBLAS_OP_T,N,K,n,&one,grad,N,src,K,&zero,dw.p+pos,N));
        ck(cublasSgemm(blas.h,CUBLAS_OP_T,CUBLAS_OP_N,K,n,N,&one,w.p+pos,N,grad,N,&zero,dsrc,K));
        if constexpr(bias) dbias<N><<<(N+127)/128,128>>>(grad,dw.p+pos+K*N,n);
    }
    void forward(int n,cudaStream_t s=nullptr,cublasHandle_t h=nullptr){
        if(!h) h=blas.h;
        int t=n*F;
        lookup<<<(n*R+255)/256,256,0,s>>>(board,w,x,n);
        norm<<<t,32,0,s>>>(x,nx,ix);
        linear<D,3*D,false,false>(s,h,t,Q,nx,qkv);
        attention<<<t*H,32,0,s>>>(qkv,prob,mixed);
        linear<D,D>(s,h,t,A,mixed,y,x);
        norm<<<t,32,0,s>>>(y,ny,iy);
        linear<D,M,true>(s,h,t,U,ny,ff);
        linear<M,D>(s,h,t,V,ff,z,y);
        norm<<<t,32,0,s>>>(z,nz,iz);
        linear<R,J,true>(s,h,n,FC,nz,hidden);
        linear<J,O>(s,h,n,OUT,hidden,scores);
        ck(cudaGetLastError());
    }
    void graph_many(int n,const uint8_t* boards,float* host){
        validate(n,boards);
        if(!replay){
            auto r=std::make_unique<Replay>();
            r->init();
            replay=std::move(r);
        }
        auto& r=*replay;
        std::memcpy(r.input,boards,n*96);
        if(!r.exec[n]){
            auto enqueue=[&](){
                ck(cudaMemcpyAsync(board.p,r.input,n*96,cudaMemcpyHostToDevice,r.stream));
                forward(n,r.stream,r.blas.h);
                ck(cudaMemcpyAsync(r.output,scores.p,n*O*sizeof(float),cudaMemcpyDeviceToHost,r.stream));
            };
            enqueue(); // resolve shape-dependent library initialization outside capture
            ck(cudaStreamSynchronize(r.stream));
            cudaGraph_t captured=nullptr;
            ck(cudaStreamBeginCapture(r.stream,cudaStreamCaptureModeThreadLocal));
            try {enqueue();}
            catch(...){
                cudaStreamEndCapture(r.stream,&captured);
                if(captured) cudaGraphDestroy(captured);
                throw;
            }
            ck(cudaStreamEndCapture(r.stream,&captured));
            auto status=cudaGraphInstantiate(&r.exec[n],captured,nullptr,nullptr,0);
            cudaGraphDestroy(captured);
            ck(status);
        }
        ck(cudaGraphLaunch(r.exec[n],r.stream));
        ck(cudaStreamSynchronize(r.stream));
        std::memcpy(host,r.output,n*O*sizeof(float));
    }
    void backward(){
        objective<<<B,32>>>(scores,target,gs,rank_weight);
        backward_linear<J,O>(B,OUT,hidden,gs,gh);
        drelu<<<(B*J+255)/256,256>>>(gh,hidden,B*J);
        backward_linear<R,J>(B,FC,nz,gh,gn);
        dnorm<<<T,32>>>(nz,iz,gn,nullptr,gz);
        backward_linear<M,D>(T,V,ff,gz,gff);
        drelu<<<(T*M+255)/256,256>>>(gff,ff,T*M);
        backward_linear<D,M>(T,U,ny,gff,gn);
        dnorm<<<T,32>>>(ny,iy,gn,gz,gy);
        backward_linear<D,D>(T,A,mixed,gy,gm);
        dq_scores<<<T*H,32>>>(qkv,prob,gm,gqkv,gp);
        dkv<<<T*H,32>>>(qkv,prob,gm,gp,gqkv);
        backward_linear<D,3*D,false>(T,Q,nx,gqkv,gn);
        dnorm<<<T,32>>>(nx,ix,gn,gy,gz);
        unlookup<<<(EMB+255)/256,256>>>(board,gz,dw);
        ck(cudaGetLastError());
    }
    void update(){
        ++steps;
        adam<<<(COUNT+255)/256,256>>>(w,dw,momentum,momentum.p+COUNT,
            1.f/(1.f-powf(.9f,float(steps))),1.f/(1.f-powf(.999f,float(steps))));
        ck(cudaGetLastError());
    }
    void output(int n,float* host){
        ck(cudaMemcpy(host,scores,n*O*sizeof(float),cudaMemcpyDeviceToHost));
    }
    void checkpoint(const char* path,bool save){
        if(!path) throw std::invalid_argument("missing checkpoint path");
        constexpr uint64_t magic=0x3147424542554353ull;
        std::vector<float> host(COUNT);
        if(save){
            ck(cudaMemcpy(host.data(),w,COUNT*sizeof(float),cudaMemcpyDeviceToHost));
            std::ofstream file(path,std::ios::binary);
            file.write(reinterpret_cast<const char*>(&magic),sizeof(magic));
            file.write(reinterpret_cast<const char*>(host.data()),COUNT*sizeof(float));
            file.close();
            if(!file) throw std::runtime_error("cannot write cube weights");
        } else {
            std::ifstream file(path,std::ios::binary);
            uint64_t id=0;
            file.read(reinterpret_cast<char*>(&id),sizeof(id));
            file.read(reinterpret_cast<char*>(host.data()),COUNT*sizeof(float));
            if(!file || id!=magic || file.peek()!=EOF) throw std::runtime_error("invalid cube weights");
            set_weights(host);  // inference checkpoint; a new optimizer on load
        }
    }
};

template<class F> int guard(F op){
    try { op(); return 0; }
    catch(const std::exception& e){ std::fprintf(stderr,"cube_big: %s\n",e.what()); return 1; }
}
Model& model(void* p){
    if(!p) throw std::invalid_argument("null model");
    return *static_cast<Model*>(p);
}
} // namespace cube

extern "C" void* cube_big_create(unsigned seed){
    cube::Model* m=nullptr;
    cube::guard([&]{m=new cube::Model(seed);});
    return m;
}
extern "C" size_t cube_big_count(void* p){return p?cube::COUNT:0;}
extern "C" int cube_big_train(void* p,const uint8_t* boards,const float* targets,float* scores){
    return cube::guard([&]{
        if(!targets || !scores) throw std::invalid_argument("missing train buffer");
        auto& m=cube::model(p);
        m.input(cube::B,boards,targets);
        m.forward(cube::B);
        m.backward();
        m.update();
        m.output(cube::B,scores);
    });
}
extern "C" int cube_big_predict(void* p,const uint8_t* board,float* scores){
    return cube::guard([&]{
        if(!scores) throw std::invalid_argument("missing score buffer");
        auto& m=cube::model(p);
        m.input(1,board);
        m.forward(1);
        m.output(1,scores);
    });
}
extern "C" int cube_big_many(void* p,const uint8_t* board,float* scores,int n){
    return cube::guard([&]{
        if(!scores || n<1 || n>cube::B) throw std::invalid_argument("bad frontier shape");
        auto& m=cube::model(p);
        if(m.graph && n<=cube::Replay::limit) return m.graph_many(n,board,scores);
        m.input(n,board);
        m.forward(n);
        m.output(n,scores);
    });
}
extern "C" int cube_big_save(void* p,const char* path){
    return cube::guard([&]{cube::model(p).checkpoint(path,true);});
}
extern "C" int cube_big_load(void* p,const char* path){
    return cube::guard([&]{cube::model(p).checkpoint(path,false);});
}
extern "C" void cube_big_destroy(void* p){delete static_cast<cube::Model*>(p);}

// Check the derivative of the mean loss on the caller's first actual batch.
// One centered directional derivative per logical matrix, including separate
// Q, K and V slices. No optimizer steps. Restore the FP32 weights exactly.
extern "C" int cube_big_check(void* p,const uint8_t* boards,const float* targets){
    using namespace cube;
    return guard([&]{
        if(!targets) throw std::invalid_argument("missing check target");
        auto& m=model(p);
        m.input(B,boards,targets);
        m.forward(B);
        m.backward();
        std::vector<float> original(COUNT),grad(COUNT),result(B*O);
        ck(cudaMemcpy(original.data(),m.w,COUNT*sizeof(float),cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(grad.data(),m.dw,COUNT*sizeof(float),cudaMemcpyDeviceToHost));
        auto loss=[&](){
            m.forward(B);
            m.output(B,result.data());
            double total=0;
            for(int b=0;b<B;++b){
                auto z=result.data()+b*O;
                auto t=targets+b*O;
                double mx=z[0],zsum=0;
                for(int a=1;a<O-1;++a) mx=std::fmax(mx,double(z[a]));
                for(int a=0;a<O-1;++a){
                    zsum+=std::exp(double(z[a])-mx);
                    total-=double(z[a])*t[a];
                }
                const double dv=double(z[O-1])-t[O-1];
                total+=mx+std::log(zsum)+4.*dv*dv;
                if(m.rank_weight>0.f) total+=cube_rank::loss(z,t,m.rank_weight);
            }
            return total/B;
        };
        struct Slice {const char* name; int pos,rows,width,stride;};
        const Slice slices[]={
            {"embed",0,96*6,E,E},{"query",Q,D,D,3*D},{"key",Q+D,D,D,3*D},
            {"value",Q+2*D,D,D,3*D},{"project",A,D,D,D},{"ffin",U,D,M,M},
            {"ffout",V,M,D,D},{"flat",FC,R,J,J},{"prediction",OUT,J,O,O}
        };
        bool ok=true;
        for(auto s:slices){
            double length=0;
            for(int r=0;r<s.rows;++r) for(int c=0;c<s.width;++c){
                double g=grad[s.pos+r*s.stride+c]; length+=g*g;
            }
            length=std::sqrt(length);
            if(!(length>0 && std::isfinite(length))) throw std::runtime_error("invalid gradient norm");
            const int words=(s.rows-1)*s.stride+s.width;
            const double eps=s.pos==OUT?0.0005:0.004;
            auto eval=[&](double step){
                std::vector<float> part(original.begin()+s.pos,original.begin()+s.pos+words);
                for(int r=0;r<s.rows;++r) for(int c=0;c<s.width;++c){
                    int j=r*s.stride+c;
                    part[j]=float(part[j]+step*grad[s.pos+j]/length);
                }
                ck(cudaMemcpy(m.w.p+s.pos,part.data(),words*sizeof(float),cudaMemcpyHostToDevice));
                return loss();
            };
            double plus=eval(eps), minus=eval(-eps);
            ck(cudaMemcpy(m.w.p+s.pos,original.data()+s.pos,words*sizeof(float),cudaMemcpyHostToDevice));
            double fd=(plus-minus)/(2*eps),err=std::abs(fd-length)/length;
            std::fprintf(stderr,"cube_big_check %s analytic=%.7g numerical=%.7g rel=%.4g\n",s.name,length,fd,err);
            ok=ok && err<0.08;
        }
        if(!ok) throw std::runtime_error("cube first batch gradient discrepancy");
    });
}
