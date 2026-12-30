// Integer coordinate descent for independent Mealy cells with a shared vote.
// The caller owns byte-sized symbols, uint32 keys and int64 reward differences.
// C ABI used by bank.py. The portable Python reference also supports q > 2.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <limits>
#include <stdexcept>

using I = int64_t;
using B = uint8_t;
using K = uint32_t;

struct Rule {
    B f, g0, g1;
    int out(int s) const { return s ? g1 : g0; }
    int state(int s) const { return (f >> s) & 1; }
};
static_assert(sizeof(Rule)==3);

struct Pair {
    I gain;
    Rule rule;
};

// Return all best (write,read) pairs for one cell. One chronological scan
// simultaneously propagates the four alternative states for each active key.
struct Workspace {
    std::vector<I> D, wt;
    std::vector<B> variants;
    std::vector<std::size_t> last;
    std::vector<std::array<I,4>> off;
    std::vector<std::array<I,5>> hist;
    std::vector<Pair> choice;
    std::vector<Rule> joint;
    std::vector<std::vector<B>> labels;
    std::vector<std::size_t> slot;
    std::vector<I> c0, c1;

    Workspace(std::size_t n, K keys, const K *x, const B *y, const B *use)
      : D(n+1), wt(n), variants(keys), last(keys), off(keys), choice(keys),
        joint(keys), labels(keys), slot(n) {
        // Allocate only observed (key, label) pairs. No V^2 candidate arrays.
        std::vector<std::size_t> start(keys);
        for (std::size_t i=0;i<n;++i) if (use[i])
            labels[x[i]].push_back(y[i]);
        std::size_t z=0;
        for (K k=0;k<keys;++k) {
            auto &v=labels[k];
            std::sort(v.begin(),v.end());
            v.erase(std::unique(v.begin(),v.end()),v.end());
            start[k]=z;
            z+=v.size();
        }
        for (std::size_t i=0;i<n;++i) if (use[i]) {
            auto &v=labels[x[i]];
            slot[i]=start[x[i]]+(std::lower_bound(v.begin(),v.end(),y[i])-v.begin());
        }
        hist.resize(z);
        c0.resize(z);
        c1.resize(z);
    }
};

static inline void choose(I z,B y,I &value,B &arg,B same) {
    if(z>value || (z==value && (y==same || (arg!=same && y<arg)))) {
        value=z;
        arg=y;
    }
}

static I best_all(Workspace &w, std::size_t n, K Kmax, const K *x, const B *y,
                  const B *reset, const B *use, const Rule *row, K &winner) {
    std::fill(w.hist.begin(),w.hist.end(),std::array<I,5>{});
    std::fill(w.off.begin(),w.off.end(),std::array<I,4>{});
    std::fill(w.last.begin(),w.last.end(),0);
    for (std::size_t i=n; i--;) {
        auto p=row[x[i]];
        w.D[i]=reset[i]?0:((int(p.g1==y[i])-int(p.g0==y[i]))*w.wt[i]
                            +(p.state(1)-p.state(0))*w.D[i+1]);
    }
    std::size_t reset_floor=0;
    int s=0;
    for (std::size_t i=0;i<n;++i) {
        K k=x[i];
        Rule p=row[k];
        if (reset[i]) {s=0; reset_floor=i+1;}
        // The four candidates carry differences in the low four bits.
        int prior=w.last[k] && w.last[k]>=reset_floor ? int(w.variants[k]) : 0;
        int u=prior ^ (s*15);
        int v=10 ^ (6 & u);
        int base=p.state(s);
        w.last[k]=i+1;
        w.variants[k]=B(v ^ (base*15));
        if (p.f==0 || p.f==3) reset_floor=i+1;
        s=base;
        I z=w.wt[i];
        int b0=p.g0==y[i], b1=p.g1==y[i];
        if (use[i]) {
            auto &h=w.hist[w.slot[i]];
            h[4]+=z;
            for(int f=0;f<4;++f) h[f]+=((u>>f)&1)*z;
        }
        for (int f=0;f<4;++f) {
            int old=(u>>f)&1;
            w.off[k][f]+=(((v>>f)&1)-p.state(old))*w.D[i+1]-(old?b1:b0)*z;
        }
    }
    I maxgain=0;
    winner=0;
    std::size_t j=0;
    for(K k=0;k<Kmax;++k) {
        auto p=row[k];
        Pair best{0,p};
        for(int f=0;f<4;++f) {
            Rule a{B(f),p.g0,p.g1};
            I w0=0,w1=0;
            std::size_t b=j;
            for(B label:w.labels[k]) {
                auto &h=w.hist[b++];
                choose(h[4]-h[f],label,w0,a.g0,p.g0);
                choose(h[f],label,w1,a.g1,p.g1);
            }
            I d=w.off[k][f]+w0+w1;
            if(d>best.gain || (d==best.gain && d>0 && f==p.f)) best={d,a};
        }
        j+=w.labels[k].size();
        w.choice[k]=best;
        w.joint[k]=best.rule;
        if(best.gain>maxgain) {winner=k;maxgain=best.gain;}
    }
    return maxgain;
}

extern "C" int changes(std::size_t n,K keys,const K *x,const B *y,const B *reset,
                       const B *use,const I *wt,const Rule *row,Rule *out,I *gain){
    try {
        Workspace w(n,keys,x,y,use);
        std::copy(wt,wt+n,w.wt.begin());
        K winner;
        best_all(w,n,keys,x,y,reset,use,row,winner);
        for(K k=0;k<keys;++k) {out[k]=w.choice[k].rule; gain[k]=w.choice[k].gain;}
        return 0;
    } catch(...) {return -1;}
}

static I evaluate(std::size_t n,const K *x,const B *y,const B *reset,
                  const Rule *p,const I *wt,I *counts,int sign) {
    int s=0;
    I z=0;
    for(std::size_t t=0;t<n;++t) {
        if(reset[t])s=0;
        auto a=p[x[t]];
        int hit=a.out(s)==y[t];
        if(wt && hit) z+=wt[t];
        if(counts) counts[t]+=sign*hit;
        s=a.state(s);
    }
    return z;
}

// Successive cells see updated votes. All read-only changes of one cell
// commute. For transitions, compare the joint proposal with the certified
// best single rewrite using the actual sequence, never the sum of deltas.
extern "C" int sweep(std::size_t n,K keys,K H,const K *x,const B *y,const B *reset,
                     const B *use,Rule *rows,const I *score,I *counts,I *stats,
                     int allow_write, int allow_read) {
    try {
        Workspace w(n,keys,x,y,use);
        std::fill(counts,counts+n,0);
        for(K h=0;h<H;++h)
            evaluate(n,x,y,reset,rows+std::size_t(h)*keys,nullptr,counts,1);
        std::fill(stats,stats+6,0);
        for(std::size_t t=0;t<n;++t) if(use[t]) stats[0]+=score[counts[t]];
        for(K h=0;h<H;++h) {
            Rule *p=rows+std::size_t(h)*keys;
            int s=0;
            std::fill(w.c0.begin(),w.c0.end(),0);
            std::fill(w.c1.begin(),w.c1.end(),0);
            I before=0;
            for(std::size_t t=0;t<n;++t) {
                if(reset[t])s=0;
                auto a=p[x[t]];
                int hit=a.out(s)==y[t];
                I m=(counts[t]-=hit);
                w.wt[t]=use[t]?score[m+1]-score[m]:0;
                if(use[t]) (s?w.c1:w.c0)[w.slot[t]]+=w.wt[t];
                if(hit)before+=w.wt[t];
                s=a.state(s);
            }
            if(allow_read) {
                std::size_t j=0;
                for(K k=0;k<keys;++k) {
                    auto a=p[k];
                    I u=0,v=0;
                    for(B label:w.labels[k]) {
                        choose(w.c0[j],label,u,p[k].g0,a.g0);
                        choose(w.c1[j],label,v,p[k].g1,a.g1);
                        ++j;
                    }
                    stats[2]+=int(a.g0!=p[k].g0)+int(a.g1!=p[k].g1);
                }
            }
            I base=evaluate(n,x,y,reset,p,w.wt.data(),nullptr,0);
            if(base<before)return -2;
            if(allow_write) {
                K winner;
                I best=best_all(w,n,keys,x,y,reset,use,p,winner);
                if(best>0) {
                    I both=evaluate(n,x,y,reset,w.joint.data(),w.wt.data(),nullptr,0)-base;
                    if(both>=best) {
                        for(K k=0;k<keys;++k)stats[3]+=w.joint[k].f!=p[k].f;
                        std::copy(w.joint.begin(),w.joint.end(),p);
                        ++stats[4];
                    } else {
                        stats[3]+=p[winner].f!=w.choice[winner].rule.f;
                        p[winner]=w.choice[winner].rule;
                        ++stats[5];
                    }
                    base+=std::max(best,both);
                }
            }
            if(evaluate(n,x,y,reset,p,w.wt.data(),counts,1)!=base)return -3;
        }
        for(std::size_t t=0;t<n;++t)if(use[t])stats[1]+=score[counts[t]];
        return 0;
    } catch(...) {return -1;}
}

extern "C" int eval_bank(std::size_t n,K keys,K H,K V,const K *x,const B *y,
                          const B *reset,const B *use,const Rule *rows,K *votes,B *pred) {
    try {
        std::vector<B> states(H,0);
        std::vector<K> count(V,0);
        std::vector<B> seen;
        seen.reserve(std::min(V,H));
        for(std::size_t i=0;i<n;++i) {
            if(reset[i]) std::fill(states.begin(),states.end(),0);
            K winner=0,maxc=0;
            for(K h=0;h<H;++h) {
                Rule p=rows[std::size_t(h)*keys+x[i]];
                int s=states[h];
                K token=p.out(s);
                states[h]=B(p.state(s));
                if(!count[token])seen.push_back(B(token));
                K v=++count[token];
                if(v>maxc || (v==maxc && token<winner)) {winner=token;maxc=v;}
            }
            pred[i]=B(winner);
            votes[i]=count[y[i]];
            for(B z:seen)count[z]=0;
            seen.clear();
        }
        return 0;
    } catch(...) {return -1;}
}
