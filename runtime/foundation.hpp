#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace es {
#ifdef ES_SYNTHETIC_ONLY
constexpr int D=16, H=2, K=8, F=32, L=2, T=32, V=264, EOT=263;
#else
constexpr int D=512, H=8, K=64, F=1376, L=8, T=512, V=8192, EOT=8191;
#endif
constexpr int parameters = V*D + L*(4*D*D + 3*F*D + 2*D) + D;
static_assert(D==H*K && D%8==0 && F%8==0 && K%8==0);
#ifndef ES_SYNTHETIC_ONLY
static_assert(parameters==29499904);
#endif
using Vec = std::vector<float>;
using IDs = std::vector<int>;
inline void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Layer {
    Vec pre, qkv, out, mid, gateup, down;
};
struct Weights {
    Vec embedding, norm;
    std::array<Layer,L> layers;
};
struct Tensor {
    Vec* data;
    int rows, cols; // cols=0 denotes a vector
    int count() const { return rows * (cols ? cols : 1); }
};
inline std::map<std::string,Tensor> schema(Weights& w) {
    std::map<std::string,Tensor> s;
    s["token.weight"]={&w.embedding,V,D};
    s["final.weight"]={&w.norm,D,0};
    for (int i=0;i<L;++i) {
        auto& a=w.layers[i];
        const auto p="blocks."+std::to_string(i)+".";
        s[p+"pre.weight"]={&a.pre,D,0};
        s[p+"qkv.weight"]={&a.qkv,3*D,D};
        s[p+"out.weight"]={&a.out,D,D};
        s[p+"mid.weight"]={&a.mid,D,0};
        s[p+"gateup.weight"]={&a.gateup,2*F,D};
        s[p+"down.weight"]={&a.down,D,F};
    }
    return s;
}
inline float dot(const float* a, const float* b, int n) {
    // All three inner dimensions are multiples of eight.
    float sums[8]={};
    for (int i=0;i<n;i+=8)
        for (int j=0;j<8;++j) sums[j]+=a[i+j]*b[i+j];
    return std::accumulate(sums,sums+8,0.f);
}
inline void linear(const Vec& w,const float* x,float* y,int rows=D,int cols=D) {
    for (int i=0;i<rows;++i) y[i]=dot(w.data()+i*cols,x,cols);
}
inline void rms(const float* x,const Vec& gain,float* y) {
    const float scale=1.f/std::sqrt(dot(x,x,D)/D+1e-5f);
    for (int j=0;j<D;++j) y[j]=x[j]*scale*gain[j];
}
struct Rotary {
    Vec cosine, sine;
    Rotary():cosine(T*K/2),sine(T*K/2) {
        for (int pos=0;pos<T;++pos) for (int j=0;j<K/2;++j) {
            const float angle=static_cast<float>(pos)*std::pow(10000.f,-2.f*j/K);
            cosine[pos*K/2+j]=std::cos(angle);
            sine[pos*K/2+j]=std::sin(angle);
        }
    }
    void apply(float* x,int pos) const {
        for (int h=0;h<H;++h) for (int j=0;j<K/2;++j) {
            const int a=h*K+j;
            const int b=a+K/2;
            const float u=x[a],v=x[b],c=cosine[pos*K/2+j],s=sine[pos*K/2+j];
            x[a]=u*c-v*s;
            x[b]=v*c+u*s;
        }
    }
};
struct Cache {
    Vec keys=Vec(L*T*D), values=Vec(L*T*D);
    int used=0;
};
class Engine {
    const Weights& w;
    Rotary rotary;
    void block(const Layer& layer, float* x, float* keys, float* values,int pos) const {
        float n[D],q[3*D],att[D]={},output[D],scores[T];
        rms(x,layer.pre,n);
        linear(layer.qkv,n,q,3*D);
        std::copy_n(q+D,D,keys+pos*D);
        std::copy_n(q+2*D,D,values+pos*D);
        rotary.apply(q,pos);
        rotary.apply(keys+pos*D,pos);
        for (int h=0;h<D;h+=K) {
            float peak=-std::numeric_limits<float>::infinity();
            for (int t=0;t<=pos;++t) {
                scores[t]=dot(q+h,keys+t*D+h,K)/std::sqrt(static_cast<float>(K));
                peak=std::max(peak,scores[t]);
            }
            float sum=0;
            for (int t=0;t<=pos;++t) sum+=(scores[t]=std::exp(scores[t]-peak));
            for (int t=0;t<=pos;++t) {
                const float p=scores[t]/sum;
                for (int j=0;j<K;++j) att[h+j]+=p*values[t*D+h+j];
            }
        }
        linear(layer.out,att,output);
        for (int i=0;i<D;++i) x[i]+=output[i];
        rms(x,layer.mid,n);
        float gate[2*F];
        linear(layer.gateup,n,gate,2*F);
        for (int i=0;i<F;++i) gate[i]=gate[i]/(1.f+std::exp(-gate[i]))*gate[F+i];
        linear(layer.down,gate,output,D,F);
        for (int i=0;i<D;++i) x[i]+=output[i];
    }
    Vec project(const float* x) const {
        float n[D];
        Vec result(V);
        rms(x,w.norm,n);
        linear(w.embedding,n,result.data(),V);
        for (float v:result) require(std::isfinite(v),"nonfinite logits");
        return result;
    }
    void embed(int id,float* x) const {
        require(id>=0 && id<V,"invalid ID");
        std::copy_n(w.embedding.data()+id*D,D,x);
    }
public:
    explicit Engine(const Weights& model):w(model) {}
    Vec push(Cache& c,int id,bool logits=true) const {
        require(c.keys.size()==L*T*D && c.values.size()==L*T*D && c.used>=0 && c.used<T,"context full");
        float x[D];
        embed(id,x);
        for (int i=0;i<L;++i)
            block(w.layers[i],x,c.keys.data()+i*T*D,c.values.data()+i*T*D,c.used);
        ++c.used;
        return logits?project(x):Vec{};
    }
    // Layer-major full-prefix reference. No state survives the call.
    Vec full(const IDs& ids) const {
        require(!ids.empty() && ids.size()<=T,"invalid context length");
        Vec x(ids.size()*D), keys(x.size()), values(x.size());
        const int count=static_cast<int>(ids.size());
        for (int t=0;t<count;++t) embed(ids[t],x.data()+t*D);
        for (const auto& layer:w.layers)
            for (int t=0;t<count;++t)
                block(layer,x.data()+t*D,keys.data(),values.data(),t);
        return project(x.data()+(count-1)*D);
    }
};
inline int choose(const Vec& logits,double temp,double top_p,double uniform) {
    require(logits.size()==V && std::isfinite(temp) && temp>=0 && temp<=100 && uniform>=0 && uniform<1 && top_p>0 && top_p<=1,
            "invalid sampling configuration");
    bool valid=false;
    for (float v:logits) {
        require(std::isfinite(v) || v==-std::numeric_limits<float>::infinity(),"invalid logit");
        valid |= std::isfinite(v);
    }
    require(valid,"no allowed token");
    if (!temp) return static_cast<int>(std::max_element(logits.begin(),logits.end())-logits.begin());
    IDs order(V);
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int a,int b){return logits[a]>logits[b];});
    std::vector<double> cdf;
    double mass=0;
    for (int i:order) {
        mass+=std::exp((double(logits[i])-logits[order.front()])/temp);
        cdf.push_back(mass);
    }
    const auto last=std::lower_bound(cdf.begin(),cdf.end(),top_p*mass);
    const double target=std::min(std::nextafter(*last,0.),*last*uniform);
    return order[std::upper_bound(cdf.begin(),last+1,target)-cdf.begin()];
}
} // namespace es
