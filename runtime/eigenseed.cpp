#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <fcntl.h>
#include <io.h>
#pragma comment(lib, "psapi.lib")
#endif
#include "tokenizer.hpp"
#include <charconv>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <locale>

namespace es {
using Clock=std::chrono::steady_clock;
struct Options {
    std::filesystem::path folder;
    std::string mode="continue";
    int cap=96;
    uint32_t seed=0;
    double temp=0, top_p=.9;
    bool cached=true, trace=false, probe=false, tokenize=false;
};
template<typename T> T numeric(std::string_view value) {
    T n{};
    // libc++ versions differ in floating-point from_chars support.
    const auto end=value.data()+value.size();
    auto result=std::from_chars(value.data(),end,n);
    require(result.ec==std::errc{} && result.ptr==end,"invalid number");
    return n;
}
template<> double numeric<double>(std::string_view value) {
    std::istringstream in{std::string(value)};
    in.imbue(std::locale::classic());
    double n=0;
    require(bool(in>>std::noskipws>>n) && in.eof() && std::isfinite(n),"invalid decimal");
    return n;
}
Options options(int argc,char** argv) {
    Options o;
    std::set<std::string> seen;
    for (int i=1;i<argc;++i) {
        std::string k=argv[i];
        require(seen.insert(k).second,"duplicate flag");
        if (k=="--uncached") o.cached=false;
        else if (k=="--trace") o.trace=true;
        else if (k=="--probe") o.probe=true;
        else if (k=="--tokenize") o.tokenize=true;
        else {
            require(++i<argc,"missing flag value");
            const std::string v=argv[i];
            if (k=="--model") o.folder=std::filesystem::u8path(v);
            else if (k=="--mode") o.mode=v;
            else if (k=="--cap") o.cap=numeric<int>(v);
            else if (k=="--seed") o.seed=numeric<uint32_t>(v);
            else if (k=="--temperature") o.temp=numeric<double>(v);
            else if (k=="--top-p") o.top_p=numeric<double>(v);
            else throw std::runtime_error("unknown flag");
        }
    }
    require(!o.folder.empty(),"supply --model DIR");
    require(o.mode=="continue" || o.mode=="partial" || o.mode=="raw","invalid mode");
    require(o.cap>=1 && o.cap<=4096 && o.temp>=0 && o.temp<=100 &&
            o.top_p>0 && o.top_p<=1,"invalid generation bounds");
    require(int(o.probe)+int(o.trace)+int(o.tokenize)<=1,"conflicting diagnostics");
    return o;
}
template<typename T> void array(const std::vector<T>& a) {
    std::cout<<'[';
    for (size_t i=0;i<a.size();++i) std::cout<<(i?",":"")<<a[i];
    std::cout<<']';
}
std::string read_prompt() {
    std::string s(65537,'\0');
    std::cin.read(s.data(),static_cast<std::streamsize>(s.size()));
    require(!std::cin.bad() && std::cin.gcount()<=65536,"stdin error or prompt too large");
    s.resize(static_cast<size_t>(std::cin.gcount()));
    return s;
}
void run(const Options& o) {
    const auto codec=Tokenizer::read(o.folder/"bpe.json");
    const auto prompt=read_prompt();
    uint32_t last;
    IDs splits;
    IDs history=codec.encode(prompt,last,&splits);
    if (o.tokenize) {
        std::cout<<"{\"ids\":";
        array(history);
        std::cout<<",\"ends\":";
        array(splits);
        std::cout<<"}\n";
        return;
    }
    history.insert(history.begin(),EOT);
    const auto w=load(o.folder/"model.safetensors");
    Engine model(w);
    Cache cache;
    std::cout<<std::setprecision(std::numeric_limits<float>::max_digits10);
    if (o.probe) {
        require(history.size()<=T,"probe exceeds context");
        IDs prefix;
        for (int id:history) {
            prefix.push_back(id);
            array(o.cached?model.push(cache,id):model.full(prefix));
            std::cout<<'\n';
        }
        return;
    }
    const bool repair=o.mode!="raw";
    Boundary boundary;
    if (o.mode=="partial") {
        require(lexical(last),"partial requires word fragment");
        boundary.intent=Intent::partial;
    } else if (group(last)!=3) boundary.intent=lexical(last)?Intent::word:Intent::stop;
    if (repair && history.size()>1) {
        boundary.prefix=codec.pieces[history.back()];
        history.pop_back();
    }
    std::mt19937 rng(o.seed);
    IDs emitted;
    std::string bytes;
    bool stopped=false;
    int prefills=0, decode=0, rebuilds=0;
    double pre_ms=0, decode_ms=0;
    for (int step=0;step<o.cap;++step) {
        if (history.size()>T) {
            history.erase(history.begin(),history.end()-T);
            cache.used=0;
            ++rebuilds;
        }
        const auto begin=Clock::now();
        Vec z;
        if (!o.cached) z=model.full(history);
        else {
            // All prefill and incremental positions share exactly one causal kernel.
            const int size=static_cast<int>(history.size());
            while (cache.used<size) {
                const int pos=cache.used;
                z=model.push(cache,history[pos],pos+1==size);
            }
        }
        const double ms=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        if (!step) { pre_ms=ms; prefills=static_cast<int>(history.size()); }
        else { decode_ms+=ms; ++decode; }
        if (o.trace) {
            std::cout<<"{\"logits\":";
            array(z);
        }
        if (repair) {
            Boundary candidate;
            for (int i=0;i<EOT;++i)
                if (!boundary.accepts(codec.pieces[i],o.cap-step-1,candidate))
                    z[i]=-std::numeric_limits<float>::infinity();
            if (!boundary.eot()) z[EOT]=-std::numeric_limits<float>::infinity();
        }
        const int token=choose(z,o.temp,o.top_p,o.temp?rng()/4294967296.:0.);
        if (o.trace) std::cout<<",\"selected\":"<<token<<"}\n";
        if (token==EOT) { stopped=true; break; }
        const auto& piece=codec.pieces[token];
        const size_t skip=boundary.prefix.size();
        if (repair) {
            Boundary next;
            require(boundary.accepts(piece,o.cap-step-1,next),"boundary mismatch");
            boundary=next;
        }
        bytes.append(piece,skip,std::string::npos);
        history.push_back(token);
        emitted.push_back(token);
    }
    require(!repair || boundary.eot(),"incomplete UTF-8 output");
    if (o.trace) {
        std::cout<<"{\"ids\":";
        array(emitted);
        std::cout<<",\"stopped\":"<<(stopped?"true":"false")<<",\"hex\":\"";
        for (unsigned char b:bytes) std::cout<<std::hex<<std::setw(2)<<std::setfill('0')<<int(b);
        std::cout<<"\"}\n";
    } else std::cout<<bytes;
    std::cerr<<"stop="<<(stopped?"eot":"cap")<<" rng=mt19937 seed="<<o.seed
             <<" prefill_ids="<<prefills<<" prefill_ms="<<pre_ms<<" decode_calls="<<decode
             <<" decode_ms="<<decode_ms<<" rebuilds="<<rebuilds;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pm{};
    if (GetProcessMemoryInfo(GetCurrentProcess(),&pm,sizeof(pm)))
        std::cerr<<" peak_working_set_bytes="<<pm.PeakWorkingSetSize;
#endif
    std::cerr<<'\n';
}
} // namespace es

int main(int argc,char** argv) {
    try {
#ifdef _WIN32
        _setmode(_fileno(stdin),_O_BINARY);
        _setmode(_fileno(stdout),_O_BINARY);
#endif
        if (argc==2 && std::string_view(argv[1])=="--help") {
            std::cout<<"eigenseed --model DIR [--mode continue|partial|raw] [--cap 96] "
                     <<"[--temperature 0] [--top-p 0.9] [--seed 0] [--uncached] "
                     <<"[--tokenize|--probe|--trace] < prompt.txt\n";
            return 0;
        }
        es::run(es::options(argc,argv));
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"error: "<<e.what()<<'\n';
        return 1;
    }
}
