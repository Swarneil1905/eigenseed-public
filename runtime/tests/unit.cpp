#include "../tokenizer.hpp"
#include <iostream>

using namespace es;
template<class Test> void rejects(Test test) {
    try { test(); }
    catch (const std::runtime_error&) { return; }
    throw std::runtime_error("missing rejection");
}
int main(int argc,char** argv) {
    if (argc==2) {
        std::ifstream ranges(argv[1]);
        int lo,hi,kind,cursor=0;
        while (ranges>>lo>>hi>>kind) {
            require(lo==cursor && hi>=lo && hi<=0x10ffff,"bad Unicode range");
            for (;cursor<=hi;++cursor) {
                const int g=group(cursor);
                require((g==3?0:g==0?3:g)==kind,"Unicode class mismatch");
            }
        }
        require(cursor==0x110000 && ranges.eof(),"incomplete Unicode ranges");
        std::cout<<"1114112 Unicode values verified\n";
    }
    Tokenizer t;
    t.merge('a','b');
    t.merge(' ',256);
    t.merge('a','a');
    t.merge('.', ' ');
    t.merge('a','1');
    uint32_t last;
    require(t.encode("ab ab  ab",last)==IDs{256,257,32,32,256},"observed space");
    require(t.encode("aaaaa. a1",last)==IDs{258,258,97,46,32,97,49},"BPE boundaries");
    require(group(0x301)==1 && group(0x2160)==2 && group(0x2003)==3,"Unicode");
    for (const auto bad:{"\x80","\xc0\x80","\xed\xa0\x80","\xf4\x90\x80\x80","\xf0\x9f"})
        rejects([&]{ t.encode(bad,last); });
    rejects([&]{ t.merge('a','b'); });
    rejects([&]{ t.merge(-1,0); });
    Boundary b,next;
    b.intent=Intent::word;
    b.prefix="ab";
    require(!b.eot() && !b.accepts("abc",1,next) && b.accepts("ab",1,next),"rollback");
    require(next.eot() && next.intent==Intent::word,"exact prompt");
    b=next;
    require(b.accepts("\xe2",2,next) && !next.eot(),"partial separator");
    b=next;
    require(b.accepts("\x80\x94",0,next) && next.eot(),"em dash");
    b=Boundary{};
    b.intent=Intent::partial;
    require(!b.accepts(".",3,next) && b.accepts("z",0,next),"fragment");
    require(!b.accepts("\xf0",2,next) && !b.accepts("\xf0\x9f\xaa\x81",1,next),"nonletter");
    Vec scores(V,-std::numeric_limits<float>::infinity());
    rejects([&]{ choose(scores,0,1,0); });
    scores[1]=scores[258]=0;
    require(choose(scores,0,.9,0)==1 && choose(scores,1,.5,.99)==1,"stable ties");
    require(choose(scores,1,1,.5)==258 && choose(scores,1,1,.499)==1,"shared draw");
    scores[EOT]=1;
    require(choose(scores,0,.9,0)==EOT,"EOT selection");
    rejects([&]{ choose(scores,1,0,0); });
    Weights w;
    int count=0;
    for (const auto& item:schema(w)) count+=item.second.count();
    require(count==29499904,"shape");
    Engine e(w);
    Cache cache;
    rejects([&]{ e.push(cache,V); });
    rejects([&]{ e.full({}); });
    rejects([&]{ e.full(IDs(T+1)); });
    cache.used=T;
    rejects([&]{ e.push(cache,0); });
    cache.used=0;
    cache.keys.clear();
    rejects([&]{ e.push(cache,0); });
    std::cout<<"runtime unit checks passed\n";
}
