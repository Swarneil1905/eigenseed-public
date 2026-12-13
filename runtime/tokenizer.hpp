#pragma once
#include "loader.hpp"
#include <functional>
#include <iterator>
#include <filesystem>
#include <fstream>
#include <queue>
#include <string_view>
#include <tuple>

namespace es {
inline int group(uint32_t c) {
    static constexpr uint32_t changes[]={
#include "categories.inc"
    };
    return static_cast<int>(*(std::upper_bound(std::begin(changes),std::end(changes),4*c+3)-1)&3);
}
inline bool lexical(uint32_t c) { return c=='_' || group(c)==1 || group(c)==2; }

// Strict incremental UTF-8. Reject overlong forms, surrogates and >U+10FFFF
// at the first impossible byte, even when a piece ends mid-scalar.
struct UTF8 {
    uint32_t cp=0;
    int need=0, low=128, high=191;
    bool take(unsigned char b) {
        if (!need) {
            if (b<128) { cp=b; return true; }
            if (b<194 || b>244) return false;
            need=b<224?1:b<240?2:3;
            cp=b & (127u>>(need+1));
            if (b==224) low=160;
            if (b==237) high=159;
            if (b==240) low=144;
            if (b==244) high=143;
        } else {
            if (b<low || b>high) return false;
            cp=cp*64+(b&63);
            low=128; high=191; --need;
        }
        return true;
    }
};
enum class Intent { free, word, stop, partial };
inline bool allowed(Intent intent,uint32_t c) {
    if (intent==Intent::free) return true;
    if (intent==Intent::partial) return lexical(c);
    if (group(c)==3 && !(c>=28 && c<=31)) return true;
    constexpr std::u32string_view word=U".?!…。！？,:;，：；、—–\"”»›)]}」』】";
    constexpr std::u32string_view stop=U"\"'”’»›)]}」』】";
    return (intent==Intent::word?word:stop).find(static_cast<char32_t>(c))!=std::u32string_view::npos;
}
inline bool completable(UTF8 u,Intent intent) {
    if (!u.need || intent==Intent::free) return true;
    if (intent!=Intent::partial && u.need==3) return false;
    for (int b=u.low;b<=u.high;++b) {
        UTF8 next=u;
        if (next.take(static_cast<unsigned char>(b)) &&
            (next.need?completable(next,intent):allowed(intent,next.cp))) return true;
    }
    return false;
}
struct Boundary {
    std::string_view prefix;
    UTF8 pending;
    Intent intent=Intent::free;
    bool accepts(std::string_view piece,int remaining,Boundary& after) const {
        if (piece.substr(0,prefix.size())!=prefix) return false;
        after=*this;
        after.prefix={};
        for (unsigned char b:piece.substr(prefix.size())) {
            if (!after.pending.take(b)) return false;
            if (!after.pending.need) {
                if (!allowed(after.intent,after.pending.cp)) return false;
                after.intent=Intent::free;
            }
        }
        return after.pending.need<=remaining && completable(after.pending,after.intent);
    }
    bool eot() const { return prefix.empty() && !pending.need; }
};
struct Tokenizer {
    std::vector<std::string> pieces;
    std::map<std::pair<int,int>,int> ranks;
    Tokenizer() {
        for (int i=0;i<256;++i) pieces.emplace_back(1,static_cast<char>(i));
    }
    void merge(int a,int b) {
        const int next=static_cast<int>(pieces.size());
        require(a>=0 && b>=0 && a<next && b<next && next<EOT,"invalid merge reference");
        require(pieces[a].size()+pieces[b].size()<=256,"piece too long");
        require(ranks.emplace(std::make_pair(a,b),next).second,"duplicate pair");
        pieces.push_back(pieces[a]+pieces[b]);
    }
    static Tokenizer read(const std::filesystem::path& path) {
        require(std::filesystem::is_regular_file(path),"expected tokenizer file");
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        const std::streamoff length=f.tellg();
        require(length>0 && length<=1000000,"invalid BPE length");
        f.seekg(0);
        std::string text(static_cast<size_t>(length),' ');
        require(bool(f.read(text.data(),length)) && f.peek()==std::char_traits<char>::eof(),"BPE read failed");
        Tokenizer t;
        Json j(text);
        bool version=false,eot=false;
        j.object([&](const std::string& key) {
            if (key=="format") version=j.quoted()=="eigenseed-bpe-v1";
            else if (key=="eot") eot=j.number()==EOT;
            else if (key=="pairs") {
                j.must('[');
                do {
                    j.must('[');
                    const int a=j.number();
                    j.must(',');
                    const int b=j.number();
                    j.must(']');
                    t.merge(a,b);
                } while (j.eat(','));
                j.must(']');
            } else throw std::runtime_error("unknown BPE property");
        });
        j.finish();
        require(version && eot && t.pieces.size()==EOT,"invalid BPE schema");
        return t;
    }
    void run(std::string_view s,IDs& result) const {
        // A heap over live adjacent pairs, rank first and leftmost on ties.
        using Entry=std::tuple<int,int,int>;
        std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> heap;
        const int count=static_cast<int>(s.size());
        IDs id(count),prev(count),next(count);
        for (int i=0;i<count;++i) {
            id[i]=static_cast<unsigned char>(s[i]); prev[i]=i-1; next[i]=i+1;
        }
        auto offer=[&](int i){
            if (i<0 || next[i]>=count) return;
            const auto it=ranks.find({id[i],id[next[i]]});
            if (it!=ranks.end()) heap.emplace(it->second,i,next[i]);
        };
        for (int i=0;i<count;++i) offer(i);
        while (!heap.empty()) {
            auto [rank,i,j]=heap.top();
            heap.pop();
            if (next[i]!=j || id[i]<0 || id[j]<0) continue;
            const auto it=ranks.find({id[i],id[j]});
            if (it==ranks.end() || it->second!=rank) continue;
            id[i]=rank;
            id[j]=-1;
            next[i]=next[j];
            if (next[i]<count) prev[next[i]]=i;
            offer(prev[i]);
            offer(i);
        }
        for (int i=0;i<count;i=next[i]) result.push_back(id[i]);
    }
    IDs encode(std::string_view text,uint32_t& last,IDs* splits=nullptr) const {
        require(text.size()<=65536,"prompt exceeds byte limit");
        std::vector<size_t> offsets;
        IDs groups;
        UTF8 u;
        last=32;
        for (size_t i=0;i<text.size();++i) {
            if (!u.need) offsets.push_back(i);
            require(u.take(static_cast<unsigned char>(text[i])),"invalid UTF-8");
            if (!u.need) { last=u.cp; groups.push_back(group(last)); }
        }
        require(!u.need,"incomplete UTF-8");
        offsets.push_back(text.size());
        IDs out;
        for (size_t i=0;i<groups.size();) {
            const size_t begin=i;
            if (text[offsets[i]]==' ' && i+1<groups.size() && groups[i+1]!=3) ++i;
            const int kind=groups[i++];
            while (i<groups.size() && groups[i]==kind) ++i;
            if (splits) splits->push_back(static_cast<int>(offsets[i]));
            run(text.substr(offsets[begin],offsets[i]-offsets[begin]),out);
        }
        return out;
    }
};
} // namespace es
