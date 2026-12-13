#pragma once
#include "foundation.hpp"
#include <filesystem>
#include <fstream>
#include <set>

namespace es {
// Strict safetensors subset. No recursive JSON parser or dynamic shapes.
// Only canonical ASCII keys, string metadata, unsigned integer arrays and F32.
class Json {
    const std::string& buf;
    size_t pos=0;
    void space() {
        while (pos<buf.size() && (buf[pos]==' ' || buf[pos]=='\n' ||
                buf[pos]=='\r' || buf[pos]=='\t')) ++pos;
    }
public:
    bool eat(char c) {
        space();
        if (pos==buf.size() || buf[pos]!=c) return false;
        ++pos;
        return true;
    }
    void must(char c) { require(eat(c),"invalid header syntax"); }
    std::string quoted() {
        must('"');
        const size_t start=pos;
        while (pos<buf.size() && buf[pos]!='"') {
            const auto c=static_cast<unsigned char>(buf[pos++]);
            require(c>=32 && c<=126 && c!='\\' && pos-start<=1024,"unsupported header string");
        }
        require(pos<buf.size(),"unterminated string");
        const auto value=buf.substr(start,pos-start);
        ++pos;
        return value;
    }
    int number() {
        space();
        int n=0;
        const size_t start=pos;
        while (pos<buf.size() && buf[pos]>='0' && buf[pos]<='9') {
            require(pos-start<9 && (pos==start || buf[start]!='0'),"invalid index");
            n=10*n+(buf[pos++]-'0');
        }
        require(pos>start,"missing index");
        return n;
    }
    template<class Fn> void object(Fn member) {
        must('{');
        if (eat('}')) return;
        std::set<std::string> seen;
        do {
            const auto key=quoted();
            require(seen.insert(key).second,"duplicate header field");
            must(':');
            member(key);
        } while (eat(','));
        must('}');
    }
    explicit Json(const std::string& text):buf(text) {}
    void finish() { space(); require(pos==buf.size(),"trailing JSON"); }
    std::map<int,Tensor> parse(Weights& weights) {
        auto expected=schema(weights);
        bool pt=false, version=false;
        std::map<int,Tensor> layout;
        require(!buf.empty() && buf.front()=='{',"invalid header start");
        object([&](const std::string& name){
            if (name=="__metadata__") {
                object([&](const std::string& key){
                    const auto value=quoted();
                    if (key=="format") pt=value=="pt";
                    if (key=="eigenseed") version=value=="eigenseed-f32-v1";
                });
                return;
            }
            const auto it=expected.find(name);
            require(it!=expected.end(),"unexpected tensor");
            const Tensor t=it->second;
            int offset=-1,fields=0;
            object([&](const std::string& k){
                if (k=="dtype") {
                    require(quoted()=="F32","expected F32");
                } else if (k=="shape") {
                    must('[');
                    require(number()==t.rows,"wrong rows");
                    if (t.cols) {
                        must(',');
                        require(number()==t.cols,"wrong columns");
                    }
                    must(']');
                } else if (k=="data_offsets") {
                    must('[');
                    offset=number();
                    must(',');
                    require(number()==offset+4*t.count(),"wrong tensor length");
                    must(']');
                } else throw std::runtime_error("unknown tensor property");
                ++fields;
            });
            require(fields==3 && layout.emplace(offset,t).second,"missing field or repeated offset");
            expected.erase(it);
        });
        finish();
        require(pt && version,"unsupported model version");
        require(expected.empty(),"trailing header data or missing tensors");
        int cursor=0;
        for (const auto& entry:layout) {
            require(entry.first==cursor,"hole or overlap in tensors");
            cursor+=4*entry.second.count();
        }
        require(cursor==4*parameters,"wrong tensor payload size");
        return layout;
    }
};
inline Weights load(const std::filesystem::path& path) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    const uint16_t one=1;
    require(*reinterpret_cast<const unsigned char*>(&one)==1,"requires little-endian host");
    require(std::filesystem::is_regular_file(path),"expected model file");
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    const auto length=in.tellg();
    in.seekg(0);
    uint64_t size=0;
    require(bool(in.read(reinterpret_cast<char*>(&size),8)) && size>=2 && size<=65536,
            "missing or oversized safetensors header");
    require(length==std::streamoff(8+size+4*parameters),"file length mismatch");
    std::string header(static_cast<size_t>(size),' ');
    require(bool(in.read(header.data(),static_cast<std::streamsize>(size))),"short header");
    Weights w;
    const auto layout=Json(header).parse(w);
    for (const auto& entry:layout) {
        auto& data=*entry.second.data;
        data.resize(entry.second.count());
        require(bool(in.read(reinterpret_cast<char*>(data.data()),4*entry.second.count())),
                "short tensor read");
        for (float x:data) require(std::isfinite(x),"nonfinite weight");
    }
    require(in.peek()==std::char_traits<char>::eof() && !in.bad(),"trailing bytes or read error");
    return w;
}
} // namespace es
