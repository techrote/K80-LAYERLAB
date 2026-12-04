// Independent, tiny host-side PLE control; no CUDA or model files.
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#include <sstream>
#include <string>
#include <cmath>

using U = std::uint64_t;
struct Config {
    U rows;
    std::int32_t eos;
    std::array<U,3> mult;
    std::array<U,16> offset, vocab;
};
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
std::array<U,16> indices(const Config& c, std::int32_t token, const std::vector<std::int32_t>& oldest) {
    require(c.rows > 0 && c.rows <= INT32_MAX && c.eos >= 0 && token >= 0 && oldest.size() <= 2, "bad input");
    for (std::size_t h=0; h<16; ++h)
        require(c.vocab[h] && c.offset[h] < c.rows && c.vocab[h] <= c.rows-c.offset[h], "head range");
    std::array<std::int32_t,3> context{token,c.eos,c.eos};
    bool cut=false;
    for (std::size_t s=1; s<3; ++s) {
        auto t = oldest.size() >= s ? oldest[oldest.size()-s] : -1;
        cut = cut || t<0 || t==c.eos;
        if (!cut) context[s]=t;
    }
    std::array<U,16> out{};
    U mixed=U(context[0])*c.mult[0];
    for (std::size_t j=1; j<3; ++j) {
        mixed ^= U(context[j])*c.mult[j];
        for (std::size_t k=0;k<8;++k) {
            auto h=(j-1)*8+k;
            out[h]=c.offset[h]+mixed%c.vocab[h];
        }
    }
    return out;
}
// Read one BF16 row from an already-open, bounded raw payload (not a GGUF parser).
std::vector<float> bf16_row(std::istream& stream,U row,U rows,U width,U payload_offset,U file_size) {
    require(row<rows && width>0 && width<=65536 && payload_offset<=file_size,"shape");
    const U stride=width*2;
    require(rows<=(file_size-payload_offset)/stride,"payload bounds");
    const U start=payload_offset+row*stride;
    require(start<=U(std::numeric_limits<std::streamoff>::max()),"offset exceeds seek range");
    stream.clear();
    stream.seekg(static_cast<std::streamoff>(start));
    require(bool(stream),"seek failed");
    std::vector<unsigned char> buf(static_cast<std::size_t>(stride));
    stream.read(reinterpret_cast<char*>(buf.data()),static_cast<std::streamsize>(stride));
    require(stream.gcount()==static_cast<std::streamsize>(stride),"truncated row");
    std::vector<float> out;
    out.reserve(static_cast<std::size_t>(width));
    for(U i=0;i<width;++i) {
        std::uint32_t bits=(std::uint32_t(buf[i*2])|(std::uint32_t(buf[i*2+1])<<8))<<16;
        const auto f=std::bit_cast<float>(bits);
        require(std::isfinite(f),"nonfinite row");
        out.push_back(f);
    }
    return out;
}
int main() {
    unsigned passed=0;
    auto check=[&](bool ok,const char* name){require(ok,name);++passed;std::cout<<"PASS "<<name<<'\n';};
    Config c{256,0,{3,5,7},{},{}};
    for(U i=0;i<16;++i) { c.offset[i]=16*i;c.vocab[i]=16; }
    auto a=indices(c,2,{3,1});
    bool all=true;
    for(U i=0;i<16;++i) all &= a[i]==16*i+(i<8?3:6);
    check(all,"16 rows exact");
    check(indices(c,3,{9,0})==indices(c,3,{}),"EOS cut");
    check(indices(c,3,{9,-1})==indices(c,3,{}),"missing predecessor cut");
    check(indices(c,0,{1,2})!=indices(c,0,{}),"current EOS context preserved");
    auto wrap=c;wrap.mult[0]=UINT64_MAX;
    check(indices(wrap,2,{})[0]==14,"unsigned wrap");
    auto bad=c;bad.vocab[15]=17;bool rejected=false;
    try{(void)indices(bad,2,{});}catch(const std::runtime_error&){rejected=true;}
    check(rejected,"range rejected");
    std::string data(8,'\0');data[1]=char(0x3f);data[0]=char(0x80);data[3]=char(0x40);data[5]=char(0xc0);data[7]=char(0x3f);data[6]=char(0x80);
    std::istringstream in(data);
    check(bf16_row(in,0,2,2,0,data.size())==std::vector<float>({1,2}),"BF16 row zero");
    check(bf16_row(in,1,2,2,0,data.size())==std::vector<float>({-2,1}),"BF16 selected row one");
    rejected=false;try{(void)bf16_row(in,2,2,2,0,data.size());}catch(const std::runtime_error&){rejected=true;}
    check(rejected,"row out of range");
    rejected=false;try{(void)bf16_row(in,1,2,2,0,7);}catch(const std::runtime_error&){rejected=true;}
    check(rejected,"declared payload truncated");
    std::istringstream short_stream(data.substr(0,7));rejected=false;
    try{(void)bf16_row(short_stream,1,2,2,0,8);}catch(const std::runtime_error&){rejected=true;}
    check(rejected,"actual short read");
    std::cout<<passed<<" native CPU controls PASS\n";
}
