#pragma once
#include "packed.hpp"
#include <stdexcept>
#include <vector>

namespace layerlab::kepler::fixture {
inline void put16(uint8_t* b,unsigned u) { b[0]=uint8_t(u);b[1]=uint8_t(u>>8U); }
struct Data {
    Shape s;
    Sizes n{};
    Extents ext{};
    std::vector<uint8_t> packed;
    std::vector<float> unpacked;
    std::vector<float> x;
    std::vector<uint32_t> routes;
};
// Independent analytic expected value and explicit byte construction.
// Vary slot, row and block so routing/index bugs cannot pass by coincidence.
inline Data make(Format f) {
    const auto l=layout(f);
    Data d{};
    d.s={f,3,3,2*l.elements,4};
    if(!sizes(d.s,d.n)) throw std::runtime_error("fixture shape");
    d.ext={d.n.weight_bytes,d.s.cols,d.s.routes,d.n.output_elements,d.n.output_elements};
    d.packed.resize(d.n.weight_bytes);
    d.unpacked.resize(d.s.slots*d.s.rows*d.s.cols);
    d.x.resize(d.s.cols);
    d.routes={2,0,1,2};
    for(size_t i=0;i<d.s.cols;++i) d.x[i]=float(int((i*5)%9)-4)*0.25f;
    for(size_t e=0;e<d.s.slots;++e) for(size_t r=0;r<d.s.rows;++r) {
        for(size_t blk=0;blk<2;++blk) {
            const unsigned seed=unsigned(e*17+r*11+blk*7);
            uint8_t* b=d.packed.data()+e*d.n.slot_bytes+r*d.n.row_bytes+blk*l.bytes;
            float* expected=d.unpacked.data()+(e*d.s.rows+r)*d.s.cols+blk*l.elements;
            const float scale=blk==0?0.5f:-1.0f;
            const unsigned h=blk==0?0x3800:0xbc00;
            if(f==Format::q8_0) {
                put16(b,h);
                for(unsigned i=0;i<32;++i) {
                    const int q=int((i*13+seed)%256)-128;
                    b[2+i]=uint8_t(q);
                    expected[i]=scale*float(q);
                }
                continue;
            }
            if(f==Format::q6_k) {
                put16(b+208,h);
                for(unsigned g=0;g<16;++g) {
                    b[192+g]=uint8_t(int((unsigned(g*19)+seed)%256)-128);
                }
                for(unsigned i=0;i<256;++i) {
                    const unsigned v=(i*11+seed)%64, half_idx=i/128;
                    const unsigned group=(i%128)/32, k=i%32;
                    b[64*half_idx+32*(group%2)+k]|=uint8_t((v&15U)<<(4*(group/2)));
                    b[128+32*half_idx+k]|=uint8_t((v>>4U)<<(2*group));
                    expected[i]=scale*float((int((unsigned(i/16*19)+seed)%256)-128)*(int(v)-32));
                }
                continue;
            }
            put16(b,h);put16(b+2,0x3400); // dmin = +0.25
            for(unsigned g=0;g<8;++g) {
                const unsigned sc=(g*7+seed+3)%64, mn=(g*11+seed+5)%64;
                if(g<4) { b[4+g]|=uint8_t(sc);b[8+g]|=uint8_t(mn); }
                else {
                    b[g]|=uint8_t((sc>>4U)<<6);b[4+g]|=uint8_t((mn>>4U)<<6);
                    b[8+g]=uint8_t((sc&15U)|((mn&15U)<<4));
                }
                for(unsigned j=0;j<32;++j) {
                    const unsigned q=(g*3+j*5+seed)%(f==Format::q5_k?32:16);
                    const unsigned off=f==Format::q5_k?48:16;
                    b[off+32*(g/2)+j]|=uint8_t((q&15U)<<(4*(g%2)));
                    if(f==Format::q5_k) b[16+j]|=uint8_t((q>>4U)<<g);
                    expected[g*32+j]=scale*float(sc*q)-0.25f*float(mn);
                }
            }
        }
    }
    return d;
}
inline float expected(const Data& d,size_t route_slot,size_t row) {
    const float* w=d.unpacked.data()+(route_slot*d.s.rows+row)*d.s.cols;
    double sum=0;
    for(size_t i=0;i<d.s.cols;++i) sum+=double(w[i])*d.x[i];
    return static_cast<float>(sum);
}
}
