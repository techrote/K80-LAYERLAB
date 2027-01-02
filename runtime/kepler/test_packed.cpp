#include "fixtures.hpp"
#include "host_join.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <string>
using namespace layerlab::kepler;
static size_t checks=0;
void check(bool ok,const char* label) {
    ++checks;
    if(!ok) throw std::runtime_error(label);
}
void numeric() {
    for(auto f:{Format::q8_0,Format::q4_k,Format::q5_k,Format::q6_k}) {
        auto d=fixture::make(f);const auto l=layout(f);
        for(size_t slot=0;slot<d.s.slots;++slot) for(size_t row=0;row<d.s.rows;++row)
            for(size_t i=0;i<d.s.cols;++i) {
                const auto* p=d.packed.data()+slot*d.n.slot_bytes+row*d.n.row_bytes+i/l.elements*l.bytes;
                float got=0;
                check(element(f,p,i%l.elements,got) &&
                      got==d.unpacked[(slot*d.s.rows+row)*d.s.cols+i],"per-element decode");
            }
        std::vector<float> values(d.n.output_elements);
        std::vector<Status> status(d.n.output_elements);
        check(cpu_dispatch(d.s,d.ext,d.packed.data(),d.x.data(),d.routes.data(),values.data(),status.data())==Status::ok,"dispatch");
        for(size_t i=0;i<values.size();++i)
            check(status[i]==Status::ok && values[i]==fixture::expected(d,d.routes[i/d.s.rows],i%d.s.rows),"analytic dot");
        std::vector<uint8_t> shifted(d.packed.size()+1,0);
        std::copy(d.packed.begin(),d.packed.end(),shifted.begin()+1);
        check(cpu_dispatch(d.s,d.ext,shifted.data()+1,d.x.data(),d.routes.data(),values.data(),status.data())==Status::ok,
              "unaligned resident bytes");
        for(size_t i=0;i<values.size();++i)
            check(status[i]==Status::ok && values[i]==fixture::expected(d,d.routes[i/d.s.rows],i%d.s.rows),"unaligned analytic dot");
        // One invalid local expert ID must not read adjacent weights or alter good outputs.
        d.routes[1]=uint32_t(d.s.slots);
        check(cpu_dispatch(d.s,d.ext,d.packed.data(),d.x.data(),d.routes.data(),values.data(),status.data())==Status::ok,"route dispatch");
        for(size_t i=0;i<values.size();++i) {
            const size_t r=i/d.s.rows;
            check(r==1 ? status[i]==Status::invalid_slot && values[i]==0 :
                  status[i]==Status::ok && values[i]==fixture::expected(d,d.routes[r],i%d.s.rows),"local slot guard");
        }
        // Only slot 0 corrupted, route 0 still valid; row 0 has a NaN scale.
        const size_t scaleoff=f==Format::q6_k?208:0;
        fixture::put16(d.packed.data()+scaleoff,0x7e00);
        d.routes[1]=0;
        check(cpu_dispatch(d.s,d.ext,d.packed.data(),d.x.data(),d.routes.data(),values.data(),status.data())==Status::ok,"scale dispatch");
        check(status[d.s.rows]==Status::nonfinite && values[d.s.rows]==0,"NaN refusal");
        check(status[d.s.rows+1]==Status::ok && status[0]==Status::ok,"unrelated rows");
        d.x[0]=std::numeric_limits<float>::infinity();
        check(cpu_dispatch(d.s,d.ext,d.packed.data(),d.x.data(),d.routes.data(),values.data(),status.data())==Status::ok,"input dispatch");
        check(std::all_of(status.begin(),status.end(),[](Status s){return s==Status::nonfinite;}),"nonfinite input refusal");
        fixture::put16(d.packed.data()+scaleoff,1);
        float sub=0;
        check(half(d.packed.data()+scaleoff,sub) && sub==std::ldexp(1.0f,-24),"positive half subnormal");
        fixture::put16(d.packed.data()+scaleoff,0x8001);
        check(half(d.packed.data()+scaleoff,sub) && sub==-std::ldexp(1.0f,-24),"negative half subnormal");
    }
}
void shapes() {
    auto d=fixture::make(Format::q6_k);
    std::vector<float> v(d.n.output_elements,123);
    std::vector<Status> st(d.n.output_elements,Status::invalid_slot);
    auto refuse=[&](Shape s,Extents e,const float* x){
        check(cpu_dispatch(s,e,d.packed.data(),x,d.routes.data(),v.data(),st.data())==Status::bad_shape,"shape refusal");
        check(std::all_of(v.begin(),v.end(),[](float f){return f==123;}) &&
              std::all_of(st.begin(),st.end(),[](Status q){return q==Status::invalid_slot;}),"untouched refusal");
    };
    auto s=d.s;s.cols--;refuse(s,d.ext,d.x.data());
    s=d.s;s.format=static_cast<Format>(999);refuse(s,d.ext,d.x.data());
    s=d.s;s.rows=SIZE_MAX;refuse(s,d.ext,d.x.data());
    s=d.s;s.routes=2147483648ULL;refuse(s,d.ext,d.x.data());
    s=d.s;s.slots=0;refuse(s,d.ext,d.x.data());
    auto e=d.ext;e.weights_bytes--;refuse(d.s,e,d.x.data());
    e=d.ext;e.input_elements--;refuse(d.s,e,d.x.data());
    e=d.ext;e.route_elements--;refuse(d.s,e,d.x.data());
    e=d.ext;e.output_elements--;refuse(d.s,e,d.x.data());
    e=d.ext;e.status_elements--;refuse(d.s,e,d.x.data());
    refuse(d.s,d.ext,nullptr);
    // Force finite products but overflowing lane-tree reduction.
    const Shape small{Format::q8_0,1,1,32,1};
    const Extents exact{34,32,1,1,1};
    uint8_t w[34]{};fixture::put16(w,0x3c00);
    std::fill(w+2,w+34,1);
    float x[32],out=0;
    std::fill(x,x+32,std::numeric_limits<float>::max()/4);
    uint32_t slot=0; Status status=Status::ok;
    check(cpu_dispatch(small,exact,w,x,&slot,&out,&status)==Status::ok &&
          status==Status::nonfinite && out==0,"overflow reduction refusal");
}
void split() {
    // Exact byte split between two local resident banks and CPU shared input.
    // These are memory regions evaluated on CPU, not observed GPU placement.
    auto d=fixture::make(Format::q6_k);
    const size_t rows=d.s.rows,b=d.n.slot_bytes;
    std::vector<uint8_t> bank_a(d.packed.begin(),d.packed.begin()+2*b),
                         bank_b(d.packed.begin()+2*b,d.packed.end());
    const uint32_t local_a[]={0,1},local_b[]={0,0};
    Shape a{d.s.format,2,rows,d.s.cols,2}, bshape{d.s.format,1,rows,d.s.cols,2};
    Extents ae{bank_a.size(),d.s.cols,2,2*rows,2*rows},
            be{bank_b.size(),d.s.cols,2,2*rows,2*rows};
    std::vector<float> ao(2*rows),bo(2*rows),full(4*rows);
    std::vector<Status> as(2*rows),bs(2*rows),fs(4*rows);
    check(cpu_dispatch(a,ae,bank_a.data(),d.x.data(),local_a,ao.data(),as.data())==Status::ok,"bank A");
    check(cpu_dispatch(bshape,be,bank_b.data(),d.x.data(),local_b,bo.data(),bs.data())==Status::ok,"bank B");
    check(cpu_dispatch(d.s,d.ext,d.packed.data(),d.x.data(),d.routes.data(),full.data(),fs.data())==Status::ok,"monolithic");
    // Route list [2,0,1,2]; completion order intentionally B then A.
    RouteView views[]={{3,rows,bo.data()+rows,bs.data()+rows},
                       {0,rows,bo.data(),bs.data()},
                       {2,rows,ao.data()+rows,as.data()+rows},
                       {1,rows,ao.data(),as.data()}};
    const float gates[]={0.125f,0.25f,0.5f,0.125f};
    std::vector<float> shared(rows,2),joined(rows,0);
    check(join_routes(rows,4,gates,4,views,4,shared.data(),rows,joined.data(),rows)==Status::ok,"join");
    for(size_t j=0;j<rows;++j) {
        float expected=shared[j];
        for(size_t i=0;i<4;++i) expected+=gates[i]*full[i*rows+j];
        check(joined[j]==expected,"ordered split vs mono");
    }
    auto unchanged=joined;
    views[0].position=2;
    check(join_routes(rows,4,gates,4,views,4,shared.data(),rows,joined.data(),rows)==Status::bad_shape &&
          joined==unchanged,"duplicate ordinal atomic refusal");
    views[0].position=3;bs[0]=Status::invalid_slot;
    check(join_routes(rows,4,gates,4,views,4,shared.data(),rows,joined.data(),rows)==Status::invalid_slot &&
          joined==unchanged,"failed route atomic refusal");
    bs[0]=Status::ok;ao[0]=std::numeric_limits<float>::infinity();
    check(join_routes(rows,4,gates,4,views,4,shared.data(),rows,joined.data(),rows)==Status::nonfinite &&
          joined==unchanged,"failed numeric atomic refusal");
}

// Synthetic data, but exact fast-first KAT Q6_K routed gate/up/down matrix widths,
// row strides and eight selected local experts represented in a bounded bank.
void kat_shapes() {
    for(bool down:{false,true}) {
        const Shape s{Format::q6_k,8,down?size_t(2048):size_t(512),
                      down?size_t(512):size_t(2048),8,down};
        Sizes n{};check(sizes(s,n),"KAT shape");
        check(n.row_bytes==(down?420:1680) && n.slot_bytes==860160,"KAT exact row/slot bytes");
        check(n.input_elements==(down?4096:2048),"KAT input shape");
        Extents e{n.weight_bytes,n.input_elements,s.routes,n.output_elements,n.output_elements};
        std::vector<uint8_t> w(n.weight_bytes);
        std::vector<float> x(n.input_elements);
        std::vector<float> output(n.output_elements);
        std::vector<Status> statuses(n.output_elements);
        const uint32_t routes[]={7,0,4,2,5,1,6,3};
        for(size_t slot=0;slot<s.slots;++slot) for(size_t row=0;row<s.rows;++row)
            for(size_t off=0;off<n.row_bytes;off+=210) {
                auto* block=w.data()+slot*n.slot_bytes+row*n.row_bytes+off;
                const int q=int((slot*5+row*3+off/210)%63)-31;
                const unsigned v=unsigned(q+32);
                std::fill(block,block+128,uint8_t((v&15U)|((v&15U)<<4)));
                std::fill(block+128,block+192,uint8_t((v>>4)*0x55U));
                std::fill(block+192,block+208,1);
                fixture::put16(block+208,0x3800); // 0.5
            }
        // Different down vectors deliberately distinguish route position vs slot.
        for(size_t i=0;i<x.size();++i)
            x[i]=float(int((i*7+i/s.cols*5)%13)-5)*0.125f;
        check(cpu_dispatch(s,e,w.data(),x.data(),routes,output.data(),statuses.data())==Status::ok,
              "KAT packed dispatch");
        for(size_t r=0;r<s.routes;++r) for(size_t row=0;row<s.rows;++row) {
            double expected=0;
            for(size_t i=0;i<s.cols;++i) {
                const int q=int((size_t(routes[r])*5+row*3+i/256)%63)-31;
                expected+=0.5*double(q)*x[(down?r*s.cols:0)+i];
            }
            const size_t pos=r*s.rows+row;
            check(statuses[pos]==Status::ok && output[pos]==float(expected),
                  "KAT dimensions and route-local inputs");
        }
        if(down) {
            auto bad=e;bad.input_elements=s.cols;output[0]=123;
            check(cpu_dispatch(s,bad,w.data(),x.data(),routes,output.data(),statuses.data())==
                  Status::bad_shape && output[0]==123,"KAT down shared-vector mismatch refused");
        }
    }
}

int main() {
    try {
        numeric();shapes();split();kat_shapes();
        std::cout<<"PACKED PASS checks="<<checks<<" scope=host_cpu_synthetic\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"FAIL "<<e.what()<<" after "<<checks<<" checks\n";
        return 1;
    }
}
