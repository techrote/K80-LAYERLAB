#include "packed_strided.hpp"
#include "fixtures.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace layerlab::kepler;
static void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
int main()try {
    const float nan=std::numeric_limits<float>::quiet_NaN();
    for(auto f:{Format::q8_0,Format::q4_k,Format::q5_k,Format::q6_k}){
        auto d=fixture::make(f);
        const auto l=layout(f);
        // Non-aligned logical tail, unaligned byte row and slot stride,
        // multiple routes including repeated local expert.
        const size_t cols=l.elements+5;
        StridedShape s{f,d.s.slots,d.s.rows,cols,d.s.routes,
            2*l.bytes+7,3*(2*l.bytes+7)+11,cols+9,true};
        StridedSizes n{};check(strided_sizes(s,n),"strided size");
        Extents e{n.weight_span,n.input_span,s.routes,n.outputs,n.outputs};
        std::vector<uint8_t> weights(n.weight_span,0xff);
        for(size_t slot=0;slot<s.slots;++slot)for(size_t row=0;row<s.rows;++row){
            const auto offset=slot*s.slot_stride_bytes+row*s.row_stride_bytes;
            const auto src=slot*d.n.slot_bytes+row*d.n.row_bytes;
            std::copy_n(d.packed.data()+src,2*l.bytes,weights.data()+offset);
        }
        std::vector<float> input(n.input_span,nan),out(n.outputs,123);
        std::vector<Status> st(n.outputs,Status::bad_shape);
        for(size_t r=0;r<s.routes;++r)for(size_t i=0;i<cols;++i)
            input[r*s.input_stride_elements+i]=float(int((i*3+r*5)%13)-6)*.125f;
        auto run=[&]{return cpu_strided(s,e,weights.data(),input.data(),d.routes.data(),out.data(),st.data());};
        check(run()==Status::ok,"dispatch");
        for(size_t route=0;route<s.routes;++route)for(size_t row=0;row<s.rows;++row){
            const auto* w=d.unpacked.data()+(d.routes[route]*d.s.rows+row)*d.s.cols;
            double expected=0;
            for(size_t i=0;i<cols;++i)expected+=double(w[i])*input[route*s.input_stride_elements+i];
            size_t o=route*s.rows+row;
            check(st[o]==Status::ok&&out[o]==float(expected),"independent analytic oracle");
        }
        // Shared-input view reuses the same bank; exact extent excludes gaps.
        auto shared=s;shared.route_inputs=false;shared.input_stride_elements=0;
        auto ee=e;ee.input_elements=cols;
        check(cpu_strided(shared,ee,weights.data(),input.data(),d.routes.data(),out.data(),st.data())==Status::ok,
            "shared view");
        for(size_t route=0;route<s.routes;++route)for(size_t row=0;row<s.rows;++row){
            double expected=0;const auto* w=d.unpacked.data()+(d.routes[route]*d.s.rows+row)*d.s.cols;
            for(size_t i=0;i<cols;++i)expected+=double(w[i])*input[i];
            check(st[route*s.rows+row]==Status::ok&&out[route*s.rows+row]==float(expected),"shared analytic");
        }
        d.routes[1]=uint32_t(s.slots);
        input[2*s.input_stride_elements+cols-1]=nan;
        check(run()==Status::ok,"individual failures");
        for(size_t row=0;row<s.rows;++row){
            check(st[s.rows+row]==Status::invalid_slot&&out[s.rows+row]==0,"invalid route");
            check(st[2*s.rows+row]==Status::nonfinite&&out[2*s.rows+row]==0,"valid tail nonfinite");
            check(st[row]==Status::ok&&st[3*s.rows+row]==Status::ok,"isolated route statuses");
        }
        // Last block's scale must remain valid, even with only 5 live values.
        const size_t last_block=2*s.slot_stride_bytes+l.bytes;
        const size_t scale=last_block+(f==Format::q6_k?208:0);
        weights[scale]=0;weights[scale+1]=0x7c;
        check(run()==Status::ok&&st[0]==Status::nonfinite&&st[3*s.rows]==Status::nonfinite,
            "nonfinite stored scale rejected for both repeated routes");
        auto bad=e;--bad.weights_bytes;std::fill(out.begin(),out.end(),123);
        std::fill(st.begin(),st.end(),Status::bad_shape);
        check(cpu_strided(s,bad,weights.data(),input.data(),d.routes.data(),out.data(),st.data())==Status::bad_shape,
            "short last physical block rejected");
        check(std::all_of(out.begin(),out.end(),[](float x){return x==123;})&&
            std::all_of(st.begin(),st.end(),[](Status x){return x==Status::bad_shape;}),"refusal preserves outputs");
        auto wrong=s;wrong.row_stride_bytes=2*l.bytes-1;check(!strided_sizes(wrong,n),"overlap rows");
        wrong=s;wrong.slot_stride_bytes=1;check(!strided_sizes(wrong,n),"overlap slots");
        wrong=s;wrong.input_stride_elements=cols-1;check(!strided_sizes(wrong,n),"overlap inputs");
        wrong=s;wrong.row_stride_bytes=SIZE_MAX;check(!strided_sizes(wrong,n),"overflow stride");
        wrong=s;wrong.cols=SIZE_MAX;check(!strided_sizes(wrong,n),"overflow cols");
        wrong=s;wrong.format=static_cast<Format>(99);check(!strided_sizes(wrong,n),"unknown layout");
        wrong=shared;wrong.input_stride_elements=cols;check(!strided_sizes(wrong,n),"ambiguous shared stride");
        std::cout<<"format "<<static_cast<unsigned>(f)<<": exact padded and strided oracle, shared/routed views and refusal PASS\n";
    }
    std::cout<<"Strided warp CPU contract PASS; no GPU executed.\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<'\n';return 1;}
