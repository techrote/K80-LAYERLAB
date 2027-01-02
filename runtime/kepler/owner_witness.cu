// Not registered with CTest. Explicit owner-approved synthetic device witness.
#include <cuda_runtime.h>
#include "packed_cuda.hpp"
#include "fixtures.hpp"
#include "host_join.hpp"
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>
using namespace layerlab::kepler;
namespace {
void require(bool b,const char* s) { if(!b) throw std::runtime_error(s); }
void cuda_ok(cudaError_t e,const char* what) {
    if(e!=cudaSuccess) throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));
}
template<class T> struct Buffer {
    T* ptr=nullptr; size_t count;
    explicit Buffer(size_t n):count(n) {
        cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ptr),n*sizeof(T)),"cudaMalloc");
    }
    Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
    ~Buffer() { if(ptr) (void)cudaFree(ptr); }
    void upload(const T* p) {
        cuda_ok(cudaMemcpy(ptr,p,count*sizeof(T),cudaMemcpyHostToDevice),"host-to-device");
    }
    void download(T* p) {
        cuda_ok(cudaMemcpy(p,ptr,count*sizeof(T),cudaMemcpyDeviceToHost),"device-to-host");
    }
};
struct Outputs { std::vector<float> values; std::vector<Status> statuses; };
Outputs run(int device,Shape s,Extents e,const uint8_t* weights,const float* input,const uint32_t* slots) {
    Sizes n{};require(exact_extents(s,e,n),"fixture shape");
    cuda_ok(cudaSetDevice(device),"cudaSetDevice");
    Buffer<uint8_t> w(e.weights_bytes);Buffer<float> x(e.input_elements),y(e.output_elements);
    Buffer<uint32_t> r(e.route_elements);Buffer<Status> st(e.status_elements);
    w.upload(weights);x.upload(input);r.upload(slots);
    cuda_ok(launch_packed(s,e,w.ptr,x.ptr,r.ptr,y.ptr,st.ptr,nullptr),"launch");
    cuda_ok(cudaStreamSynchronize(nullptr),"bounded default-stream wait");
    Outputs out{std::vector<float>(e.output_elements),std::vector<Status>(e.status_elements)};
    y.download(out.values.data());st.download(out.statuses.data());
    // Explicit transfer payload lengths, not wire bandwidth or observed topology.
    std::cout<<"fixture transfer request bytes h2d_weights="<<e.weights_bytes
             <<" h2d_input="<<e.input_elements*sizeof(float)
             <<" h2d_slots="<<e.route_elements*sizeof(uint32_t)
             <<" d2h_output="<<e.output_elements*sizeof(float)
             <<" d2h_status="<<e.status_elements*sizeof(Status)<<"\n";
    return out;
}
void compare(Shape s,Extents e,const uint8_t* weights,const float* input,
             const uint32_t* slots,const Outputs& device) {
    std::vector<float> cpu(e.output_elements);std::vector<Status> cs(e.status_elements);
    require(cpu_dispatch(s,e,weights,input,slots,cpu.data(),cs.data())==Status::ok,"CPU shape");
    require(cpu==device.values && cs==device.statuses,"GPU/CPU packed mismatch");
}
void ordinary(int device) {
    for(auto f:{Format::q8_0,Format::q4_k,Format::q5_k,Format::q6_k}) {
        auto d=fixture::make(f);
        auto v=run(device,d.s,d.ext,d.packed.data(),d.x.data(),d.routes.data());
        compare(d.s,d.ext,d.packed.data(),d.x.data(),d.routes.data(),v);
        // Same contents, distinct per-route activation vectors.
        auto rd=d;
        rd.s.route_inputs=true;require(sizes(rd.s,rd.n),"route-input shape");
        rd.ext.input_elements=rd.n.input_elements;rd.x.resize(rd.n.input_elements);
        for(size_t r=0;r<rd.s.routes;++r) for(size_t j=0;j<rd.s.cols;++j)
            rd.x[r*rd.s.cols+j]=d.x[j]+float(r)*0.25f;
        auto down=run(device,rd.s,rd.ext,rd.packed.data(),rd.x.data(),rd.routes.data());
        compare(rd.s,rd.ext,rd.packed.data(),rd.x.data(),rd.routes.data(),down);
        d.routes[1]=uint32_t(d.s.slots);
        auto refuse=run(device,d.s,d.ext,d.packed.data(),d.x.data(),d.routes.data());
        compare(d.s,d.ext,d.packed.data(),d.x.data(),d.routes.data(),refuse);
        require(refuse.statuses[d.s.rows]==Status::invalid_slot,"GPU invalid slot status");
        d.routes[1]=0;
        d.x[0]=std::numeric_limits<float>::infinity();
        auto bad=run(device,d.s,d.ext,d.packed.data(),d.x.data(),d.routes.data());
        compare(d.s,d.ext,d.packed.data(),d.x.data(),d.routes.data(),bad);
        require(bad.statuses[0]==Status::nonfinite,"GPU nonfinite status");
    }
}
void split(int first,int second) {
    auto d=fixture::make(Format::q6_k);
    const size_t rows=d.s.rows,b=d.n.slot_bytes;
    // Each device sees only its local packed bank. No peer copy or remote pointer.
    Shape a{d.s.format,2,rows,d.s.cols,2},q{d.s.format,1,rows,d.s.cols,2};
    Extents ae{2*b,d.s.cols,2,2*rows,2*rows},qe{b,d.s.cols,2,2*rows,2*rows};
    const uint32_t ar[]={0,1},br[]={0,0};
    auto aa=run(first,a,ae,d.packed.data(),d.x.data(),ar);
    auto bb=run(second,q,qe,d.packed.data()+2*b,d.x.data(),br);
    compare(a,ae,d.packed.data(),d.x.data(),ar,aa);
    compare(q,qe,d.packed.data()+2*b,d.x.data(),br,bb);
    RouteView views[]={{3,rows,bb.values.data()+rows,bb.statuses.data()+rows},
                       {0,rows,bb.values.data(),bb.statuses.data()},
                       {2,rows,aa.values.data()+rows,aa.statuses.data()+rows},
                       {1,rows,aa.values.data(),aa.statuses.data()}};
    const float gates[]={0.125f,0.25f,0.5f,0.125f};
    std::vector<float> result(rows,0);
    require(join_routes(rows,4,gates,4,views,4,nullptr,0,result.data(),rows)==Status::ok,"split join");
    for(size_t j=0;j<rows;++j) {
        float expected=0;
        for(size_t i=0;i<4;++i) expected+=gates[i]*fixture::expected(d,d.routes[i],j);
        require(result[j]==expected,"split vs analytic expected");
    }
}
int ordinal(const char* t) {
    std::string s=t;size_t read=0;int n=std::stoi(s,&read);
    require(read==s.size() && n>=0,"invalid explicit ordinal"); return n;
}
void validate(int d,int count) {
    require(d<count,"explicit ordinal unavailable");
    cudaDeviceProp p{};
    cuda_ok(cudaGetDeviceProperties(&p,d),"cudaGetDeviceProperties");
    require(p.major==3&&p.minor==7,"selected device is not SM3.7");
}
}
int main(int argc,char** argv) {
    try {
        // Refuse before any CUDA API call. No automatic enumeration or runtime test.
        require((argc==4||argc==5) &&
                std::string(argv[1])=="--owner-approved-gk210" &&
                std::string(argv[2])=="--devices",
                "explicit owner approval and one or two device ordinals required");
        int first=ordinal(argv[3]),second=argc==5?ordinal(argv[4]):-1;
        require(second<0||first!=second,"duplicate ordinals");
        int count=0,previous=0;cuda_ok(cudaGetDeviceCount(&count),"cudaGetDeviceCount");
        validate(first,count);if(second>=0) validate(second,count);
        cuda_ok(cudaGetDevice(&previous),"cudaGetDevice");
        ordinary(first);
        if(second>=0) split(first,second);
        cuda_ok(cudaSetDevice(previous),"restore previous device");
        std::cout<<"PACKED DEVICE PASS synthetic operator scope devices="<<(second<0?1:2)
                 <<" (physical board identity not established)\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"FAIL "<<e.what()<<"\n";return 1;
    }
}
