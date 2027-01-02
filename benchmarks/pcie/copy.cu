// CUDA 11.x / C++14. Physical execution is opt-in and requires separate owner admission.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <iomanip>
#include <cctype>
using Clock=std::chrono::steady_clock;
using Time=Clock::time_point;
static double us(Time a,Time b){return std::chrono::duration<double,std::micro>(b-a).count();}
static void check(cudaError_t e,const char* what){if(e!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));}
static void require(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
static unsigned long long parse(const char* s,unsigned long long lo,unsigned long long hi){
  require(s&&*s,"empty numeric value");unsigned long long v=0;
  for(const char* p=s;*p;++p){require(*p>='0'&&*p<='9',"bad numeric argument");unsigned k=*p-'0';require(v<=(std::numeric_limits<unsigned long long>::max()-k)/10,"numeric overflow");v=v*10+k;}
  require(v>=lo&&v<=hi,"numeric argument outside limit");return v;
}
struct Device {int ordinal;std::string pci,alias;};
static Device device(char** p){
  Device d{static_cast<int>(parse(p[0],0,63)),p[1],p[2]};
  require(!d.pci.empty()&&d.pci.size()<=32,"invalid PCI identity");
  require(!d.alias.empty()&&d.alias.size()<=32,"invalid alias");
  for(unsigned char c:d.alias)require(std::isalnum(c)||c=='_'||c=='-',"unsafe alias");
  return d;
}
static void select(const Device& d){
  char bdf[64]={};check(cudaDeviceGetPCIBusId(bdf,sizeof bdf,d.ordinal),"PCI identity query");
  require(d.pci==bdf,"PCI identity mismatch; stop");check(cudaSetDevice(d.ordinal),"select device");
}
struct DevMem{
  int ordinal;void* ptr=nullptr;
  DevMem(const Device& d,size_t n):ordinal(d.ordinal){
    select(d);size_t free=0,total=0;check(cudaMemGetInfo(&free,&total),"memory query");require(free>=n,"insufficient free device memory");check(cudaMalloc(&ptr,n),"device allocation");
  }
  ~DevMem(){if(ptr){cudaSetDevice(ordinal);cudaFree(ptr);}}
  DevMem(const DevMem&)=delete;DevMem& operator=(const DevMem&)=delete;
};
struct HostMem{
  void* ptr=nullptr;bool pinned;std::vector<unsigned char> storage;
  HostMem(size_t n,bool pin):pinned(pin){if(pin)check(cudaHostAlloc(&ptr,n,cudaHostAllocDefault),"pinned host allocation");else{storage.resize(n);ptr=storage.data();}}
  ~HostMem(){if(pinned&&ptr)cudaFreeHost(ptr);}
  HostMem(const HostMem&)=delete;HostMem& operator=(const HostMem&)=delete;
};
struct Peer{
  int src,dst;bool enabled=false;int capability=0,reverse=0;
  Peer(const Device&a,const Device&b,bool authorize):src(a.ordinal),dst(b.ordinal){
    check(cudaDeviceCanAccessPeer(&capability,src,dst),"directional peer capability");
    check(cudaDeviceCanAccessPeer(&reverse,dst,src),"reverse peer capability");
    if(authorize){require(capability==1,"peer unsupported; choose explicit staged mode");
      select(a);auto e=cudaDeviceEnablePeerAccess(dst,0);
      if(e==cudaErrorPeerAccessAlreadyEnabled){cudaGetLastError();throw std::runtime_error("peer already enabled; cannot own cleanup");}
      check(e,"explicit peer enable");enabled=true;}
  }
  ~Peer(){if(enabled){cudaSetDevice(src);cudaDeviceDisablePeerAccess(dst);}}
};
struct Sample{Time begin,end;double first_us,second_us;};
struct Result{
  std::string src,dst,kind;std::vector<Sample> samples;
  uint64_t payload=0,api_bytes=0,copy_count=0,setup_bytes=0,verification_bytes=0;
  int peer_forward=-1,peer_reverse=-1;bool complete=false;
};
static void deadline(Time stop){require(Clock::now()<stop,"cooperative time limit reached");}
static void pattern(void* p,size_t n,unsigned seed){auto a=static_cast<unsigned char*>(p);for(size_t i=0;i<n;i++)a[i]=static_cast<unsigned char>((i*131u+(i>>8)+seed*17u)&255u);}
static void verify(const void* a,const void*b,size_t n){require(std::memcmp(a,b,n)==0,"copy integrity failure");}
static Result single(const Device& d,size_t n,unsigned reps,Time stop,bool h2d,bool pin){
  deadline(stop);DevMem gpu(d,n);HostMem src(n,pin),dst(n,pin);Result r;
  r.src=h2d?"host":d.alias;r.dst=h2d?d.alias:"host";r.kind="host_device";
  for(unsigned i=0;i<reps;i++){
    deadline(stop);select(d);pattern(src.ptr,n,i+1);std::memset(dst.ptr,0,n);
    if(!h2d){check(cudaMemcpy(gpu.ptr,src.ptr,n,cudaMemcpyHostToDevice),"D2H setup");r.setup_bytes+=n;}
    else{check(cudaMemset(gpu.ptr,0,n),"H2D destination reset");check(cudaDeviceSynchronize(),"reset sync");}
    deadline(stop);auto a=Clock::now();
    if(h2d)check(cudaMemcpy(gpu.ptr,src.ptr,n,cudaMemcpyHostToDevice),"H2D");
    else check(cudaMemcpy(dst.ptr,gpu.ptr,n,cudaMemcpyDeviceToHost),"D2H");
    check(cudaDeviceSynchronize(),"copy completion");auto b=Clock::now();
    if(h2d){check(cudaMemcpy(dst.ptr,gpu.ptr,n,cudaMemcpyDeviceToHost),"verification");r.verification_bytes+=n;}
    verify(src.ptr,dst.ptr,n);
    r.samples.push_back({a,b,us(a,b),0});r.payload+=n;r.api_bytes+=n;r.copy_count++;
    deadline(stop);
  }
  r.complete=true;return r;
}
static Result paircopy(const Device&a,const Device&b,size_t n,unsigned reps,Time stop,bool peer){
  deadline(stop);DevMem ga(a,n),gb(b,n);Peer p(a,b,peer);HostMem src(n,true),stage(n,true),verifybuf(n,true);
  Result r;r.src=a.alias;r.dst=b.alias;r.kind=peer?"peer_api_unverified_wire_path":"explicit_host_staged";r.peer_forward=p.capability;r.peer_reverse=p.reverse;
  for(unsigned i=0;i<reps;i++){
    deadline(stop);pattern(src.ptr,n,i+1);select(a);check(cudaMemcpy(ga.ptr,src.ptr,n,cudaMemcpyHostToDevice),"pair setup");r.setup_bytes+=n;
    select(b);check(cudaMemset(gb.ptr,0,n),"pair reset");check(cudaDeviceSynchronize(),"pair reset sync");std::memset(stage.ptr,0,n);
    select(a);deadline(stop);auto begin=Clock::now();Time middle;
    if(peer){check(cudaMemcpyPeer(gb.ptr,b.ordinal,ga.ptr,a.ordinal,n),"peer API copy");check(cudaDeviceSynchronize(),"source sync");select(b);check(cudaDeviceSynchronize(),"destination sync");middle=Clock::now();}
    else{check(cudaMemcpy(stage.ptr,ga.ptr,n,cudaMemcpyDeviceToHost),"stage D2H");check(cudaDeviceSynchronize(),"stage D2H completion");middle=Clock::now();deadline(stop);select(b);check(cudaMemcpy(gb.ptr,stage.ptr,n,cudaMemcpyHostToDevice),"stage H2D");check(cudaDeviceSynchronize(),"stage H2D completion");}
    auto end=Clock::now();select(b);check(cudaMemcpy(verifybuf.ptr,gb.ptr,n,cudaMemcpyDeviceToHost),"pair verification");r.verification_bytes+=n;
    verify(src.ptr,verifybuf.ptr,n);r.samples.push_back({begin,end,us(begin,middle),peer?0:us(middle,end)});
    r.payload+=n;r.api_bytes+=peer?n:2*n;r.copy_count+=peer?1:2;deadline(stop);
  }
  r.complete=true;return r;
}
static double percentile(std::vector<double> v,double p){require(!v.empty(),"empty samples");std::sort(v.begin(),v.end());size_t i=static_cast<size_t>(p*v.size()+0.999999999)-1;return v.at(std::min(i,v.size()-1));}
static void print(const Result&r){
  std::vector<double> v,a,b;double elapsed=0;
  for(auto s:r.samples){double d=us(s.begin,s.end);v.push_back(d);a.push_back(s.first_us);if(s.second_us>0)b.push_back(s.second_us);elapsed+=d;}
  require(r.complete&&elapsed>0,"incomplete result");
  std::cout<<"{\"from\":\""<<r.src<<"\",\"to\":\""<<r.dst<<"\",\"kind\":\""<<r.kind<<"\",\"status\":\"PASS\",\"samples\":"<<v.size()<<",\"logical_payload_bytes\":"<<r.payload<<",\"observed_api_copy_bytes\":"<<r.api_bytes<<",\"observed_wire_bytes\":null,\"copy_count\":"<<r.copy_count<<",\"setup_bytes\":"<<r.setup_bytes<<",\"verification_bytes\":"<<r.verification_bytes<<",\"p50_us\":"<<percentile(v,.5)<<",\"p95_us\":"<<percentile(v,.95)<<",\"p99_us\":"<<percentile(v,.99)<<",\"active_payload_MB_per_s\":"<<r.payload/elapsed<<",\"first_leg_p50_us\":"<<percentile(a,.5)<<",\"second_leg_p50_us\":";
  if(b.empty())std::cout<<"null";else std::cout<<percentile(b,.5);
  std::cout<<",\"peer_forward\":"<<(r.peer_forward<0?"null":std::to_string(r.peer_forward))<<",\"peer_reverse\":"<<(r.peer_reverse<0?"null":std::to_string(r.peer_reverse))<<",\"direct_copy_verified\":null}";
}
static double overlap(const Result&a,const Result&b){
  double total=0;for(auto x:a.samples)for(auto y:b.samples){auto s=std::max(x.begin,y.begin),e=std::min(x.end,y.end);if(e>s)total+=us(s,e);}return total;
}
int main(int argc,char**argv){
  try{
    // No CUDA call occurs before all arguments and owner authorization are checked.
    require(argc>=9&&std::string(argv[1])=="--owner-approved","usage: --owner-approved MODE ORD PCI ALIAS BYTES REPS SECONDS [ORD PCI ALIAS] [--approved-peer]");
    std::string mode=argv[2];bool pair=mode=="staged"||mode=="peer",concurrent=mode=="concurrent-h2d"||mode=="concurrent-d2h";
    bool singlemode=mode=="pageable-h2d"||mode=="pageable-d2h"||mode=="pinned-h2d"||mode=="pinned-d2h";
    require(singlemode||pair||concurrent,"unknown mode");
    require(argc==(pair||concurrent?(mode=="peer"?13:12):9),"invalid argument count");
    Device a=device(argv+3),b=a;size_t n=static_cast<size_t>(parse(argv[6],1024,8*1024*1024));
    unsigned reps=static_cast<unsigned>(parse(argv[7],1,128)),seconds=static_cast<unsigned>(parse(argv[8],1,30));
    require(static_cast<uint64_t>(n)*reps*(pair||concurrent?2:1)<=512ull*1024*1024,"timed API traffic cap 512 MiB");
    if(pair||concurrent){b=device(argv+9);require(a.ordinal!=b.ordinal&&a.pci!=b.pci&&a.alias!=b.alias,"distinct devices required");}
    if(mode=="peer")require(std::string(argv[12])=="--approved-peer","peer enablement requires explicit approval");
    auto stop=Clock::now()+std::chrono::seconds(seconds);
    std::cout<<std::setprecision(10);
    if(concurrent){
      bool h2d=mode=="concurrent-h2d";
      auto fa=std::async(std::launch::async,[&](){return single(a,n,reps,stop,h2d,true);});
      auto fb=std::async(std::launch::async,[&](){return single(b,n,reps,stop,h2d,true);});
      auto ra=fa.get(),rb=fb.get();
      auto begin=std::min(ra.samples.front().begin,rb.samples.front().begin),end=std::max(ra.samples.back().end,rb.samples.back().end);
      std::cout<<"{\"status\":\"PASS\",\"mode\":\""<<mode<<"\",\"results\":[";print(ra);std::cout<<",";print(rb);
      std::cout<<"],\"measured_timed_interval_overlap_us\":"<<overlap(ra,rb)<<",\"span_payload_MB_per_s\":"<<(ra.payload+rb.payload)/us(begin,end)<<"}\n";
    }else{auto r=pair?paircopy(a,b,n,reps,stop,mode=="peer"):single(a,n,reps,stop,mode.find("h2d")!=std::string::npos,mode.find("pinned")==0);print(r);std::cout<<"\n";}
    return 0;
  }catch(const std::exception&e){std::cerr<<"FAIL (no complete receipt): "<<e.what()<<"\n";return 1;}
}
