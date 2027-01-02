#define LAYERLAB_PACKED_ACT_HOST
#include "layer38_packed_activation.cu"
#include "layer38_packed_activation_contract.hpp"
#define LAYERLAB_MIXED_HOST_TEST
#include "mixed_expert_group_warp4.cu"
#include "ggml.h"
#include "ggml-cpu.h"
#include <array>
#include <vector>
#include <algorithm>
#include <limits>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
using namespace layerlab::kepler;
unsigned checks=0;
static void need(bool b,const char* why){++checks;if(!b)throw std::runtime_error(why);}
static void put16(unsigned char* p,unsigned x){p[0]=x&255;p[1]=x>>8;}
static void encode6(unsigned char* p,unsigned seed){std::fill_n(p,210,0);put16(p+208,0x1400u+seed%8u);for(unsigned g=0;g<16;++g)p[192+g]=static_cast<unsigned char>(int((seed+5*g)%17)-8);
 for(unsigned i=0;i<256;++i){unsigned h=i/128,j=i%128,g=j/32,k=j%32,code=(seed*9+i*7+i/19)%64;p[h*64+(g&1)*32+k]|=(code&15)<<(g>=2?4:0);p[128+h*32+k]|=(code>>4)<<(2*g);}}
static void encode8(unsigned char* p,unsigned seed){put16(p,0x1400u+seed%8u);for(unsigned i=0;i<32;++i)p[2+i]=static_cast<unsigned char>(int((seed*17+i*31+i/7)%255)-127);}
static float dense(unsigned type,const unsigned char* weights,const float* x,unsigned width){float p[32]{};for(unsigned i=0;i<32;++i)need(row_partial(type,weights,x,width,i,p[i]),"old dense valid");for(unsigned d=16;d;d>>=1)for(unsigned i=0;i<d;++i)p[i]+=p[i+d];return p[0];}
static float native(const ggml_type_traits_cpu* t,unsigned n,const unsigned char* w,const unsigned char* x){float out=0;t->vec_dot(int(n),&out,0,w,0,x,0,1);return out;}
struct Stats{double oldmax=0,newmax=0;unsigned oldout=0,n=0;void compare(float old,float actual,float oracle){need(std::isfinite(oracle)&&std::isfinite(actual),"finite projection");double tol=2e-6+2e-5*std::abs(double(oracle));double de=std::abs(double(old)-oracle),pe=std::abs(double(actual)-oracle);oldmax=std::max(oldmax,de);newmax=std::max(newmax,pe);oldout+=de>tol;++n;need(pe<=tol,"candidate discrepancy vs native packed dot");}};
int main()try{
 ggml_cpu_init();auto* g=ggml_get_type_traits_cpu(GGML_TYPE_Q6_K);auto* d=ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);auto* k=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
 need(g&&d&&k&&g->vec_dot&&d->vec_dot&&k->from_float&&d->from_float,"native traits present");need(g->vec_dot_type==GGML_TYPE_Q8_K&&d->vec_dot_type==GGML_TYPE_Q8_0,"actual native pack choice");need(ggml_type_size(GGML_TYPE_Q8_K)==292&&ggml_type_size(GGML_TYPE_Q8_0)==34&&ggml_type_size(GGML_TYPE_Q6_K)==210,"actual native block sizes");
 std::array<unsigned,8> order{7,2,4,0,6,1,3,5};Layer38PackExtents e{8*860160,8*860160,8*1114112,2336,32,16384,16384,4352,65536,65536};need(layer38_pack_plan(8,8,order.data(),e),"actual selected top8 extent");auto dup=order;dup[1]=dup[0];need(!layer38_pack_plan(8,8,dup.data(),e)&&!layer38_pack_plan(8,7,order.data(),e),"duplicate or incomplete top8 refuses");for(unsigned j=0;j<10;++j){auto c=e;size_t* fields[]={&c.gate,&c.up,&c.down,&c.packed_input,&c.slots,&c.scratch,&c.scratch_status,&c.packed_routes,&c.output,&c.output_status};++*fields[j];need(!layer38_pack_plan(8,8,order.data(),c),"each exact extent");}
 std::array<float,2048> x{};for(unsigned i=0;i<x.size();++i)x[i]=float(int((i*131+i/7)%997)-498)/16277.f;
 // Native Q8_K first max tie retains sign; positive and negative scale cases.
 x[0]=.0625f;x[1]=-.0625f;x[256]=-.0625f;x[257]=.0625f;
 std::vector<unsigned char> xk(2336,0);k->from_float(x.data(),xk.data(),2048);
 for(unsigned b=0;b<8;++b)need(layer38::validate_q8k(xk.data()+b*292),"validate actual native packed input");need(layer38::f32(xk.data())<0&&layer38::f32(xk.data()+292)>0,"signed Q8_K max preserves sign");
 std::array<float,256> zeros{};std::array<unsigned char,292> zk{};zk.fill(0x5a);k->from_float(zeros.data(),zk.data(),256);need(layer38::validate_q8k(zk.data()),"zero native block permits untouched bsums");
 auto corrupt=xk;corrupt[260]^=1;need(!layer38::validate_q8k(corrupt.data()),"nonzero native bsums mismatch refuses");corrupt=xk;corrupt[4]=128;need(!layer38::validate_q8k(corrupt.data()),"noncanonical -128 Q8_K refuses");
 std::array<unsigned char,34> z8{};put16(z8.data(),0x7c00);need(!layer38::validate_q8(z8.data()),"Q8_0 nonfinite scale refuses");put16(z8.data(),0xbc00);need(!layer38::validate_q8(z8.data()),"Q8_0 negative scale refuses");put16(z8.data(),0);z8[2]=128;need(!layer38::validate_q8(z8.data()),"Q8_0 invalid -128 refuses");
 Stats gates,ups,downs;double scratchmax=0,chainmax=0,joinmax=0;unsigned routepackdiff=0,packbytediff=0,chainout=0;
 std::vector<float> refscratch(4096),candscratch(4096),refout(16384),candout(16384);std::array<unsigned char,1680> gw{},uw{};std::array<unsigned char,544> dw{};
 for(unsigned route=0;route<8;++route){unsigned slot=order[route];for(unsigned row=0;row<512;++row){for(unsigned b=0;b<8;++b){encode6(gw.data()+b*210,slot*19+row*23+b*17+11);encode6(uw.data()+b*210,slot*29+row*31+b*13+53);}
 float a=0,u=0;need(layer38::row6(gw.data(),xk.data(),2048,a)&&layer38::row6(uw.data(),xk.data(),2048,u),"candidate packed gate/up");float na=native(g,2048,gw.data(),xk.data()),nu=native(g,2048,uw.data(),xk.data());gates.compare(dense(14,gw.data(),x.data(),2048),a,na);ups.compare(dense(14,uw.data(),x.data(),2048),u,nu);
 unsigned ix=route*512+row;need(layer38::gate(a,u,candscratch[ix])&&layer38::gate(na,nu,refscratch[ix]),"F32 SwiGLU mathematical seam");scratchmax=std::max(scratchmax,std::abs(double(candscratch[ix])-refscratch[ix]));}}
 for(unsigned route=0;route<8;++route){unsigned slot=order[route];auto* refx=refscratch.data()+route*512;auto* candx=candscratch.data()+route*512;std::array<unsigned char,544> refp{},candp{};d->from_float(refx,refp.data(),512);d->from_float(candx,candp.data(),512);bool different=false;for(unsigned i=0;i<544;++i)if(refp[i]!=candp[i]){++packbytediff;different=true;}routepackdiff+=different;
 for(unsigned b=0;b<16;++b)need(layer38::validate_q8(refp.data()+34*b)&&layer38::validate_q8(candp.data()+34*b),"actual down pack valid");
 for(unsigned row=0;row<2048;++row){for(unsigned b=0;b<16;++b)encode8(dw.data()+b*34,slot*7+row*17+b*11+101);float same=0,chain=0;need(layer38::row8(dw.data(),refp.data(),512,same)&&layer38::row8(dw.data(),candp.data(),512,chain),"candidate down packed row");float oracle=native(d,512,dw.data(),refp.data());downs.compare(dense(8,dw.data(),refx,512),same,oracle);refout[route*2048+row]=oracle;candout[route*2048+row]=chain;double de=std::abs(double(chain)-oracle);chainmax=std::max(chainmax,de);chainout+=de>2e-6+2e-5*std::abs(double(oracle));}}
 // Exact observed routed F32 weighted left fold; no shared-expert branch here.
 constexpr float w[8]={.18f,.03f,.21f,.09f,.14f,.07f,.17f,.11f};for(unsigned i=0;i<2048;++i){float a=w[0]*refout[i],b=w[0]*candout[i];for(unsigned j=1;j<8;++j){a+=w[j]*refout[j*2048+i];b+=w[j]*candout[j*2048+i];}need(std::isfinite(a)&&std::isfinite(b),"F32 join finite");joinmax=std::max(joinmax,std::abs(double(a)-b));}
 need(gates.oldout&&ups.oldout&&downs.oldout,"old dense reference demonstrably not native parity");
 std::printf("gate n=%u old_outside=%u old_max=%.9g candidate_max=%.9g\n",gates.n,gates.oldout,gates.oldmax,gates.newmax);
 std::printf("up n=%u old_outside=%u old_max=%.9g candidate_max=%.9g\n",ups.n,ups.oldout,ups.oldmax,ups.newmax);
 std::printf("down n=%u old_outside=%u old_max=%.9g candidate_max=%.9g\n",downs.n,downs.oldout,downs.oldmax,downs.newmax);
 std::printf("chain scratch_max=%.9g pack_routes_different=%u pack_bytes_different=%u chain_down_max=%.9g chain_down_outside=%u join_max=%.9g\n",scratchmax,routepackdiff,packbytediff,chainmax,chainout,joinmax);
 std::printf("LAYER38_NATIVE_PACKED_PASS checks=%u\n",checks);return 0;
}catch(const std::exception& ex){std::fprintf(stderr,"FAIL check=%u %s\n",checks,ex.what());return 1;}
