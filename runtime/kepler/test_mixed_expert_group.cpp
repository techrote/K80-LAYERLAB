#define LAYERLAB_MIXED_HOST_TEST
#include "mixed_expert_group_warp4.cu"
#include "mixed_expert_group_contract.hpp"
#include <vector>
#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <cstring>
using namespace layerlab::kepler;
static unsigned checks=0;
void q(bool ok,const char* what){++checks;if(!ok)throw std::runtime_error(what);}
void put16(unsigned char* b,unsigned value){b[0]=value&255;b[1]=value>>8;}
constexpr double scales=1.0/512.0, mins=1.0/2048.0;
constexpr int truth_iq[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
// Independent fixture constructor knows the intended dense values before
// packing, and uses group-wise bit writes rather than the target decoder.
std::vector<double> encode(unsigned type,unsigned seed,unsigned char* bytes){
 unsigned count=type==8?32:256;std::vector<double> values(count);
 std::fill_n(bytes,mixed_block_bytes(type),0);
 if(type==8){
  put16(bytes,0x1c00);
  for(unsigned i=0;i<32;++i){int k=int((seed*17+i*31)%255)-127;bytes[2+i]=static_cast<unsigned char>(k);values[i]=double(k)/256.;}
 }else if(type==12||type==13){
  put16(bytes,0x1800);put16(bytes+2,0x1000);
  unsigned sc[8],mn[8];
  for(unsigned j=0;j<8;++j){sc[j]=(seed+17*j)%64;mn[j]=(seed*3+11*j)%64;}
  for(unsigned j=0;j<4;++j){
   bytes[4+j]=sc[j]|((sc[j+4]>>4)<<6);
   bytes[8+j]=mn[j]|((mn[j+4]>>4)<<6);
   bytes[12+j]=(sc[j+4]&15)|((mn[j+4]&15)<<4);
  }
  unsigned qbase=type==12?16:48;
  for(unsigned group=0;group<8;++group)for(unsigned k=0;k<32;++k){
   unsigned x=(seed*7+group*13+k*11)%(type==12?16:32);
   bytes[qbase+(group/2)*32+k]|=(x&15)<<(4*(group&1));
   if(type==13&&x>=16)bytes[16+k]|=1u<<group;
   values[group*32+k]=scales*sc[group]*x-mins*mn[group];
  }
 }else if(type==14){
  put16(bytes+208,0x1800);
  int sc[16];for(unsigned j=0;j<16;++j){sc[j]=int((seed+5*j)%17)-8;bytes[192+j]=static_cast<unsigned char>(sc[j]);}
  for(unsigned h=0;h<2;++h)for(unsigned quarter=0;quarter<4;++quarter)for(unsigned k=0;k<32;++k){
   unsigned i=h*128+quarter*32+k,code=(seed*9+i*7)%64;
   unsigned lo_index=h*64+(quarter&1)*32+k,hi_index=128+h*32+k;
   bytes[lo_index]|=(code&15)<<(quarter>=2?4:0);
   bytes[hi_index]|=(code>>4)<<(quarter*2);
   values[i]=scales*sc[i/16]*(int(code)-32);
  }
 }else if(type==23){
  put16(bytes,0x1000);unsigned high=0;
  int sc[8];for(unsigned j=0;j<8;++j){
   unsigned u=(seed*5+j*23)%64;sc[j]=int(u)-32;
   high|=(u>>4)<<(2*j);bytes[4+j/2]|=(u&15)<<(4*(j&1));
  }
  put16(bytes+2,high);
  for(unsigned group=0;group<8;++group)for(unsigned k=0;k<16;++k){
   unsigned a=(seed+group*5+k*3)%16,b=(seed*3+group*7+k*11)%16;
   bytes[8+16*group+k]=a|(b<<4);
   values[group*32+k]=mins*sc[group]*truth_iq[a];values[group*32+k+16]=mins*sc[group]*truth_iq[b];
  }
 }else throw std::runtime_error("fixture invalid quant");
 return values;
}
double max_error=0;
void near(float actual,double expected,const char* why){
 double error=std::abs(double(actual)-expected);max_error=std::max(max_error,error);
 q(finite32(actual)&&error<=0.0001+0.0001*std::abs(expected),why);
}
float warp_dot(unsigned type,const unsigned char* row,const float* x,unsigned width){
 float lanes[32]{};for(unsigned i=0;i<32;++i)if(!row_partial(type,row,x,width,i,lanes[i]))throw std::runtime_error("target CPU row partial rejected valid fixture");
 for(unsigned stride=16;stride;stride/=2)for(unsigned i=0;i<stride;++i)lanes[i]+=lanes[i+stride];
 return lanes[0];
}
struct Matrix{std::vector<unsigned char> packed;std::vector<double> oracle;std::vector<float> target;};
Matrix project(unsigned type,unsigned rows,unsigned width,unsigned kind,const std::vector<float>& in,const std::vector<double>& oracle_in,bool routeInputs,const std::vector<unsigned>& order={1,0}){
 unsigned be=mixed_block_elements(type),bb=mixed_block_bytes(type),nb=width/be;
 const auto count=unsigned(order.size());Matrix m;m.packed.resize(std::size_t(count)*rows*nb*bb);m.oracle.resize(count*rows);m.target.resize(count*rows);
 // Actual ordering: local slot1 first, local slot0 second. Generate distinct rows.
 for(unsigned slot=0;slot<count;++slot){
  unsigned route=unsigned(std::find(order.begin(),order.end(),slot)-order.begin());q(route<count,"fixture has one route per local slot");
  const auto* x=in.data()+(routeInputs?route*width:0);
  const auto* px=oracle_in.data()+(routeInputs?route*width:0);
  for(unsigned row=0;row<rows;++row){
   auto* dst=m.packed.data()+(std::size_t(slot)*rows+row)*nb*bb;
   double expected=0,isolated=0;
   for(unsigned b=0;b<nb;++b){
    auto v=encode(type,slot*19+row*23+b*17+kind*43,dst+b*bb);
    for(unsigned k=0;k<be;++k){expected+=v[k]*px[b*be+k];isolated+=v[k]*double(x[b*be+k]);}
   }
   const auto i=route*rows+row;
   m.oracle[i]=expected;m.target[i]=warp_dot(type,dst,x,width);
   near(m.target[i],isolated,"isolated target packed projection vs independent dense fixture");
  }
 }
 return m;
}
int main()try{
 for(unsigned type:{8u,12u,13u,14u,23u}){
  std::vector<unsigned char> block(mixed_block_bytes(type));
  for(unsigned seed=0;seed<11;++seed){
   auto truth=encode(type,seed,block.data());
   for(unsigned i=0;i<truth.size();++i){float v=0;q(weight_element(type,block.data(),i,v)&&double(v)==truth[i],"exact independently encoded block sample");}
  }
  unsigned offset=type==14?208:0;put16(block.data()+offset,0x7c00);float v=0;
  q(!weight_element(type,block.data(),0,v),"infinite scale rejected");
  put16(block.data()+offset,0x7e00);q(!weight_element(type,block.data(),0,v),"NaN scale rejected");
 }
 // Extra independent nonfinite activation and malformed row controls.
 std::array<unsigned char,34> valid{};encode(8,2,valid.data());
 std::array<float,32> badInput{};badInput[0]=std::numeric_limits<float>::quiet_NaN();float partial=0;
 q(!row_partial(8,valid.data(),badInput.data(),32,0,partial),"NaN input rejected");
 q(!row_partial(8,valid.data(),badInput.data(),31,0,partial)&&!row_partial(8,valid.data(),badInput.data(),32,32,partial),"invalid width and lane rejected");
 unsigned char bits[2]={1,0};float scale=0;q(half16(bits,scale)&&scale==std::ldexp(1.f,-24),"half subnormal retained");
 bits[0]=0;bits[1]=128;q(half16(bits,scale)&&scale==0.f&&std::signbit(scale),"negative half zero retained");
 const unsigned triplets[][3]={{12,12,14},{12,12,13},{23,23,13},{13,13,14},{14,14,8}};
 const unsigned long long expertBytes[][3]={{589824,589824,860160},{589824,589824,720896},{557056,557056,720896},{720896,720896,860160},{860160,860160,1114112}};
 unsigned slots[]={1,0}, fullSlots[]={255,0,1,2,3,4,5,6};
 for(unsigned t=0;t<5;++t){
  auto g=triplets[t][0],u=triplets[t][1],d=triplets[t][2];
  MixedExpertExtents e{2*expertBytes[t][0],2*expertBytes[t][1],2*expertBytes[t][2],8192,8,4096,4096,16384,16384};MixedExpertPlan p{};
  q(mixed_plan(g,u,d,2,2,slots,e,p)&&p.gate_grid_x==128&&p.down_grid_x==512&&p.grid_y==2&&p.threads==128,"exact actual selected two-slot plan");
  MixedExpertExtents f{256*expertBytes[t][0],256*expertBytes[t][1],256*expertBytes[t][2],8192,32,16384,16384,65536,65536};
  q(mixed_plan(g,u,d,256,8,fullSlots,f,p)&&p.grid_y==8,"actual full 256-bank/top8 plan");
  unsigned duplicate[]={0,0},invalid[]={0,2};
  q(!mixed_plan(g,u,d,2,2,duplicate,e,p)&&!mixed_plan(g,u,d,2,2,invalid,e,p),"duplicate and invalid actual slot refusal");
  for(unsigned i=0;i<9;++i){
   auto changed=e;switch(i){case 0:++changed.gate;break;case 1:++changed.up;break;case 2:++changed.down;break;case 3:++changed.activation;break;case 4:++changed.slots;break;case 5:++changed.scratch;break;case 6:++changed.scratch_status;break;case 7:++changed.output;break;default:++changed.output_status;}
   q(!mixed_plan(g,u,d,2,2,slots,changed,p),"each declared extent exact");
  }
  std::vector<float> input(2048);std::vector<double> ref(2048);
  for(unsigned i=0;i<input.size();++i)ref[i]=input[i]=float(int((i*13)%29)-14)/2048.f;
  auto gate=project(g,512,2048,1,input,ref,false),up=project(u,512,2048,2,input,ref,false);
  q(gate.packed.size()==e.gate&&up.packed.size()==e.up,"actual packed expert bank extents");
  std::vector<float> scratch(1024);std::vector<double> oracle(1024);
  for(unsigned i=0;i<scratch.size();++i){
   double a=gate.oracle[i],b=up.oracle[i];oracle[i]=(a/(1+std::exp(-a)))*b;
   q(gated(gate.target[i],up.target[i],scratch[i]),"target fused gate/up value finite");
   near(scratch[i],oracle[i],"independent double SwiGLU reference");
  }
  auto down=project(d,2048,512,3,scratch,oracle,true);
  q(down.packed.size()==e.down,"actual mixed down packed extents");
  for(unsigned i=0;i<down.target.size();++i)near(down.target[i],down.oracle[i],"full independently encoded triplet output");
  std::cout<<"tuple "<<g<<"/"<<u<<"/"<<d<<" two resident slots, 4096 full outputs, max_abs so far "<<max_error<<"\n";
 }
 // Real top8 shape on the IQ4_XS/Q5_K tuple, all eight selected local slots
 // and deliberately nontrivial order; still entirely synthetic host bytes.
 const std::vector<unsigned> order={7,2,4,0,6,1,3,5};std::vector<float> input8(2048);std::vector<double> ref8(2048);
 for(unsigned i=0;i<input8.size();++i)ref8[i]=input8[i]=float(int((i*7)%31)-15)/2048.f;
 auto gate8=project(23,512,2048,4,input8,ref8,false,order),up8=project(23,512,2048,5,input8,ref8,false,order);
 std::vector<float> scratch8(8*512);std::vector<double> oracle8(8*512);
 for(unsigned i=0;i<scratch8.size();++i){double a=gate8.oracle[i],b=up8.oracle[i];oracle8[i]=(a/(1+std::exp(-a)))*b;q(gated(gate8.target[i],up8.target[i],scratch8[i]),"top8 fused value finite");near(scratch8[i],oracle8[i],"top8 independent fused value");}
 auto down8=project(13,2048,512,6,scratch8,oracle8,true,order);
 for(unsigned i=0;i<down8.target.size();++i)near(down8.target[i],down8.oracle[i],"top8 independent full selected output");
 std::cout<<"tuple 23/23/13 actual top8 selected shape, 16384 full outputs, max_abs "<<max_error<<"\n";
 float z=0;
 q(!gated(std::numeric_limits<float>::infinity(),1,z)&&!gated(1,std::numeric_limits<float>::quiet_NaN(),z),"nonfinite SwiGLU refuses");
 q(gated(-1000.f,1.f,z)&&z==0.f,"stable negative saturated gate");
 MixedExpertPlan p{};MixedExpertExtents ext{};
 q(!mixed_plan(23,23,8,2,2,slots,ext,p)&&!mixed_plan(12,13,14,2,2,slots,ext,p),"unobserved tuple refused");
 std::cout<<"MIXED_EXPERT_CPU_PASS checks="<<checks<<" max_abs="<<max_error<<"\n";return 0;
}catch(const std::exception& e){std::cerr<<"FAIL check "<<checks<<" "<<e.what()<<"\n";return 1;}

