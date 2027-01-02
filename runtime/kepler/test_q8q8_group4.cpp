#include "q8q8_group4_contract.hpp"
#include <array>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <algorithm>
using layerlab::kepler::Q8Q8Plan;
using layerlab::kepler::q8q8_plan;
static unsigned checks=0;
static void need(bool x){++checks;if(!x)throw std::runtime_error("fixture assertion failed");}
static int signed_byte(unsigned b){return b<128?(int)b:(int)b-256;}
static float half(unsigned b){
    int e=(b>>10)&31;unsigned m=b&1023;
    if(e==31)return std::numeric_limits<float>::quiet_NaN();
    float v=e?std::ldexp(float(1024+m),e-25):std::ldexp(float(m),-24);
    return b&32768?-v:v;
}
static unsigned u16(const uint8_t *p){return p[0]|(unsigned(p[1])<<8);}
static void fill(uint8_t *p,unsigned blocks,unsigned seed){
    constexpr unsigned scales[]={0x0000,0x0001,0x1800,0x2400,0x2c00,0xa000,0x3000};
    for(unsigned b=0;b<blocks;b++){
        unsigned s=scales[(b+seed)%7];p[34*b]=uint8_t(s);p[34*b+1]=uint8_t(s>>8);
        for(unsigned k=0;k<32;k++){seed=1664525u*seed+1013904223u;p[34*b+2+k]=uint8_t(seed>>24);}
    }
}
// Independent dense dequantized scalar oracle, not the kernel grouping.
static double scalar(const uint8_t *w,const uint8_t *x,unsigned nb){
    double sum=0;
    for(unsigned b=0;b<nb;b++){
        double wd=half(u16(w+b*34)),xd=half(u16(x+b*34));
        if(!std::isfinite(wd)||!std::isfinite(xd))return std::numeric_limits<double>::quiet_NaN();
        for(unsigned k=0;k<32;k++)sum+=(wd*signed_byte(w[b*34+k+2]))*(xd*signed_byte(x[b*34+k+2]));
    }
    return sum;
}
// Emulates grouped integer reduction and FP32 accumulation order, independent
// from dense oracle; includes final partial block-group/row-warp tails.
static float grouped(const uint8_t *w,const uint8_t *x,unsigned nb){
    std::array<float,32> sum{};std::array<bool,32> bad{};
    for(unsigned base=0;base<nb;base+=8)for(unsigned g=0;g<8;g++){
        unsigned b=base+g;if(b>=nb)continue;
        std::array<int,4> dot{};
        for(unsigned sub=0;sub<4;sub++)for(unsigned k=0;k<4;k++){
            unsigned off=b*34+2+sub*8+k*2;
            unsigned wp=u16(w+off),xp=u16(x+off);
            dot[sub]+=signed_byte(wp&255)*signed_byte(xp&255)+signed_byte(wp>>8)*signed_byte(xp>>8);
        }
        int d=(dot[0]+dot[2])+(dot[1]+dot[3]);
        float wd=half(u16(w+b*34)),xd=half(u16(x+b*34));
        if(!std::isfinite(wd)||!std::isfinite(xd))bad[g*4]=true;
        else sum[g*4]+=float(d)*(wd*xd);
    }
    for(unsigned s=16;s;s/=2)for(unsigned l=0;l<s;l++){sum[l]+=sum[l+s];bad[l]=bad[l]||bad[l+s];}
    return bad[0]||!std::isfinite(sum[0])?std::numeric_limits<float>::quiet_NaN():sum[0];
}
static void shape(unsigned nb,unsigned rows){
    std::size_t xb=34u*nb,wb=rows*xb;
    std::vector<uint8_t> w(wb),x(xb);
    std::vector<float> out(rows);
    Q8Q8Plan p{};
    need(q8q8_plan(nb,rows,wb,xb,rows*4u,(uintptr_t)w.data(),(uintptr_t)x.data(),(uintptr_t)out.data(),p));
    need(p.grid_x==(rows+3)/4&&p.shared_bytes==((17*nb+1)&~1u)*2+4*nb);
    fill(x.data(),nb,213);float maxerr=0;
    for(unsigned row=0;row<rows;row++){
        auto *wr=w.data()+row*xb;fill(wr,nb,row+71);
        double ref=scalar(wr,x.data(),nb);float got=grouped(wr,x.data(),nb);
        float err=(float)std::abs(ref-got);maxerr=std::max(maxerr,err);
        need(std::isfinite(got)&&err<=1e-3+1e-4*std::abs(ref));out[row]=got;
    }
    // Invalid actual scale, not just padding: explicit NaN, no silent zero.
    w[0]=0;w[1]=0x7c;
    need(!std::isfinite(grouped(w.data(),x.data(),nb))&&!std::isfinite(scalar(w.data(),x.data(),nb)));
    if(rows>1)need(std::isfinite(grouped(w.data()+xb,x.data(),nb)));
    x[0]=0; x[1]=0x7e;
    need(!std::isfinite(grouped(w.data(),x.data(),nb)));
    if(rows>1)need(!std::isfinite(grouped(w.data()+xb,x.data(),nb)));
    std::cout<<"shape nb="<<nb<<" rows="<<rows<<" max_abs="<<maxerr<<"\n";
}
int main(){
    Q8Q8Plan p{1,2,3,4,5},saved=p;
    need(!q8q8_plan(0,4,0,0,16,2,2,4,p));
    need(!q8q8_plan(257,4,0,0,16,2,2,4,p));
    need(!q8q8_plan(1,262145,0,34,16,2,2,4,p));
    need(!q8q8_plan(1,4,135,34,16,2,2,4,p));
    need(!q8q8_plan(1,4,136,33,16,2,2,4,p));
    need(!q8q8_plan(1,4,136,34,15,2,2,4,p));
    need(!q8q8_plan(1,4,136,34,16,3,2,4,p));
    need(!q8q8_plan(1,4,136,34,16,2,3,4,p));
    need(!q8q8_plan(1,4,136,34,16,2,2,6,p));
    need(!q8q8_plan(1,4,136,34,16,0,2,4,p));
    need(p.weight_bytes==saved.weight_bytes&&p.activation_bytes==saved.activation_bytes&&p.output_bytes==saved.output_bytes&&p.shared_bytes==saved.shared_bytes&&p.grid_x==saved.grid_x);
    shape(1,1);shape(7,3);shape(9,5);shape(65,13);shape(256,260);shape(64,12288);
    std::cout<<"Q8Q8_GROUP4_CPU_PASS checks="<<checks<<"\n";
}
