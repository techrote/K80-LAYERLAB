// Standalone scalar reference, not ggml dispatch or a pretrained model.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
namespace lab {
using Bytes=std::vector<uint8_t>; using Vec=std::vector<float>;
enum class Type { F32,F16,Q40,Q41,Q50,Q51,Q80,Q4K,Q5K,Q6K };
struct Layout { size_t n,b; };
Layout layout(Type t) {
    switch(t) {
    case Type::F32:return {1,4}; case Type::F16:return {1,2};
    case Type::Q40:return {32,18}; case Type::Q41:return {32,20};
    case Type::Q50:return {32,22}; case Type::Q51:return {32,24};
    case Type::Q80:return {32,34}; case Type::Q4K:return {256,144};
    case Type::Q5K:return {256,176}; case Type::Q6K:return {256,210};
    } throw std::invalid_argument("unsupported dtype");
}
void require(bool ok,const char* msg){if(!ok)throw std::invalid_argument(msg);}
uint32_t le(const uint8_t* p,size_t n){uint32_t x=0;for(size_t i=0;i<n;++i)x|=uint32_t(p[i])<<(8*i);return x;}
float half(const uint8_t* p){unsigned h=le(p,2),e=(h>>10)&31,m=h&1023;require(e!=31,"nonfinite half");float x=e?std::ldexp(float(1024+m),int(e)-25):std::ldexp(float(m),-24);return h&32768?-x:x;}
int signed8(uint8_t x){return x<128?int(x):int(x)-256;}
float finite(float x){require(std::isfinite(x),"nonfinite arithmetic");return x;}
float element(Type t,const uint8_t* p,size_t i){
    if(t==Type::F32){static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559);uint32_t u=le(p,4);float f;std::memcpy(&f,&u,4);return finite(f);}
    if(t==Type::F16)return half(p);
    if(t==Type::Q6K){size_t h=i/128,j=i%128,q=j/32,k=j%32;int lo=(p[64*h+32*(q%2)+k]>>(4*(q/2)))&15;int hi=(p[128+32*h+k]>>(2*q))&3;return half(p+208)*signed8(p[192+i/16])*(lo+16*hi-32);}
    float d=half(p);
    if(t==Type::Q80)return d*signed8(p[2+i]);
    if(t==Type::Q4K||t==Type::Q5K){size_t g=i/32,k=i%32;const auto* s=p+4;int sc=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);int m=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);size_t off=t==Type::Q5K?48:16;int q=(p[off+32*(g/2)+k]>>(4*(g%2)))&15;if(t==Type::Q5K)q+=16*((p[16+k]>>g)&1);return d*sc*q-half(p+2)*m;}
    bool affine=t==Type::Q41||t==Type::Q51, five=t==Type::Q50||t==Type::Q51;
    size_t head=affine?4:2,off=head+(five?4:0);int q=(p[off+i%16]>>(4*(i/16)))&15;
    if(five)q+=16*((p[head+i/8]>>(i%8))&1);
    return d*(q-(affine?0:(five?16:8)))+(affine?half(p+2):0);
}
size_t rowbytes(Type t,size_t n){auto l=layout(t);require(n>0&&n%l.n==0,"invalid block alignment");require(n/l.n<=SIZE_MAX/l.b,"row overflow");return n/l.n*l.b;}
float dot(Type t,const uint8_t* p,size_t bytes,const Vec& x){auto l=layout(t);require(p&&bytes==rowbytes(t,x.size()),"bad row byte count");float z=0;for(size_t i=0;i<x.size();++i)z=finite(z+element(t,p+i/l.n*l.b,i%l.n)*finite(x[i]));return z;}
Vec matvec(Type t,const Bytes& w,size_t rows,const Vec& x){size_t b=rowbytes(t,x.size());require(rows>0&&rows<=SIZE_MAX/b&&w.size()==rows*b,"bad matrix extent");Vec y;for(size_t r=0;r<rows;++r)y.push_back(dot(t,w.data()+r*b,b,x));return y;}
Vec rms(Vec x,float eps){require(!x.empty()&&eps>0&&std::isfinite(eps),"bad norm shape");double s=0;for(float v:x)s+=double(finite(v))*v;double d=std::sqrt(s/x.size()+eps);for(float& v:x)v=finite(float(v/d));return x;}
Vec rope(Vec x,float theta){require(x.size()%2==0,"bad rotary shape");for(size_t i=0;i<x.size();i+=2){float a=x[i],b=x[i+1];x[i]=finite(a*std::cos(theta)-b*std::sin(theta));x[i+1]=finite(a*std::sin(theta)+b*std::cos(theta));}return x;}
Vec softmax(Vec x){require(!x.empty(),"empty softmax");for(float v:x)finite(v);float m=*std::max_element(x.begin(),x.end());double s=0;for(float& v:x){v=std::exp(v-m);s+=v;}for(float& v:x)v=float(v/s);return x;}
Vec attention(const Vec& q,const std::vector<Vec>& k,const std::vector<Vec>& v){require(!q.empty()&&!k.empty()&&k.size()==v.size(),"bad attention shape");Vec a;for(const auto& key:k){require(key.size()==q.size(),"bad key width");float z=0;for(size_t j=0;j<q.size();++j)z=finite(z+finite(q[j])*finite(key[j]));a.push_back(z/std::sqrt(float(q.size())));}a=softmax(a);Vec y(q.size());for(size_t i=0;i<v.size();++i){require(v[i].size()==y.size(),"bad value width");for(size_t j=0;j<y.size();++j)y[j]=finite(y[j]+a[i]*finite(v[i][j]));}return y;}
Vec moe(const Vec& x,Vec logits,const std::vector<Bytes>& experts,const Bytes& shared,size_t rows,size_t top){require(logits.size()==experts.size()&&top>0&&top<=experts.size(),"bad route");for(float z:logits)finite(z);std::vector<size_t> ids(logits.size());for(size_t i=0;i<ids.size();++i)ids[i]=i;std::stable_sort(ids.begin(),ids.end(),[&](size_t a,size_t b){return logits[a]>logits[b];});Vec scores;for(size_t i=0;i<top;++i)scores.push_back(logits[ids[i]]);scores=softmax(scores);Vec y=matvec(Type::Q40,shared,rows,x);for(size_t i=0;i<top;++i){auto z=matvec(Type::Q40,experts[ids[i]],rows,x);for(size_t j=0;j<rows;++j)y[j]=finite(y[j]+scores[i]*z[j]);}return y;}
}
using namespace lab;
static size_t checks=0;
void equal(float a,float b,float tol=0){++checks;if(!std::isfinite(a)||std::fabs(a-b)>tol)throw std::runtime_error("mismatch "+std::to_string(a)+" vs "+std::to_string(b));}
void put16(Bytes& p,size_t i,unsigned x){p.at(i)=x&255;p.at(i+1)=x>>8;}
Bytes uniform(int q,size_t rows){Bytes p(18*rows);for(size_t r=0;r<rows;++r){put16(p,18*r,0x3c00);std::fill(p.begin()+18*r+2,p.begin()+18*r+18,uint8_t(q|q<<4));}return p;}
void quant(){
    for(auto t:{Type::Q40,Type::Q41,Type::Q50,Type::Q51,Type::Q80}){
        auto l=layout(t);Bytes p(l.b+1);bool af=t==Type::Q41||t==Type::Q51,fi=t==Type::Q50||t==Type::Q51;size_t h=af?4:2;put16(p,1,0x3800);if(af)put16(p,3,0xbc00);Vec expected(32);for(unsigned i=0;i<32;++i){unsigned q=(i*13+7)%(fi?32:16);if(t==Type::Q80){p[3+i]=uint8_t(i-16);expected[i]=(int(i)-16)*0.5f;}else{p[1+h+(fi?4:0)+i%16]|=(q&15)<<(4*(i/16));if(fi)p[1+h+i/8]|=(q>>4)<<(i%8);expected[i]=0.5f*(int(q)-(af?0:(fi?16:8)))-(af?1:0);}}
        float sum=0;Vec x(32);for(size_t i=0;i<32;++i){equal(element(t,p.data()+1,i),expected[i]);x[i]=float(int(i%7)-3);sum+=x[i]*expected[i];}equal(dot(t,p.data()+1,l.b,x),sum);
    }
    for(auto t:{Type::Q4K,Type::Q5K}){Bytes p(layout(t).b);put16(p,0,0x3800);put16(p,2,0x3400);unsigned off=t==Type::Q5K?48:16;for(unsigned g=0;g<8;++g){unsigned sc=7+7*g,m=3+8*g;if(g<4){p[4+g]|=sc&63;p[8+g]|=m&63;}else{p[4+g-4]|=(sc>>4)<<6;p[4+g]|=(m>>4)<<6;p[4+g+4]=(sc&15)|((m&15)<<4);}for(unsigned j=0;j<32;++j){unsigned q=(g*3+j*5)%(t==Type::Q5K?32:16);p[off+32*(g/2)+j]|=(q&15)<<(4*(g%2));if(t==Type::Q5K)p[16+j]|=(q>>4)<<g;}}
        float sum=0;Vec x(256);for(unsigned i=0;i<256;++i){unsigned g=i/32,j=i%32,q=(g*3+j*5)%(t==Type::Q5K?32:16);float v=0.5f*(7+7*g)*q-0.25f*(3+8*g);equal(element(t,p.data(),i),v);x[i]=float(int(i%5)-2);sum+=x[i]*v;}equal(dot(t,p.data(),p.size(),x),sum);}
    Bytes p(210);put16(p,208,0x3c00);for(unsigned i=0;i<16;++i)p[192+i]=uint8_t(int(i)-8);for(unsigned i=0;i<256;++i){unsigned h=i/128,q=i%128/32,k=i%32,v=(i*11+3)%64;p[64*h+32*(q%2)+k]|=(v&15)<<(4*(q/2));p[128+32*h+k]|=(v>>4)<<(2*q);}Vec x(256,1);float sum=0;for(unsigned i=0;i<256;++i){float v=(int(i/16)-8)*(int((i*11+3)%64)-32);equal(element(Type::Q6K,p.data(),i),v);sum+=v;}equal(dot(Type::Q6K,p.data(),p.size(),x),sum);
    Bytes h={1,0,0,128,0,60,0,192};equal(dot(Type::F16,h.data(),h.size(),{1,1,2,3}),-4+std::ldexp(1.0f,-24));Bytes f={0,0,128,63,0,0,0,192};equal(dot(Type::F32,f.data(),f.size(),{3,4}),-5);
    auto w=uniform(9,2);equal(matvec(Type::Q40,w,2,Vec(32,1))[1],32);
}
void graph(){Vec x(32,1);auto a=rms(x,1e-5f);equal(a[0],1/std::sqrt(1.00001f),1e-6f);auto r=rope({1,0},std::acos(-1.0f)/2);equal(r[0],0,1e-6f);equal(r[1],1,1e-6f);auto att=attention({0,0},{{1,0},{0,1}},{{2,4},{6,8}});equal(att[0],4);equal(att[1],6);auto y=moe(x,{1,1,0},{uniform(9,2),uniform(10,2),uniform(15,2)},uniform(7,2),2,2);equal(y[0],16);equal(y[1],16);auto z=moe(x,{1,1,0},{uniform(9,2),uniform(10,2),uniform(15,2)},uniform(7,2),2,1);equal(z[0],0);equal(z[1],0);Vec s=matvec(Type::Q40,uniform(9,32),32,x);for(float v:s)equal(v,32);auto logits=matvec(Type::Q40,uniform(9,3),3,s);for(float v:logits)equal(v,1024);}
template<class F>void rejects(F f){++checks;try{f();}catch(const std::invalid_argument&){return;}throw std::runtime_error("expected rejection");}
void negative(){Bytes p(18);put16(p,0,0x3c00);rejects([&]{dot(Type::Q40,p.data(),17,Vec(32,1));});rejects([&]{dot(Type::Q40,p.data(),18,Vec(31,1));});rejects([&]{matvec(Type::Q40,p,2,Vec(32));});rejects([&]{dot(Type::Q40,p.data(),18,Vec(32,std::numeric_limits<float>::infinity()));});rejects([&]{layout(static_cast<Type>(999));});rejects([&]{dot(Type::F32,nullptr,4,{1});});rejects([&]{rowbytes(Type::F32,SIZE_MAX);});rejects([&]{moe(Vec(32),{1},{p},p,1,0);});rejects([&]{attention({1},{{1}},{{1,2}});});rejects([&]{rms({},1);});put16(p,0,0x7c00);rejects([&]{dot(Type::Q40,p.data(),18,Vec(32));});}
int main(int argc,char** argv){try{require(argc==2,"select quant, graph or negative");std::string mode=argv[1];if(mode=="quant")quant();else if(mode=="graph")graph();else if(mode=="negative")negative();else throw std::invalid_argument("unknown test");std::cout<<mode<<" PASS checks="<<checks<<" scope=host_cpu_synthetic\n";return 0;}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}}
