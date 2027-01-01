#include "kat_gdn.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace layerlab::kat;

static size_t checks=0;
static void check(bool v, const char* msg) {
    ++checks;
    if(!v) { std::cerr<<"FAIL "<<msg<<"\n"; std::exit(1); }
}
static void close(float actual,double expected,const char* msg) {
    check(std::abs(double(actual)-expected)<=4.e-5*(1+std::abs(expected)),msg);
}
static double sig(double x) { return 1/(1+std::exp(-x)); }
static double swish(double x) { return x*sig(x); }
struct Oracle {
    Shape s;
    Weights w;
    std::vector<std::vector<float>> seen; // chronological projection history
    // Conventional mathematical S[key][value], NOT the reference's transpose.
    std::vector<double> logical;
    Oracle(Shape shape,Weights weights):s(shape),w(std::move(weights)),
        logical(s.matrix_elements(),0){}
    std::vector<double> step(const Projection& input) {
        seen.push_back(input.qkv);
        const auto d=s.dim,kdim=s.kdim(),vdim=s.vdim();
        std::vector<double> conved(s.channels(),0),out(vdim,0);
        for(size_t c=0;c<s.channels();++c) {
            double accum=0;
            for(size_t tap=0;tap<s.kernel;++tap) {
                const size_t from_latest=s.kernel-1-tap;
                if(from_latest<seen.size())
                    accum+=double(w.conv[c*s.kernel+tap])*seen[seen.size()-1-from_latest][c];
            }
            conved[c]=swish(accum);
        }
        for(size_t qk=0;qk<2*s.key_heads;++qk) {
            double sq=s.eps;
            for(size_t i=0;i<d;++i) sq+=std::pow(conved[qk*d+i],2);
            for(size_t i=0;i<d;++i) conved[qk*d+i]/=std::sqrt(sq);
        }
        for(size_t h=0;h<s.value_heads;++h) {
            const size_t g=h%s.key_heads;
            const double rate=std::exp(double(w.negative_a[h])*
                            std::log1p(std::exp(double(input.alpha[h])+w.dt_bias[h])));
            const double b=sig(input.beta[h]);
            for(size_t i=0;i<d;++i) for(size_t j=0;j<d;++j)
                logical[(h*d+i)*d+j]*=rate;
            std::vector<double> residual(d,0);
            for(size_t j=0;j<d;++j) {
                double estimated=0;
                for(size_t i=0;i<d;++i)
                    estimated+=conved[kdim+g*d+i]*logical[(h*d+i)*d+j];
                residual[j]=(conved[2*kdim+h*d+j]-estimated)*b;
            }
            for(size_t i=0;i<d;++i) for(size_t j=0;j<d;++j)
                logical[(h*d+i)*d+j]+=conved[kdim+g*d+i]*residual[j];
            double sum=0;
            for(size_t j=0;j<d;++j) {
                for(size_t i=0;i<d;++i)
                    out[h*d+j]+=conved[g*d+i]*logical[(h*d+i)*d+j]/std::sqrt(double(d));
                sum+=out[h*d+j]*out[h*d+j];
            }
            for(size_t j=0;j<d;++j)
                out[h*d+j]=out[h*d+j]*w.norm[j]*swish(input.z[h*d+j])/
                            std::sqrt(sum/d+s.eps);
        }
        return out;
    }
    void test_state(const GdnSequence& seq) {
        size_t d=s.dim;
        for(size_t h=0;h<s.value_heads;++h)
            for(size_t i=0;i<d;++i) for(size_t j=0;j<d;++j)
                close(seq.matrix()[(h*d+j)*d+i],logical[(h*d+i)*d+j],"transposed state");
        for(size_t c=0;c<s.channels();++c) for(size_t j=0;j<s.kernel-1;++j) {
            const size_t back=s.kernel-1-j;
            const float expected=back<=seen.size()?seen[seen.size()-back][c]:0;
            check(seq.history()[c*(s.kernel-1)+j]==expected,"chronological convolution history");
        }
    }
};
static unsigned rng=0x784bacda;
static float rnd() {
    rng=rng*1664525u+1013904223u;
    return (float((rng>>16)&65535u)/32768)-1;
}
static Weights weights(Shape s) {
    Weights w;
    w.conv.resize(s.channels()*s.kernel);
    w.dt_bias.resize(s.value_heads);
    w.negative_a.resize(s.value_heads);
    w.norm.resize(s.dim);
    for(float& f:w.conv)f=rnd()*0.6f;
    for(float& f:w.dt_bias)f=rnd();
    for(float& f:w.negative_a)f=-(rnd()+1)*0.7f;
    for(float& f:w.norm)f=0.8f+rnd()*0.3f;
    return w;
}
static Projection projected(Shape s) {
    Projection p;
    p.qkv.resize(s.channels()); p.z.resize(s.vdim());
    p.alpha.resize(s.value_heads);p.beta.resize(s.value_heads);
    for(auto* vec:{&p.qkv,&p.z,&p.alpha,&p.beta})for(float& f:*vec)f=2*rnd();
    return p;
}
static void same(const GdnSequence& a,const GdnSequence& b) {
    check(a.tokens()==b.tokens()&&a.history()==b.history()&&a.matrix()==b.matrix(),"exact cache equivalence");
}
static void oracle_case(Shape s,size_t count) {
    check(s.valid(),"profile shape");
    auto w=weights(s);
    GdnSequence seq(s,w),batch(s,w),split(s,w),other(s,w);
    Oracle oracle(s,w);
    std::vector<Projection> inputs;
    std::vector<std::vector<float>> sequential,batched,tail;
    for(size_t t=0;t<count;++t) {
        inputs.push_back(projected(s));
        std::vector<float> out;
        check(seq.append(inputs.back(),out)==Result::ok,"append accepted");
        auto expected=oracle.step(inputs.back());
        for(size_t i=0;i<out.size();++i)close(out[i],expected[i],"independent double graph");
        oracle.test_state(seq);
        sequential.push_back(out);
    }
    check(other.tokens()==0&&std::all_of(other.matrix().begin(),other.matrix().end(),
        [](float f){return f==0;}),"independent sequence untouched");
    check(batch.prefill(inputs,batched)==Result::ok&&batched==sequential,"whole prefill equals decode");
    same(seq,batch);
    const size_t midpoint=count/2;
    check(split.prefill({inputs.begin(),inputs.begin()+midpoint},tail)==Result::ok,"prefix prefill");
    check(tail==std::vector<std::vector<float>>(sequential.begin(),sequential.begin()+midpoint),"prefix outputs");
    for(size_t i=midpoint;i<count;++i) {
        std::vector<float> out;
        check(split.append(inputs[i],out)==Result::ok&&out==sequential[i],"prefill to decode boundary");
    }
    same(seq,split);
    seq.reset();same(seq,other);
    check(seq.prefill(inputs,batched)==Result::ok&&batched==sequential,"reset and exact replay");
    same(seq,batch);
}
static void analytic_group() {
    // 2 distinct key/query directions repeated into four value heads.
    // Head 0/2 uses basis x; 1/3 uses y. All value vectors differ; this
    // independently witnesses modulo mapping and state matrix orientation.
    Shape s{2,2,4,1,8,1.e-5f};
    Weights w{{},std::vector<float>(4,0),std::vector<float>(4,0),{1,1}};
    w.conv.assign(s.channels(),1);
    Projection p;
    p.qkv={1,0,0,1,1,0,0,1,1,2,3,4,5,6,7,8};
    p.z.assign(8,1);p.alpha.assign(4,0);p.beta.assign(4,0);
    GdnSequence seq(s,w);
    std::vector<float> x;
    check(seq.append(p,x)==Result::ok,"analytic group");
    const double norm=swish(1)/std::sqrt(swish(1)*swish(1)+s.eps);
    for(size_t h=0;h<4;++h) for(size_t j=0;j<2;++j) for(size_t i=0;i<2;++i) {
        const double expected=i==h%2?0.5*swish(2*h+j+1)*norm:0;
        close(seq.matrix()[(h*2+j)*2+i],expected,"explicit modulo/state coordinate");
    }
}
static void negatives() {
    Shape s{2,2,4,4,3,1.e-5f};
    auto w=weights(s);
    GdnSequence seq(s,w);
    auto p=projected(s);
    std::vector<float> out{777};
    check(seq.append(p,out)==Result::ok,"seed negative controls");
    const auto snapshot=seq;
    const auto old_out=out;
    const auto refused=[&](Projection q,Result expected){
        check(seq.append(q,out)==expected,"expected refusal");
        same(seq,snapshot);check(out==old_out,"refusal output unchanged");
    };
    auto q=p;q.qkv.pop_back();refused(q,Result::bad_shape);
    q=p;q.z.push_back(0);refused(q,Result::bad_shape);
    q=p;q.alpha[0]=std::numeric_limits<float>::quiet_NaN();refused(q,Result::nonfinite);
    q=p;q.beta[0]=std::numeric_limits<float>::infinity();refused(q,Result::nonfinite);
    q=p;q.qkv[1]=std::numeric_limits<float>::infinity();refused(q,Result::nonfinite);
    q=p;q.z[1]=std::numeric_limits<float>::quiet_NaN();refused(q,Result::nonfinite);
    q=p;q.qkv[0]=std::numeric_limits<float>::max();refused(q,Result::nonfinite);
    std::vector<std::vector<float>> outputs{{123}};
    q=p;q.qkv.pop_back();
    check(seq.prefill({p,q},outputs)==Result::bad_shape,"bad second token rolls first back");
    same(seq,snapshot);check(outputs==std::vector<std::vector<float>>{{123}},"batch output unchanged");
    check(seq.prefill({},outputs)==Result::bad_shape,"empty batch");
    check(seq.prefill({p,p,p},outputs)==Result::context_full,"batch context refusal");
    same(seq,snapshot);
    check(seq.prefill({p,p},outputs)==Result::ok&&seq.tokens()==3,"batch exact context");
    const auto full=seq;
    check(seq.append(p,out)==Result::context_full,"one beyond context");
    same(seq,full);
    auto constructor_refusal=[](Shape a,Weights b){
        bool failed=false;
        try { GdnSequence x(a,std::move(b)); (void)x; }
        catch(const std::invalid_argument&) {failed=true;}
        check(failed,"constructor refusal");
    };
    auto bad=s;bad.value_heads=3;constructor_refusal(bad,w);
    bad=s;bad.dim=0;constructor_refusal(bad,w);
    bad=s;bad.dim=std::numeric_limits<size_t>::max();constructor_refusal(bad,w);
    bad=s;bad.kernel=5;constructor_refusal(bad,w);
    bad=s;bad.context=262145;constructor_refusal(bad,w);
    bad=s;bad.eps=0;constructor_refusal(bad,w);
    auto bad_w=w;bad_w.negative_a[0]=1;constructor_refusal(s,bad_w);
    bad_w=w;bad_w.conv.pop_back();constructor_refusal(s,bad_w);
    bad_w=w;bad_w.norm[0]=std::numeric_limits<float>::infinity();constructor_refusal(s,bad_w);

    // Late numeric failure: valid state and projected values but overflowing
    // gated normalization. This must not commit even the convolution window.
    Shape z{2,1,1,2,2,1.e-5f};
    auto wz=weights(z);wz.conv.assign(z.channels()*z.kernel,1);
    wz.norm={std::numeric_limits<float>::max(),std::numeric_limits<float>::max()};
    GdnSequence extreme(z,wz); auto before=extreme;
    auto pz=projected(z);pz.qkv.assign(z.channels(),1);pz.z.assign(z.vdim(),100);
    std::vector<float> sentinel{42};
    check(extreme.append(pz,sentinel)==Result::nonfinite,"late norm refusal");
    same(extreme,before);check(sentinel==std::vector<float>{42},"late output untouched");
}
int main(){
    analytic_group();
    oracle_case({3,2,4,4,12,1.e-5f},8);
    oracle_case({4,1,3,1,5,1.e-4f},3);
    const auto actual=kat_shape(1.e-5f,4096); // synthetic epsilon, actual dimensions
    check(actual.kdim()==2048&&actual.vdim()==4096&&actual.channels()==8192,"KAT dimensions");
    check((actual.history_elements()+actual.matrix_elements())*sizeof(float)==2195456,"KAT recurrent bytes");
    oracle_case(actual,2);
    negatives();
    std::cout<<"PASS "<<checks<<" KAT GDN CPU reference assertions\n";
}
