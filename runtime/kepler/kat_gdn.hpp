// Standalone qwen35moe (KAT) post-projection recurrent attention reference.
// No GGUF loader, CUDA calls, device state, MTP or speculative replay.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace layerlab::kat {

struct Shape {
    std::size_t dim, key_heads, value_heads, kernel, context;
    float eps;
    bool valid() const {
        // Bounded reference profile, including the observed KAT dimensions.
        return dim >= 1 && dim <= 128 && key_heads >= 1 && key_heads <= 32
            && value_heads >= key_heads && value_heads <= 32 && value_heads % key_heads == 0
            && kernel >= 1 && kernel <= 4 && context >= 1 && context <= 262144
            && std::isfinite(eps) && eps > 0;
    }
    std::size_t kdim() const { return dim*key_heads; }
    std::size_t vdim() const { return dim*value_heads; }
    std::size_t channels() const { return 2*kdim()+vdim(); }
    std::size_t history_elements() const { return channels()*(kernel-1); }
    std::size_t matrix_elements() const { return value_heads*dim*dim; }
};

// Actual header-derived dimensions. Epsilon must come from the authenticated
// model's attention.layer_norm_rms_epsilon, not an invented constant.
inline Shape kat_shape(float eps, std::size_t context) {
    return {128,16,32,4,context,eps};
}
inline bool all_finite(const std::vector<float>& x) {
    return std::all_of(x.begin(),x.end(),[](float f){return std::isfinite(f);});
}
inline float sigmoid(float x) {
    if(x >= 0) return 1.0f/(1.0f+std::exp(-x));
    const float e=std::exp(x);
    return e/(1.0f+e);
}
inline float silu(float x) { return x*sigmoid(x); }
inline float softplus(float x) {
    return std::max(x,0.0f)+std::log1p(std::exp(-std::abs(x)));
}

struct Weights {
    // Convolution [channel, oldest->newest tap], dt bias, transformed negative
    // A (GGUF ssm_a as consumed by qwen35moe), shared per-head RMS weights.
    std::vector<float> conv, dt_bias, negative_a, norm;
};
struct Projection {
    // One token: Q | K | V before depthwise causal convolution, then
    // independent z/gate, alpha and beta dense projections.
    std::vector<float> qkv, z, alpha, beta;
};
enum class Result { ok, bad_shape, nonfinite, context_full };

class GdnSequence {
public:
    GdnSequence(Shape shape, Weights weights): s_(shape), w_(std::move(weights)) {
        if(!s_.valid() || w_.conv.size()!=s_.channels()*s_.kernel
            || w_.dt_bias.size()!=s_.value_heads || w_.negative_a.size()!=s_.value_heads
            || w_.norm.size()!=s_.dim || !all_finite(w_.conv) || !all_finite(w_.dt_bias)
            || !all_finite(w_.negative_a) || !all_finite(w_.norm)
            || std::any_of(w_.negative_a.begin(),w_.negative_a.end(),[](float x){return x>0;}))
            throw std::invalid_argument("invalid GDN shape or transformed weights");
        reset();
    }
    const Shape& shape() const { return s_; }
    std::size_t tokens() const { return tokens_; }
    // History is channel-major with oldest retained sample first. State is
    // [value head, value coordinate j, key coordinate i], matching the
    // contiguous transposed GGML representation. No other sequence shares it.
    const std::vector<float>& history() const { return history_; }
    const std::vector<float>& matrix() const { return matrix_; }
    void reset() {
        history_.assign(s_.history_elements(),0.0f);
        matrix_.assign(s_.matrix_elements(),0.0f);
        tokens_=0;
    }
    Result append(const Projection& in, std::vector<float>& out) {
        if(in.qkv.size()!=s_.channels() || in.z.size()!=s_.vdim()
            || in.alpha.size()!=s_.value_heads || in.beta.size()!=s_.value_heads)
            return Result::bad_shape;
        if(tokens_>=s_.context) return Result::context_full;
        if(!all_finite(in.qkv)||!all_finite(in.z)||!all_finite(in.alpha)||!all_finite(in.beta))
            return Result::nonfinite;
        // Candidate-only temporaries. A malformed input, overflow or failure
        // leaves both cache and the caller's previous output untouched.
        auto next_history=history_;
        auto next_matrix=matrix_;
        std::vector<float> mixed(s_.channels()), result(s_.vdim());
        const auto d=s_.dim, history_len=s_.kernel-1, kdim=s_.kdim();
        for(std::size_t c=0;c<s_.channels();++c) {
            float sum=0;
            for(std::size_t t=0;t<history_len;++t) {
                sum+=w_.conv[c*s_.kernel+t]*history_[c*history_len+t];
                if(!std::isfinite(sum)) return Result::nonfinite;
                next_history[c*history_len+t]=(t+1<history_len)
                    ? history_[c*history_len+t+1] : in.qkv[c];
            }
            sum+=w_.conv[c*s_.kernel+history_len]*in.qkv[c];
            if(!std::isfinite(sum)) return Result::nonfinite;
            mixed[c]=silu(sum);
            if(!std::isfinite(mixed[c])) return Result::nonfinite;
        }
        // L2 normalization with eps inside sqrt, equal mathematically to the
        // pinned graph's RMSNorm(eps/d)/sqrt(d); use FP32 and refuse overflow.
        for(std::size_t offset=0;offset<2*kdim;offset+=d) {
            float norm2=0;
            for(std::size_t i=0;i<d;++i) norm2+=mixed[offset+i]*mixed[offset+i];
            const float den=norm2+s_.eps;
            if(!std::isfinite(den)||!(den>0)) return Result::nonfinite;
            const float inv=1.0f/std::sqrt(den);
            for(std::size_t i=0;i<d;++i) mixed[offset+i]*=inv;
        }
        const float query_scale=1.0f/std::sqrt(float(d));
        for(std::size_t h=0;h<s_.value_heads;++h) {
            // qwen35moe GDN repeats key/query groups by modulo, NOT by
            // grouped-query softmax's contiguous head quotient.
            const std::size_t kh=h%s_.key_heads;
            const float* q=mixed.data()+kh*d;
            const float* k=mixed.data()+kdim+kh*d;
            const float* v=mixed.data()+2*kdim+h*d;
            const float biased=in.alpha[h]+w_.dt_bias[h];
            if(!std::isfinite(biased)) return Result::nonfinite;
            const float g=w_.negative_a[h]*softplus(biased);
            if(!std::isfinite(g)) return Result::nonfinite;
            const float decay=std::exp(g), beta=sigmoid(in.beta[h]);
            float norm2=0;
            for(std::size_t j=0;j<d;++j) {
                float* row=next_matrix.data()+(h*d+j)*d;
                float prediction=0;
                for(std::size_t i=0;i<d;++i) {
                    row[i]*=decay;
                    prediction+=row[i]*k[i];
                }
                if(!std::isfinite(prediction)) return Result::nonfinite;
                const float correction=(v[j]-prediction)*beta;
                if(!std::isfinite(correction)) return Result::nonfinite;
                float response=0;
                for(std::size_t i=0;i<d;++i) {
                    row[i]+=k[i]*correction;
                    if(!std::isfinite(row[i])) return Result::nonfinite;
                    response+=row[i]*q[i];
                }
                const float y=response*query_scale;
                if(!std::isfinite(y)) return Result::nonfinite;
                result[h*d+j]=y;
                norm2+=y*y;
            }
            const float den=norm2/float(d)+s_.eps;
            if(!std::isfinite(den)||!(den>0)) return Result::nonfinite;
            const float rms_inv=1.0f/std::sqrt(den);
            for(std::size_t j=0;j<d;++j) {
                float& y=result[h*d+j];
                y=y*rms_inv*w_.norm[j]*silu(in.z[h*d+j]);
                if(!std::isfinite(y)) return Result::nonfinite;
            }
        }
        history_.swap(next_history);
        matrix_.swap(next_matrix);
        out.swap(result);
        ++tokens_;
        return Result::ok;
    }
    // Sequential reference for prefill; no separate approximate recurrence.
    // Refuses empty or over-context input, and is atomic over whole batch.
    Result prefill(const std::vector<Projection>& inputs,
                   std::vector<std::vector<float>>& outputs) {
        if(inputs.empty()) return Result::bad_shape;
        if(inputs.size()>s_.context-tokens_) return Result::context_full;
        GdnSequence candidate=*this;
        std::vector<std::vector<float>> next;
        next.reserve(inputs.size());
        for(const auto& input:inputs) {
            std::vector<float> out;
            const auto r=candidate.append(input,out);
            if(r!=Result::ok) return r;
            next.push_back(std::move(out));
        }
        history_.swap(candidate.history_);
        matrix_.swap(candidate.matrix_);
        tokens_=candidate.tokens_;
        outputs.swap(next);
        return Result::ok;
    }
private:
    Shape s_;
    Weights w_;
    std::size_t tokens_=0;
    std::vector<float> history_,matrix_;
};
} // namespace layerlab::kat
