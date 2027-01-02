// CPU-only synthetic GGML ownership witness. No model or accelerator.
// Uses ordinary public GGML CPU buffer/tensor APIs; no runtime mutation outside
// these deliberately allocated 64 bytes. Never enables any resident GPU path.
#include "ggml.h"
#include "ggml-backend.h"
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>
#include <type_traits>

static int passes=0, failures=0;
static void check(bool v,const char* msg) {
    std::printf("%s %s\n",v?"PASS":"FAIL",msg);
    v?++passes:++failures;
}
using Bytes=std::array<uint8_t,16>;
static int64_t dot(const Bytes& b,const Bytes& x) {
    int64_t r=0;
    for(size_t i=0;i<b.size();++i) r+=int64_t(b[i])*x[i];
    return r;
}
// Reference private copy, not a GGML tensor and deliberately no pointer or
// mutable alias exported. Its consumers must use these canonical bytes.
// Trusted in-process reference only: no claim of hostile-code isolation.
class SealedBank final {
    const Bytes weights_;
public:
    explicit SealedBank(const Bytes& w):weights_(w){}
    int64_t cpu_dot(const Bytes& x) const { return dot(weights_,x); }
    bool exact_source(const Bytes& x) const { return weights_==x; }
};
struct Ticket {
    uint64_t epoch=0;
    std::shared_ptr<const SealedBank> owner;
};
class Slot {
    uint64_t epoch_=0;
    std::shared_ptr<const SealedBank> owner_;
public:
    void admit(const Bytes& source) {
        ++epoch_;
        owner_=std::make_shared<const SealedBank>(source);
    }
    void retire() { ++epoch_; owner_.reset(); }
    Ticket issue() const { return {epoch_,owner_}; }
    bool accept(const Ticket& t,const Bytes& live,const Bytes& x,int64_t candidate) const {
        // A private copy alone does not establish the live CPU graph uses it.
        // Until the actual graph uses canonical sealed backing, exact live
        // bytes must still match; the independent owner dot is required too.
        return owner_ && t.owner==owner_ && t.epoch==epoch_ &&
            owner_->exact_source(live) && owner_->cpu_dot(x)==candidate;
    }
};
int main() {
    alignas(64) std::array<uint8_t,64> storage{};
    auto* ctx=ggml_init({4*ggml_tensor_overhead()+4096,nullptr,true});
    if(!ctx) return 2;
    auto* w=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,16);
    auto* buffer=ggml_backend_cpu_buffer_from_ptr(storage.data(),storage.size());
    if(!w||!buffer){ggml_free(ctx);return 2;}
    ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if(ggml_backend_tensor_alloc(buffer,w,storage.data())!=GGML_STATUS_SUCCESS)return 2;
    auto wb=w->buffer;auto address=w->data;
    check(ggml_backend_buffer_get_usage(buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS,"ordinary weight usage tag");
    Bytes initial{},activation{};
    for(size_t i=0;i<initial.size();++i){initial[i]=uint8_t(i+1);activation[i]=uint8_t(2*i+1);}
    ggml_backend_tensor_set(w,initial.data(),0,initial.size());
    Bytes read{};ggml_backend_tensor_get(w,read.data(),0,read.size());
    check(read==initial,"ordinary CPU synthetic weights exact");
    Slot slot;slot.admit(read);auto ticket=slot.issue();
    const auto initial_dot=dot(initial,activation);
    check(slot.accept(ticket,read,activation,initial_dot),"private sealed owner and independent CPU dot agree");
    auto* v=ggml_view_1d(ctx,w,4,4);
    if(!v||ggml_backend_view_init(v)!=GGML_STATUS_SUCCESS)return 2;
    check(v->view_src==w && v->data==storage.data()+4,"native view aliases same CPU storage");
    const std::array<uint8_t,4> changed{{51,52,53,54}};
    ggml_backend_tensor_set(v,changed.data(),0,changed.size());
    ggml_backend_tensor_get(w,read.data(),0,read.size());
    check(std::equal(changed.begin(),changed.end(),read.begin()+4),"ordinary view write visible to parent despite weights tag");
    check(w->data==address && w->buffer==wb && ggml_backend_buffer_get_usage(buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS,"identity and weight tag unchanged through write");
    check(ticket.owner->cpu_dot(activation)==initial_dot && dot(read,activation)!=initial_dot,"private copy remains separate; live authoritative CPU result changed");
    check(!slot.accept(ticket,read,activation,initial_dot),"live-source mismatch refused even with sealed copy");
    slot.admit(read);auto new_ticket=slot.issue();
    check(!slot.accept(ticket,read,activation,dot(read,activation)),"new owner rejects old ticket");
    check(slot.accept(new_ticket,read,activation,dot(read,activation)),"fresh exact source and independent dot accepted");
    check(!slot.accept(new_ticket,read,activation,dot(read,activation)+1),"wrong result rejected");
    slot.admit(read);auto same_bytes=slot.issue();
    check(!slot.accept(new_ticket,read,activation,dot(read,activation)) && slot.accept(same_bytes,read,activation,dot(read,activation)),"equal replacement bytes do not preserve lease");
    slot.retire();
    check(!slot.accept(same_bytes,read,activation,dot(read,activation)) && same_bytes.owner->cpu_dot(activation)==dot(read,activation),"retirement revokes publish; ticket keeps private bytes alive");
    ggml_backend_buffer_free(buffer);
    // The from_ptr buffer did not own storage; never use freed buffer/tensor.
    check(std::equal(read.begin(),read.end(),storage.begin()),"non-owning CPU buffer release leaves synthetic owner storage intact");
    ggml_free(ctx);
    std::printf("RESULT %d/%d\n",passes,passes+failures);
    return failures?1:0;
}

