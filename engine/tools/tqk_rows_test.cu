// Gyro-S production-kernel parity against a scalar CPU trellis and Walsh reference.
// Trellis state/hash and Hyb codebook: Agention llama.cpp 073bc9e68, MIT;
// see p100_tq_codebook.cuh and Strata src/kernels/cpu/tq_states.hpp, tq_cpu.cpp.
// Usage: tqk_rows_test MODEL.gguf. Requires two CUDA devices; no peer access.
#include "kernels.hpp"
#include "gyro.hpp"
#include "p100_tq_codebook.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace fnx;
namespace {
constexpr int DIM = 2560, WIDTH = 640;
static_assert(NCARD == 2 && N == DIM && FF == WIDTH, "Gyro test requires two-card Flash-Next build");
void ck(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
float hf(uint16_t bits) { __half h; std::memcpy(&h, &bits, 2); return __half2float(h); }
uint16_t fh(float x) { __half h = __float2half_rn(x); uint16_t bits; std::memcpy(&bits, &h, 2); return bits; }

template<class T> struct Dev {
    int card; T* p = nullptr; size_t n;
    Dev(int c, size_t count) : card(c), n(count) { ck(cudaSetDevice(c)); ck(cudaMalloc((void**)&p, n * sizeof(T))); }
    ~Dev() { cudaSetDevice(card); cudaFree(p); }
    Dev(const Dev&) = delete; Dev& operator=(const Dev&) = delete;
    void put(const T* src) { ck(cudaSetDevice(card)); ck(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get() const { std::vector<T> v(n); ck(cudaSetDevice(card)); ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
};
struct Check {
    std::string name; double maxabs = 0, maxrel = 0; size_t bad = 0, count = 0;
    explicit Check(std::string s) : name(std::move(s)) {}
    void add(float got, double ref, double tol) {
        ++count;
        if (!std::isfinite(got) || !std::isfinite(ref) || !std::isfinite(tol)) { ++bad; return; }
        double d = std::abs(double(got) - ref);
        maxabs = std::max(maxabs, d); maxrel = std::max(maxrel, d / std::max(std::abs(ref), 1e-6));
        if (d > tol) ++bad;
    }
    void finish() const {
        std::cout << name << ": n=" << count << " max_abs=" << maxabs << " max_rel=" << maxrel << " failures=" << bad << '\n';
        if (bad) throw std::runtime_error(name + " mismatch");
    }
};

// Scalar bit-at-a-time decoder, deliberately independent of the GPU bit-window code.
// Each 128-weight block stores a half scale, followed by 32 circular K-bit states.
void decode(const uint8_t* b, int k, const std::vector<uint16_t>& lut, float* out) {
    uint16_t scale; std::memcpy(&scale, b, 2); float d = hf(scale);
    if (!std::isfinite(d)) throw std::runtime_error("non-finite trellis scale");
    const uint8_t* q = b + 2;
    for (int t = 0; t < 32; ++t) {
        unsigned state = 0;
        for (int j = 0; j < 15; ++j) {
            int bit = ((31 - t) * k + j) % (32 * k);
            state |= unsigned((q[bit / 8] >> (bit % 8)) & 1) << j;
        }
        uint32_t x = state * uint32_t(0x9e3779b1u);
        int a = int(x >> 21), c = int((x >> 10) & 2047);
        // The device converts dequantized weights to half before multiplication.
        for (int j = 0; j < 2; ++j) {
            out[4*t+j] = hf(fh(d * hf(lut[2*a+j])));
            out[4*t+2+j] = hf(fh(d * hf(lut[2*c+j])));
        }
    }
}
void fold(const float* x, uint16_t* y, int width, const float* signs) {
    for (int base = 0; base < width; base += 128) {
        float v[128];
        for (int i = 0; i < 128; ++i) v[i] = x[base+i] * signs[base+i];
        for (int step = 1; step < 128; step *= 2)
            for (int i = 0; i < 128; ++i) if (!(i & step)) {
                float a = v[i], b = v[i+step]; v[i] = a+b; v[i+step] = a-b;
            }
        for (int i = 0; i < 128; ++i) y[base+i] = fh(v[i] * 0.08838834764831845f);
    }
}
struct Weights { std::vector<uint8_t> gu, down; int lo, width; };
Weights shard(const Tensor& gate, const Tensor& up, const Tensor& down, int expert, int lo, int hi) {
    if (expert < 0 || expert >= NEXP || lo < 0 || hi > WIDTH || lo >= hi || lo % 128 || hi % 128)
        throw std::runtime_error("invalid expert slice");
    const size_t gr = DIM / 128 * 26, dr = WIDTH / 128 * 30, sr = (hi-lo) / 128 * 30;
    if (gate.row_bytes() != gr || up.row_bytes() != gr || down.row_bytes() != dr)
        throw std::runtime_error("unexpected physical row size");
    Weights w; w.lo = lo; w.width = hi-lo;
    w.gu.resize(size_t(2)*w.width*gr); w.down.resize(size_t(DIM)*sr);
    for (int p = 0; p < 2; ++p) {
        const Tensor& t = p ? up : gate;
        auto src = static_cast<const uint8_t*>(t.data) + (size_t(expert)*WIDTH + lo)*gr;
        std::memcpy(w.gu.data() + size_t(p)*w.width*gr, src, size_t(w.width)*gr);
    }
    auto src = static_cast<const uint8_t*>(down.data) + size_t(expert)*DIM*dr;
    for (int r = 0; r < DIM; ++r)
        std::memcpy(w.down.data() + size_t(r)*sr, src + size_t(r)*dr + size_t(lo/128)*30, sr);
    return w;
}
struct Result { int lo, width, stride, rows; std::vector<uint16_t> x, h; std::vector<float> gu, down; };
Result run(int card, const Weights& w, const GyroFold& signs, int expert, int rows, bool prompt, const std::vector<float>& x) {
    if (rows <= 0 || rows > (prompt ? PF_JOB : MAXT) || expert < 0 || expert >= NEXP || int(x.size()) != rows*DIM)
        throw std::runtime_error("invalid test job");
    const int stride = w.width == WIDTH ? WIDTH : 384;
    ck(cudaSetDevice(card));
    Dev<uint8_t> dgu(card,w.gu.size()), ddn(card,w.down.size()); dgu.put(w.gu.data()); ddn.put(w.down.data());
    std::vector<const char*> pg(NEXP,nullptr), pd(NEXP,nullptr); pg[expert]=(const char*)dgu.p; pd[expert]=(const char*)ddn.p;
    Dev<const char*> eg(card,NEXP), ed(card,NEXP); eg.put(pg.data()); ed.put(pd.data());
    std::vector<FFSlice> ff(NEXP, FFSlice{0,0}); ff[expert]={w.lo,w.lo+w.width};
    Dev<FFSlice> df(card,NEXP); df.put(ff.data());
    std::vector<int> ti(rows,expert); Dev<int> top(card,rows); top.put(ti.data());
    Dev<float> sg(card,DIM), sd(card,WIDTH), dx(card,x.size()); sg.put(signs.gu.data()); sd.put(signs.down.data()); dx.put(x.data());
    Dev<uint16_t> xh(card,size_t(rows)*DIM), h(card,size_t(rows)*stride);
    Dev<float> gu(card,size_t(rows)*2*stride), out(card,size_t(rows)*DIM);
    // Poison padding and output: missing writes must not accidentally pass.
    std::vector<float> poison_gu(gu.n,std::numeric_limits<float>::quiet_NaN()), poison_out(out.n,std::numeric_limits<float>::quiet_NaN());
    gu.put(poison_gu.data()); out.put(poison_out.data());
    std::vector<uint16_t> poison_h(h.n,0x7e00); h.put(poison_h.data());
    DW wg, wd; wg.type=T_GYRO_GU; wg.n_in=DIM; wg.n_out=2*stride; wg.row_bytes=DIM/128*26; wg.ep=eg.p; wg.ff=df.p;
    wd.type=T_GYRO_DOWN; wd.n_in=stride; wd.n_out=DIM; wd.row_bytes=size_t(w.width/128)*30; wd.ep=ed.p; wd.ff=df.p;
    p100_tq_hadamard(dx.p,xh.p,rows,DIM,sg.p,nullptr,prompt);
    int one=1; Dev<int> nj(card,1); nj.put(&one);
    Job j{}; BigJob bj{}; j.w=bj.w=expert; j.n=prompt?0:rows; bj.n=prompt?rows:0;
    for (int i=0;i<rows;++i) { if (!prompt) j.y[i]=j.out[i]=i; else bj.y[i]=bj.out[i]=i; }
    Dev<Job> dj(card,1); Dev<BigJob> db(card,1); dj.put(&j); db.put(&bj);
    if (prompt) moe_gate_up_mma(wg,0,db.p,nj.p,1,xh.p,gu.p,nullptr);
    else p100_moe_rows(wg,0,dj.p,nj.p,1,rows,xh.p,gu.p,nullptr);
    p100_tq_swiglu(gu.p,h.p,rows,stride,top.p,df.p,sd.p,nullptr,prompt);
    if (prompt) moe_down_mma(wd,0,db.p,nj.p,1,h.p,out.p,nullptr);
    else p100_moe_rows(wd,0,dj.p,nj.p,1,rows,h.p,out.p,nullptr);
    ck(cudaGetLastError()); ck(cudaDeviceSynchronize());
    return {w.lo,w.width,stride,rows,xh.get(),h.get(),gu.get(),out.get()};
}
// Compare each production matrix product to an independently decoded FP32 dot.
// GP100 accumulates groups in half: 2.5% of the dot's L1 norm is a conservative
// forward-error allowance for half-rounded products/partial sums (not relative
// to a potentially cancelled result); the absolute floor covers subnormals.
void product(const std::string& label, const std::vector<uint8_t>& weights, int k, int nr, int cols,
             const std::vector<uint16_t>& input, int input_stride, const std::vector<float>& got,
             int output_stride, int second_offset, int rows, const std::vector<uint16_t>& lut,
             const std::vector<float>* add = nullptr) {
    const size_t rb=size_t(cols/128)*(k==6?26:30); Check c(label); float block[128];
    for (int r=0;r<nr;++r) {
        std::vector<float> weight(cols);
        for (int b=0;b<cols/128;++b) { decode(weights.data()+size_t(r)*rb+size_t(b)*(k==6?26:30),k,lut,block); std::copy(block,block+128,weight.begin()+128*b); }
        int dst = second_offset && r>=nr/2 ? second_offset + r-nr/2 : r;
        for (int t=0;t<rows;++t) {
            double sum=0, l1=0;
            for (int col=0;col<cols;++col) { double v=double(weight[col])*hf(input[size_t(t)*input_stride+col]); sum+=v; l1+=std::abs(v); }
            size_t index=size_t(t)*output_stride+dst;
            c.add(double(got[index])+(add?double((*add)[index]):0.0),sum,0.0001+0.025*l1);
        }
    }
    c.finish();
}
void check_result(const std::string& label, const Weights& w, const Result& r, const GyroFold& signs,
                  const std::vector<float>& x, bool prompt, const std::vector<uint16_t>& lut) {
    Check cx(label+" input fold"), ch(label+" SwiGLU fold");
    std::vector<uint16_t> ref(DIM); std::vector<float> sw(w.width);
    for (int t=0;t<r.rows;++t) {
        fold(x.data()+size_t(t)*DIM,ref.data(),DIM,signs.gu.data());
        for (int i=0;i<DIM;++i) { float a=hf(r.x[size_t(t)*DIM+i]), b=hf(ref[i]); cx.add(a,b,0.0002+0.002*std::abs(b)); }
        for (int i=0;i<w.width;++i) {
            float g=r.gu[size_t(t)*2*r.stride+i], u=r.gu[size_t(t)*2*r.stride+r.stride+i];
            float v=(g/(1.0f+std::exp(-g)))*u; sw[i]=prompt?hf(fh(v)):v;
        }
        fold(sw.data(),ref.data(),w.width,signs.down.data()+w.lo);
        for (int i=0;i<w.width;++i) { float a=hf(r.h[size_t(t)*r.stride+i]), b=hf(ref[i]); ch.add(a,b,0.0003+0.003*std::abs(b)); }
    }
    cx.finish(); ch.finish();
    product(label+" gate/up",w.gu,6,2*w.width,DIM,r.x,DIM,r.gu,2*r.stride,r.stride,r.rows,lut);
    product(label+" down",w.down,7,DIM,w.width,r.h,r.stride,r.down,DIM,0,r.rows,lut);
}
void compare_shards(const Result& a, const Result& b, const Result& full) {
    Check g("shards vs whole gate/up"), h("shards vs whole SwiGLU"), d("shard sum vs whole down");
    for (int t=0;t<full.rows;++t) {
        for (const Result* s : {&a,&b}) for (int i=0;i<s->width;++i) {
            for (int p=0;p<2;++p) {
                float x=s->gu[size_t(t)*2*s->stride+p*s->stride+i];
                float y=full.gu[size_t(t)*2*full.stride+p*full.stride+s->lo+i];
                g.add(x,y,0.0001+0.003*std::abs(y));
            }
            float x=hf(s->h[size_t(t)*s->stride+i]), y=hf(full.h[size_t(t)*full.stride+s->lo+i]);
            h.add(x,y,0.0003+0.005*std::abs(y));
        }
        for (int i=0;i<DIM;++i) {
            float x=a.down[size_t(t)*DIM+i], y=b.down[size_t(t)*DIM+i], z=full.down[size_t(t)*DIM+i];
            d.add(x+y,z,0.0002+0.03*(std::abs(x)+std::abs(y)+std::abs(z)));
        }
    }
    g.finish(); h.finish(); d.finish();
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("usage: tqk_rows_test MODEL.gguf");
        int devices=0; ck(cudaGetDeviceCount(&devices)); if (devices<2) throw std::runtime_error("two CUDA devices required");
        Gguf model(argv[1],true); if (!is_gyro(model)) throw std::runtime_error("not a Gyro model"); GyroFold signs=gyro_fold(model);
        std::vector<uint16_t> lut(4096); ck(cudaSetDevice(0)); ck(cudaMemcpyFromSymbol(lut.data(),tq_lut_f16,lut.size()*sizeof(uint16_t)));
        for (int layer : {0,23,47}) for (int expert : {0,1}) {
            const std::string base="blk."+std::to_string(layer)+".ffn_";
            const Tensor &gate=model.t(base+"gate_exps.weight"), &up=model.t(base+"up_exps.weight"), &down=model.t(base+"down_exps.weight");
            auto s0=gyro_ff_slice(0,expert), s1=gyro_ff_slice(1,expert);
            if (s0.lo!=0 || s0.hi!=s1.lo || s1.hi!=WIDTH) throw std::runtime_error("invalid partition");
            Weights a=shard(gate,up,down,expert,s0.lo,s0.hi), b=shard(gate,up,down,expert,s1.lo,s1.hi), f=shard(gate,up,down,expert,0,WIDTH);
            for (bool prompt : {false,true}) {
                int rows=prompt?17:3; std::vector<float> x(size_t(rows)*DIM); uint32_t state=0x12345678u+uint32_t(layer*7+expert);
                for (float& v:x) { state=state*1664525u+1013904223u; v=hf(fh((int(state>>16)-32768)/32768.0f)); }
                std::cout << "layer=" << layer << " expert=" << expert << " path=" << (prompt?"prompt":"row") << '\n';
                Result ra=run(0,a,signs,expert,rows,prompt,x), rb=run(1,b,signs,expert,rows,prompt,x), rf=run(0,f,signs,expert,rows,prompt,x);
                check_result("card0",a,ra,signs,x,prompt,lut); check_result("card1",b,rb,signs,x,prompt,lut); check_result("whole",f,rf,signs,x,prompt,lut);
                compare_shards(ra,rb,rf);
                product("shard sum vs CPU whole",f.down,7,DIM,WIDTH,rf.h,WIDTH,ra.down,DIM,0,rows,lut,&rb.down);
            }
        }
        std::cout << "Gyro parity passed\n"; return 0;
    } catch (const std::exception& e) { std::cerr << "Gyro parity: " << e.what() << '\n'; return 1; }
}
