// Standalone batch-one cost probe. Synthetic GGML MXFP4, no server dependency.
// g++ -O3 -std=c++17 -mavx2 -mfma -fopenmp cold_cpu.cpp -o /tmp/cold_cpu
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

constexpr int latent = 768, hidden = 4096, layers = 28;
constexpr int row_up = latent / 32 * 17, row_down = hidden / 32 * 17;
constexpr int up_bytes = hidden * row_up, bytes = up_bytes + latent * row_down;
constexpr int values[] = {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};

// The two nibbles of byte i encode elements i and i+16. The lookup
// table holds twice the signed E2M1 value. Fold the half into the scale.
static float dot(const uint8_t* w, const float* x, int n) {
    const auto lut = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const auto mask = _mm_set1_epi8(15);
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (int i = 0; i < n; i += 32, w += 17) {
        const auto scale = _mm256_castsi256_ps(_mm256_set1_epi32((int(w[0])-1) << 23));
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w+1));
        const auto lo = _mm_shuffle_epi8(lut, _mm_and_si128(packed,mask));
        const auto hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(packed,4),mask));
        auto add = [scale](__m256 sum, __m128i codes, const float* v) {
            auto f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(codes));
            return _mm256_fmadd_ps(_mm256_mul_ps(f,scale),_mm256_loadu_ps(v),sum);
        };
        a = add(a,lo,x+i);
        b = add(b,_mm_srli_si128(lo,8),x+i+8);
        c = add(c,hi,x+i+16);
        d = add(d,_mm_srli_si128(hi,8),x+i+24);
    }
    alignas(32) float sums[8];
    _mm256_store_ps(sums,_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d)));
    float result = 0;
    for (float v : sums) result += v;
    return result;
}

static double reference(const uint8_t* w, const float* x, int n) {
    double sum = 0;
    for (int i = 0; i < n; i += 32, w += 17)
        for (int j = 0; j < 32; ++j) {
            int code = (w[1+j%16] >> (j<16 ? 0 : 4)) & 15;
            sum += std::ldexp(double(values[code]),int(w[0])-128) * x[i+j];
        }
    return sum;
}

int main(int argc, char** argv) {
    int routes = argc>1 ? std::atoi(argv[1]) : 53;
    int steps = argc>2 ? std::atoi(argv[2]) : 20;
    if (routes<1 || routes>280 || steps<1 || steps>1000 || argc>3) {
        std::cerr << "usage: cold_cpu [cold_routes_per_token 1..280] [steps 1..1000]\n";
        return 2;
    }
    std::vector<uint8_t> weights(size_t(bytes)*routes);
    std::vector<float> x(layers*latent), mid(routes*hidden), y(layers*latent);
    std::mt19937 rng(42);
    for (auto& v : x) v = std::uniform_real_distribution<float>(-1,1)(rng);
    // Normal exponents only. The probe never loads checkpoint weights.
    for (size_t i = 0; i < weights.size(); i+=17) {
        weights[i] = 119 + rng()%4;
        for (int j=1; j<=16; ++j) weights[i+j] = rng() & 255;
    }
    auto run = [&] {
        #pragma omp parallel
        {
            for (int layer=0; layer<layers; ++layer) {
                int start = layer*routes/layers, end = (layer+1)*routes/layers;
                if (start==end) continue;
                #pragma omp for schedule(static)
                for (int j=start*hidden; j<end*hidden; ++j) {
                    const auto* w = weights.data() + (j/hidden)*bytes + (j%hidden)*row_up;
                    float z = dot(w,x.data()+layer*latent,latent);
                    float v = 16.f*std::tanh(std::max(0.f,z)/16.f);
                    mid[j] = v*v;
                }
                #pragma omp for schedule(static)
                for (int r=0; r<latent; ++r) {
                    float sum = 0;
                    for (int e=start; e<end; ++e) {
                        auto* w = weights.data()+e*bytes+up_bytes+r*row_down;
                        sum += .1f*dot(w,mid.data()+e*hidden,hidden);
                    }
                    y[layer*latent+r] = sum;
                }
            }
        }
    };
    run();
    // Independently check both projections for the first nonempty layer.
    int first = (layers-1)/routes;
    int count = (first+1)*routes/layers;
    std::vector<float> ref(count*hidden);
    for (int j=0; j<count*hidden; ++j) {
        auto* w = weights.data()+(j/hidden)*bytes+(j%hidden)*row_up;
        double z = reference(w,x.data()+first*latent,latent);
        double v = 16*std::tanh(std::max(0.,z)/16);
        ref[j] = float(v*v);
    }
    double err = 0, norm = 0;
    for (int r=0; r<latent; ++r) {
        double sum = 0;
        for (int e=0; e<count; ++e)
            sum += .1*reference(weights.data()+e*bytes+up_bytes+r*row_down,
                                 ref.data()+e*hidden,hidden);
        err += std::pow(y[first*latent+r]-sum,2);
        norm += sum*sum;
    }
    double relative = std::sqrt(err/norm);
    if (!(relative < 1e-4)) {
        std::cerr << "MXFP4 check failed: " << relative << '\n';
        return 1;
    }
    using clock = std::chrono::steady_clock;
    std::vector<double> times;
    run();
    for (int i=0; i<steps; ++i) {
        auto start = clock::now();
        run();
        times.push_back(std::chrono::duration<double,std::milli>(clock::now()-start).count());
    }
    std::sort(times.begin(),times.end());
    double median = (times[steps/2]+times[(steps-1)/2])/2;
    std::cout << R"({"routes":)" << routes << R"(,"steps":)" << steps
              << R"(,"max_threads":)" << omp_get_max_threads()
              << R"(,"relative_l2":)" << relative << R"(,"p50_ms":)" << median
              << R"(,"p95_ms":)" << times[(steps*95-1)/100]
              << R"(,"payload_GB_s":)" << weights.size()/median/1e6 << "}\n";
}
