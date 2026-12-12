// Same NCCL and CUPTI harness as the uniform intervention, random finite inputs.
#include "collective.hpp"
#include <random>
using namespace audit;
using namespace std;
void save(const string &name, const vector<Byte> &v) {
    auto f = fopen(name.c_str(), "wb");
    if (!f || fwrite(v.data(), 1, v.size(), f) != v.size() || fclose(f))
        exit(11);
}
int main(int argc, char **argv) {
    if (argc != 2)
        return 1;
    string dir = argv[1];
    constexpr int bytes = 8 << 20, n = 8;
    Collective gpu(n, bytes, dir);
    mt19937 gen(103051);
    vector<Byte> x(bytes), y(bytes), changed(bytes), zeros(bytes, 0), get(bytes), base(bytes),
        mut(bytes);
    int call = 0;
    for (auto t : types) {
        if (t.w == 1)
            continue;
        string path = dir + "/" + t.name;
        unsigned m = t.w == 4 ? 23 : string(t.name) == "fp16" ? 10 : 7, bias = m == 10 ? 15 : 127;
        for (auto buf : {&x, &y}) {
            for (int i = 0; i < bytes; i += t.w) {
                uint32_t r;
                do {
                    r = gen();
                } while (r >= 4294967290U);
                unsigned code = ((r % 10 + bias - 6) << m) | (gen() & ((1u << m) - 1));
                memcpy(buf->data() + i, &code, t.w);
            }
        }
        changed = y;
        unsigned c = (bias + 4) << m;
        for (int i = t.w; i < bytes; i += 256)
            memcpy(&changed[i], &c, t.w);
        save(path + ".a", x);
        save(path + ".b", y);
        for (int phase = 0; phase < 3; phase++) {
            // Phase 1 alters one operand. Phase 2 replays the original inputs.
            auto source = [&](int g) -> vector<Byte> & {
                return !g ? x : g == 1 ? (phase == 1 ? changed : y) : zeros;
            };
            gpu.sum(call, bytes, t, source);
            for (int g = 0; g < n; g++) {
                CU(cudaSetDevice(g));
                CU(cudaMemcpy(get.data(), gpu.a[g], bytes, cudaMemcpyDeviceToHost));
                if (get != source(g))
                    return 10;
                CU(cudaMemcpy(get.data(), gpu.b[g], bytes, cudaMemcpyDeviceToHost));
                auto &ref = phase == 1 ? mut : base;
                if (g == 0 && phase != 2) {
                    ref = get;
                    save(path + (phase == 1 ? ".changed" : ".base"), ref);
                }
                if (get != ref)
                    return 12;
            }
            fprintf(stderr, "%d %s phase=%d inputs_ok consensus_ok\n", call++, t.name, phase);
        }
    }
    fprintf(stderr, "PASS calls=%d\n", call);
    return 0;
}
