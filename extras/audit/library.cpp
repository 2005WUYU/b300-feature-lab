// Compare an AllReduce before, during and after a one-element change.
#include "collective.hpp"
using namespace audit;
using namespace std;
void fill(vector<Byte> &v, int w, unsigned code) {
    unsigned x = w == 1 ? code * 0x01010101U : w == 2 ? code * 0x10001U : code;
    for (size_t i = 0; i < v.size(); i += 4)
        memcpy(&v[i], &x, 4);
}
unsigned word(Byte *x, int w) {
    unsigned y = 0;
    memcpy(&y, x, w);
    return y;
}
int main(int argc, char **argv) {
    if (argc != 6)
        return 1;
    string selector = argv[4];
    int pair = atoi(argv[5]);
    int n = atoi(argv[1]);
    string dir = argv[2];
    int mib = atoi(argv[3]);
    if (mib < 1 || mib > 64)
        return 3;
    int top = mib << 20;

    if (n < 2 || n > 8 || pair < 0 || pair >= n - 1)
        return 3;
    if (selector != "all" && selector != "wide" &&
        none_of(types.begin(), types.end(), [&](auto &t) { return selector == t.name; }))
        return 3;
    Collective gpu(n, top, dir);
    auto f = fopen((dir + "/evidence.csv").c_str(), "w");
    auto bin = fopen((dir + "/blocks.bin").c_str(), "wb");
    if (!f || !bin)
        return 4;
    fprintf(
        f, "call,ranks,format,bytes,phase,gpu,target_before_input,increment,target_result,neighbor_"
           "result,target_rne,uniform_base_errors,other_changes,previous_restore_error\n");
    int call = 0;
    fprintf(stderr, "pair=%d select=%s max=%d\n", pair, selector.c_str(), top);
    for (auto t : types) {
        if (selector == "wide" && t.w == 1)
            continue;
        if (selector != "wide" && selector != "all" && selector != t.name)
            continue;
        vector<Byte> a0(top), a1(top), z(top, 0), base(top), get(top);
        fill(a0, t.w, t.a);
        fill(a1, t.w, t.b);
        for (int bytes : {4096, 262144, 8388608, 67108864}) {
            if (bytes > top)
                continue;
            int mid = bytes / 2, idx = mid + t.w;
            for (int phase = 0; phase < 3; phase++) {
                // Phase 1 alters one operand. Phase 2 replays the original inputs.
                auto value = phase == 1 ? t.c : t.b;
                memcpy(&a1[idx], &value, t.w);
                auto source = [&](int g) -> const vector<Byte> & {
                    return g == pair ? a0 : g == pair + 1 ? a1 : z;
                };
                gpu.sum(call, bytes, t, source);
                for (int g = 0; g < n; g++) {
                    CU(cudaSetDevice(g));
                    const auto &src = source(g);
                    CU(cudaMemcpy(get.data(), gpu.a[g], bytes, cudaMemcpyDeviceToHost));
                    if (memcmp(src.data(), get.data(), bytes))
                        return 10;
                    if (fwrite(get.data() + mid - 128, 1, 256, bin) != 256)
                        return 11;
                    CU(cudaMemcpy(get.data(), gpu.b[g], bytes, cudaMemcpyDeviceToHost));
                    if (fwrite(get.data() + mid - 128, 1, 256, bin) != 256)
                        return 12;
                    if (!phase && !g)
                        memcpy(base.data(), get.data(), bytes);
                    int ub = 0, other = 0;
                    if (!phase && memcmp(get.data(), get.data() + t.w, bytes - t.w))
                        for (int i = 0; i < bytes; i += t.w)
                            ub += memcmp(&get[i], &get[0], t.w) != 0;
                    if (phase == 1 && (memcmp(get.data(), base.data(), idx) ||
                                       memcmp(get.data() + idx + t.w, base.data() + idx + t.w,
                                              bytes - idx - t.w)))
                        for (int i = 0; i < bytes; i += t.w)
                            other += (i != idx && memcmp(&get[i], &base[i], t.w));
                    int diff = (phase != 1 && memcmp(get.data(), base.data(), bytes) != 0);
                    fprintf(f, "%d,%d,%s,%d,%d,%d,%x,%x,%x,%x,%x,%d,%d,%d\n", call, n, t.name,
                            bytes, phase, g, t.a, t.b, word(&get[mid], t.w), word(&get[idx], t.w),
                            t.expected, ub, other, diff);
                }
                fflush(f);
                fflush(bin);
                call++;
            }
        }
    }
    if (fclose(f) || fclose(bin))
        return 13;
    fprintf(stderr, "PASS calls=%d\n", call);
    return 0;
}
