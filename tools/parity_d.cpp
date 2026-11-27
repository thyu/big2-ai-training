// Parity: C++ int8 ModelD forward vs Python Q on dump_parity.py decisions.
// Usage: ./parity_d <d_parity.bin>  (exit 0 iff maxabs < 0.05, M1 gate rule)
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <vector>

#include "../src/nn_policy.hpp"

static bool read_exact(FILE* f, void* p, size_t n) {
    return fread(p, 1, n, f) == n;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("usage: %s d_parity.bin base(0-3)\n", argv[0]);
        return 2;
    }
    int base = atoi(argv[2]);
    FILE* f = fopen(argv[1], "rb");
    if (!f) {
        printf("no file\n");
        return 2;
    }
    int32_t N = 0;
    if (!read_exact(f, &N, 4)) return 2;
    double maxe = 0.0, sume = 0.0;
    long cnt = 0, agree = 0;
    int worst = 0;
    for (int32_t r = 0; r < N; r++) {
        int32_t L = 0;
        float m70[70], tw[24], tg[16][11], qp[32], qc[32];
        int32_t hd[13], A[32][5], R[32][12], Tc[16][13];
        uint8_t hm[13], AM[32][5], RM[32][12], TM[16][13];
        if (!read_exact(f, &L, 4)) return 2;
        if (!read_exact(f, m70, sizeof m70)) return 2;
        if (!read_exact(f, tw, sizeof tw)) return 2;
        if (!read_exact(f, hd, sizeof hd)) return 2;
        if (!read_exact(f, hm, sizeof hm)) return 2;
        if (!read_exact(f, A, sizeof A)) return 2;
        if (!read_exact(f, AM, sizeof AM)) return 2;
        if (!read_exact(f, R, sizeof R)) return 2;
        if (!read_exact(f, RM, sizeof RM)) return 2;
        if (!read_exact(f, Tc, sizeof Tc)) return 2;
        if (!read_exact(f, TM, sizeof TM)) return 2;
        if (!read_exact(f, tg, sizeof tg)) return 2;
        if (!read_exact(f, qp, sizeof qp)) return 2;
        bool hmask[13], amask[32][5], rmask[32][12], tmask[16][13];
        for (int j = 0; j < 13; j++) hmask[j] = hm[j] != 0;
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 5; j++) amask[i][j] = AM[i][j] != 0;
        for (int i = 0; i < 32; i++)
            for (int j = 0; j < 12; j++) rmask[i][j] = RM[i][j] != 0;
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 13; j++) tmask[i][j] = TM[i][j] != 0;
        if (base == 0)
            big2::nn_policy_d0_q(m70, tw, hd, hmask, A, amask, R, rmask, Tc, tmask,
                                 tg, L, qc, nullptr);
        else if (base == 1)
            big2::nn_policy_d1_q(m70, tw, hd, hmask, A, amask, R, rmask, Tc, tmask,
                                 tg, L, qc, nullptr);
        else if (base == 2)
            big2::nn_policy_d2_q(m70, tw, hd, hmask, A, amask, R, rmask, Tc, tmask,
                                 tg, L, qc, nullptr);
        else
            big2::nn_policy_d3_q(m70, tw, hd, hmask, A, amask, R, rmask, Tc, tmask,
                                 tg, L, qc, nullptr);
        int best_c = 0, best_p = 0;
        for (int i = 0; i < L; i++) {
            if (qc[i] > qc[best_c]) best_c = i;
            if (qp[i] > qp[best_p]) best_p = i;
        }
        if (best_c == best_p) agree++;
        for (int i = 0; i < L; i++) {
            double e = fabs((double)qc[i] - (double)qp[i]);
            sume += e;
            cnt++;
            if (e > maxe) {
                maxe = e;
                worst = r;
            }
        }
    }
    fclose(f);
    printf("parity: n=%ld maxabs=%.5f mean=%.6f agree=%ld/%d worst_row=%d %s\n", cnt, maxe,
           sume / (cnt ? cnt : 1), agree, N, worst, maxe < 0.05 ? "PASS" : "FAIL");
    return maxe < 0.05 ? 0 : 1;
}
