// Fast replay of recorded commands into sched_core with Verilator (C++ testbench).
// Usage: ./obj_dir/Vsched_core vectors.txt
// Checks every DECIDE answer and prints clock-cycle statistics.
#include "Vsched_core.h"
#include "verilated.h"
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>

static Vsched_core* top;
static void tick() {
    top->clk = 0; top->eval();
    top->clk = 1; top->eval();
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    top = new Vsched_core;
    const char* path = argc > 1 ? argv[1] : "vectors.txt";
    const char* csv  = argc > 2 ? argv[2] : nullptr;
    FILE* out = csv ? fopen(csv, "w") : nullptr;
    if (out) fprintf(out, "status,n_pending,cycles\n");
    top->rst = 1; top->cmd_valid = 0; top->w_we = 0;
    for (int i = 0; i < 4; i++) tick();
    top->rst = 0; tick();

    std::ifstream f(path);
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return 2; }
    std::string line;
    long decisions = 0, mismatches = 0, pending = 0;
    std::vector<int> cyc_guard, cyc_score, cyc_crit;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        std::istringstream ss(line);
        char k; ss >> k;
        if (k == 'W') {
            long a, w; ss >> a >> w;
            top->w_we = 1; top->w_addr = a; top->w_data = (uint32_t)w; tick(); top->w_we = 0;
            continue;
        }
        while (!top->cmd_ready) tick();
        top->cmd_cur = 0x20; top->cmd_noisy = 0; top->cmd_slot = 0; top->cmd_c = 0;
        top->cmd_dd = 0; top->cmd_v = 0; top->cmd_x = 0; top->cmd_crit = 0;
        long exp_slot = 0, exp_status = 0;
        if (k == 'A') {
            long s, C, D, v, d, crit = 0; ss >> s >> C >> D >> v >> d; if (!(ss >> crit)) crit = 0;
            top->cmd_op = 1; top->cmd_slot = s; top->cmd_c = C; top->cmd_dd = D; top->cmd_v = v; top->cmd_x = (uint32_t)d;
            top->cmd_crit = crit;
            pending++;
        } else if (k == 'R') {
            long s; ss >> s; top->cmd_op = 2; top->cmd_slot = s; pending--;
        } else if (k == 'U') {
            long s, x; ss >> s >> x; top->cmd_op = 3; top->cmd_slot = s; top->cmd_x = (uint32_t)x;
        } else if (k == 'C') {
            top->cmd_op = 5; pending = 0;
        } else if (k == 'D') {
            long t, cur, noisy; ss >> t >> cur >> noisy >> exp_slot >> exp_status;   // status: 0 scorer, 1 guard, 2 critical
            top->cmd_op = 4; top->cmd_x = (uint32_t)t; top->cmd_cur = cur < 0 ? 0x20 : cur; top->cmd_noisy = noisy;
        } else {
            continue;
        }
        top->cmd_valid = 1; tick(); top->cmd_valid = 0;
        if (k == 'D') {
            int guard_wait = 0;
            while (!top->res_valid) { tick(); if (++guard_wait > 100000) { fprintf(stderr, "hang\n"); return 3; } }
            long got = top->res_none ? -1 : (long)top->res_slot;
            long status = top->res_crit ? 2 : (long)top->res_guard;
            decisions++;
            if (!top->res_none) (status == 2 ? cyc_crit : status == 1 ? cyc_guard : cyc_score).push_back(top->res_cycles);
            if (out && !top->res_none) fprintf(out, "%ld,%ld,%d\n", status, pending, (int)top->res_cycles);
            if (got != exp_slot || status != exp_status) {
                if (mismatches < 5) fprintf(stderr, "decision %ld: got %ld/%ld expected %ld/%ld\n", decisions, got, status, exp_slot, exp_status);
                mismatches++;
            }
        }
    }
    auto stats = [](const char* name, std::vector<int>& v) {
        if (v.empty()) return;
        std::sort(v.begin(), v.end());
        double s = 0; for (int c : v) s += c;
        printf("%-7s decisions %8zu  cycles min %d  median %d  mean %.1f  p99 %d  max %d\n", name, v.size(),
               v.front(), v[v.size() / 2], s / v.size(), v[(size_t)(0.99 * (v.size() - 1))], v.back());
    };
    stats("guard", cyc_guard);
    stats("scorer", cyc_score);
    stats("critical", cyc_crit);
    printf("decisions %ld  mismatches %ld\n", decisions, mismatches);
    if (out) fclose(out);
    delete top;
    return mismatches ? 1 : 0;
}
