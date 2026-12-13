// fastsim.c - C copy of simulator.py + policies.py + features.py + the two scorers
// (model.FloatScorer, quant.IntModel) + model.LinearScorer.
// Same rules, same integer features, same tie-breaking. Used to make ES training,
// the robustness sweep and the counterfactual analysis fast.
// Checked against the Python code by scripts/check_fastsim.py.
//
// Extras (all off by default):
//   overrun feature : Fd = 5 adds x4 = clamp_u7(max(e - C, 0) >> 5)  (how far past its budget)
//   mc              : critical jobs first - if any critical job is pending, run the earliest-deadline one
//   override        : at decision number override_k, run job override_job instead (counterfactuals)
//   vp              : values the scheduler sees (default: the true values v used for scoring results)
//   filt            : feasibility filter - when the scorer or HVDF picks, skip "doomed" jobs, whose
//                     remaining budget is longer than the time left to their deadline (unless all are)
#include <string.h>

typedef long long i64;

#define K_R 5
#define K_T 7
#define K_L 7
#define K_RT 10
#define K_M 8
#define K_V 2
#define ON 64
#define MAXP 64
#define MAXH 64
#define MAXF 8

enum { P_EDF = 0, P_HVDF = 1, P_GHVDF = 2, P_RED_DENS = 3, P_RED_VAL = 4,
       P_NETF = 5, P_NETI = 6, P_LIN = 7 };

static int mlog2(i64 x) {
    if (x <= 0) return 0;
    int k = 63 - __builtin_clzll((unsigned long long)x);
    return (k << 3) + (int)(((x - (1LL << k)) << 3) >> k);
}
static i64 cu7(i64 x) { return x < 0 ? 0 : (x > 127 ? 127 : x); }
static i64 cs8(i64 x) { return x < -128 ? -128 : (x > 127 ? 127 : x); }
static i64 shl(i64 x, int k) { return x * ((i64)1 << k); }          // Python x << k
static i64 shift_round(i64 x, int k) {                               // quant.shift_round
    return k > 0 ? ((x + ((i64)1 << (k - 1))) >> k) : shl(x, -k);   // gcc >> is arithmetic (floor)
}

typedef struct {
    int kind, use_guard, guard_noisy, mc, H, Fd;
    const double *f;      // float net (packed) or linear weights
    const i64 *w;         // int net (packed)
    const int *sh;        // int net shifts: phi, a, b, c, d, h
    i64 calls;
    int filt;             // skip doomed jobs when choosing by score
} Pol;

static int ALLOW[MAXP];   // candidates the argmax may pick (all 1 unless the filter is on)

typedef struct {          // what the scheduler sees
    const i64 *C, *d, *v, *r, *e;
    const int *crit;
    i64 t;
    int cur, noisy, n;
    const int *ids;       // pending jobs, EDF order
} View;

static i64 guard_scan(const View *V, const int *ids, int n, i64 *lax, i64 *total_out) {
    i64 total = 0, margin = 0;
    for (int k = 0; k < n; k++) {
        int j = ids[k];
        i64 R = V->C[j] - V->e[j];
        if (R < 1) R = 1;
        total += R;
        i64 s = V->d[j] - V->t - total;
        if (lax) lax[k] = s;
        if (k == 0 || s < margin) margin = s;
    }
    *total_out = total;
    return margin;
}

static int hvdf_pick(const View *V) {
    int best = 0;
    double bd = -1.0;
    for (int k = 0; k < V->n; k++) {
        if (!ALLOW[k]) continue;
        int j = V->ids[k];
        double dens = (double)V->v[j] / (double)V->C[j];
        if (dens > bd) { best = k; bd = dens; }
    }
    return best;
}

static int red_pick(const View *V, int by_density) {
    int ids[MAXP], n = V->n;
    i64 lax[MAXP], total;
    memcpy(ids, V->ids, n * sizeof(int));
    for (;;) {
        i64 margin = guard_scan(V, ids, n, lax, &total);
        if (margin >= 0 || n == 1) {
            for (int k = 0; k < V->n; k++) if (V->ids[k] == ids[0]) return k;
            return 0;
        }
        int first_late = 0;
        while (lax[first_late] >= 0) first_late++;
        int worst = 0;
        double wk = 0.0;
        for (int i = 0; i <= first_late; i++) {
            int j = ids[i];
            double key = by_density ? (double)V->v[j] / (double)V->C[j] : (double)V->v[j];
            if (i == 0 || key < wk) { worst = i; wk = key; }
        }
        for (int i = worst; i < n - 1; i++) ids[i] = ids[i + 1];
        n--;
    }
}

static void feats(const View *V, const i64 *lax, i64 margin, i64 total, int Fd,
                  i64 S[][4], i64 X[][MAXF], i64 g[4]) {
    for (int k = 0; k < V->n; k++) {
        int j = V->ids[k];
        i64 C = V->C[j], D = V->d[j] - V->r[j], v = V->v[j];
        S[k][0] = cu7(mlog2(C)); S[k][1] = cu7(mlog2(D)); S[k][2] = cu7(mlog2(v)); S[k][3] = cu7(v >> K_V);
        i64 R = C - V->e[j];
        if (R < 1) R = 1;
        X[k][0] = cu7(R >> K_R);
        X[k][1] = cu7((V->d[j] - V->t) >> K_T);
        X[k][2] = cs8(lax[k] >> K_L);
        X[k][3] = (j == V->cur) ? ON : 0;
        if (Fd > 4) {
            i64 over = V->e[j] - C;
            X[k][4] = cu7((over > 0 ? over : 0) >> K_R);
        }
    }
    g[0] = V->n < 127 ? V->n : 127;
    g[1] = cu7(total >> K_RT);
    g[2] = cs8(margin >> K_M);
    g[3] = V->noisy ? ON : 0;
}

// float net: packed Ws(H,4) bs(H) Wa(H,H) Wb(H,H) Wc(H,4) b(H) Wd(H,Fd) wo(H)
static int netf_pick(const Pol *P, int n, i64 S[][4], i64 X[][MAXF], const i64 g[4]) {
    int H = P->H, Fd = P->Fd;
    const double *Ws = P->f, *bs = Ws + 4 * H, *Wa = bs + H, *Wb = Wa + H * H, *Wc = Wb + H * H,
                 *b = Wc + 4 * H, *Wd = b + H, *wo = Wd + H * Fd;
    static double Phi[MAXP][MAXH];
    double Pv[MAXH], u[MAXH];
    const double sc = 1.0 / 64.0;
    for (int k = 0; k < n; k++)
        for (int h = 0; h < H; h++) {
            double z = 0.0;
            for (int f = 0; f < 4; f++) z += ((double)S[k][f] * sc) * Ws[h * 4 + f];
            z += bs[h];
            Phi[k][h] = z > 0.0 ? z : 0.0;
        }
    for (int h = 0; h < H; h++) {
        double s = 0.0;
        for (int k = 0; k < n; k++) s += Phi[k][h];
        Pv[h] = s;
    }
    for (int h = 0; h < H; h++) {
        double zb = 0.0, zc = 0.0;
        for (int i = 0; i < H; i++) zb += Wb[h * H + i] * Pv[i];
        for (int f = 0; f < 4; f++) zc += Wc[h * 4 + f] * ((double)g[f] * sc);
        u[h] = (zb + zc) + b[h];
    }
    int best = -1;
    double bsc = 0.0;
    for (int k = 0; k < n; k++) {
        double s = 0.0;
        for (int h = 0; h < H; h++) {
            double za = 0.0, zd = 0.0;
            for (int i = 0; i < H; i++) za += Phi[k][i] * Wa[h * H + i];
            for (int f = 0; f < Fd; f++) zd += ((double)X[k][f] * sc) * Wd[h * Fd + f];
            double z = (za + zd) + u[h];
            if (z > 0.0) s += z * wo[h];
        }
        if (!ALLOW[k]) continue;
        if (best < 0 || s > bsc) { best = k; bsc = s; }
    }
    return best;
}

// int net (quant.IntModel): packed like the float net, as integers
static int neti_pick(const Pol *P, int n, i64 S[][4], i64 X[][MAXF], const i64 g[4]) {
    int H = P->H, Fd = P->Fd;
    const i64 *Ws = P->w, *bs = Ws + 4 * H, *Wa = bs + H, *Wb = Wa + H * H, *Wc = Wb + H * H,
              *b = Wc + 4 * H, *Wd = b + H, *wo = Wd + H * Fd;
    int sphi = P->sh[0], sa = P->sh[1], sb = P->sh[2], scc = P->sh[3], sd = P->sh[4], shh = P->sh[5];
    static i64 phi[MAXP][MAXH], a[MAXP][MAXH];
    i64 Pv[MAXH], u[MAXH];
    for (int k = 0; k < n; k++) {
        for (int h = 0; h < H; h++) {
            i64 acc = bs[h];
            for (int f = 0; f < 4; f++) acc += Ws[h * 4 + f] * S[k][f];
            i64 q = shift_round(acc, sphi);
            phi[k][h] = q < 0 ? 0 : (q > 127 ? 127 : q);
        }
        for (int h = 0; h < H; h++) {
            i64 acc = 0;
            for (int i = 0; i < H; i++) acc += Wa[h * H + i] * phi[k][i];
            a[k][h] = shl(acc, sa);
        }
    }
    for (int h = 0; h < H; h++) {
        i64 s = 0;
        for (int k = 0; k < n; k++) s += phi[k][h];
        Pv[h] = s;
    }
    for (int h = 0; h < H; h++) {
        i64 zb = 0, zc = 0;
        for (int i = 0; i < H; i++) zb += Wb[h * H + i] * Pv[i];
        for (int f = 0; f < 4; f++) zc += Wc[h * 4 + f] * g[f];
        u[h] = shl(zb, sb) + shl(zc, scc) + b[h];
    }
    int best = -1;
    i64 bsc = 0;
    for (int k = 0; k < n; k++) {
        i64 s = 0;
        for (int h = 0; h < H; h++) {
            i64 zd = 0;
            for (int f = 0; f < Fd; f++) zd += Wd[h * Fd + f] * X[k][f];
            i64 z = a[k][h] + shl(zd, sd) + u[h];
            i64 q = shift_round(z, shh);
            q = q < 0 ? 0 : (q > 127 ? 127 : q);
            s += wo[h] * q;
        }
        if (!ALLOW[k]) continue;
        if (best < 0 || s > bsc) { best = k; bsc = s; }
    }
    return best;
}

static int lin_pick(const Pol *P, int n, i64 S[][4], i64 X[][MAXF]) {
    const double sc = 1.0 / 64.0;
    int best = -1;
    double bsc = 0.0;
    for (int k = 0; k < n; k++) {
        double s = 0.0;
        for (int f = 0; f < 4; f++) s += ((double)S[k][f] * sc) * P->f[f];
        for (int f = 0; f < 4; f++) s += ((double)X[k][f] * sc) * P->f[4 + f];
        if (!ALLOW[k]) continue;
        if (best < 0 || s > bsc) { best = k; bsc = s; }
    }
    return best;
}

// returns the index (into V->ids) of the job to run; *flag: 1 = guard/EDF, 0 = scorer, 2 = critical-first
static int decide(Pol *P, const View *V, int *flag) {
    *flag = 1;
    int any = 0;
    for (int k = 0; k < V->n; k++) {
        int j = V->ids[k];
        i64 R = V->C[j] - V->e[j];
        if (R < 1) R = 1;
        ALLOW[k] = !P->filt || R <= V->d[j] - V->t;
        any |= ALLOW[k];
    }
    if (!any) for (int k = 0; k < V->n; k++) ALLOW[k] = 1;
    if (P->mc && V->crit) {
        for (int k = 0; k < V->n; k++)
            if (V->crit[V->ids[k]]) { *flag = 2; return k; }
    }
    switch (P->kind) {
    case P_EDF: return 0;
    case P_HVDF: *flag = 0; return hvdf_pick(V);
    case P_RED_DENS: return red_pick(V, 1);
    case P_RED_VAL: return red_pick(V, 0);
    default: break;
    }
    i64 lax[MAXP], total;
    i64 margin = guard_scan(V, V->ids, V->n, lax, &total);
    if (P->kind == P_GHVDF) {
        if (margin >= 0) return 0;
        *flag = 0;
        return hvdf_pick(V);
    }
    int guard_on = P->use_guard && (P->guard_noisy || !V->noisy);
    if (guard_on && margin >= 0) return 0;
    *flag = 0;
    P->calls++;
    static i64 S[MAXP][4], X[MAXP][MAXF];
    i64 g[4];
    feats(V, lax, margin, total, P->Fd, S, X, g);
    if (P->kind == P_NETF) return netf_pick(P, V->n, S, X, g);
    if (P->kind == P_NETI) return neti_pick(P, V->n, S, X, g);
    return lin_pick(P, V->n, S, X);
}

// out: value done missed rejected decisions preemptions calls total_value
//      hi_n hi_done hi_missed hi_rejected lo_value lo_total
int simulate(int n, const i64 *r, const i64 *C, const i64 *d, const i64 *v, const i64 *vp,
             const i64 *p, const int *crit, int noisy, int delta, int latency, int slots,
             int kind, int use_guard, int guard_noisy, int mc, int H, int Fd,
             const double *fpar, const i64 *ipar, const int *sh,
             int override_k, int override_job, i64 *out, int *dlog, int dlog_cap, int filt) {
    static i64 e[100000];
    static int pend[MAXP];
    if (n > 100000 || slots > MAXP || H > MAXH || Fd > MAXF) return -1;
    for (int j = 0; j < n; j++) e[j] = 0;
    if (!vp) vp = v;
    Pol P = { kind, use_guard, guard_noisy, mc, H, Fd, fpar, ipar, sh, 0, filt };
    View V = { C, d, vp, r, e, crit, 0, -1, noisy, 0, pend };
    int np_ = 0, nxt = 0, cur = -1;
    i64 t = 0, value = 0, done = 0, missed = 0, rejected = 0, decisions = 0, preempt = 0;
    i64 hi_n = 0, hi_done = 0, hi_missed = 0, hi_rej = 0, lo_value = 0, lo_total = 0, total_value = 0;
    for (int j = 0; j < n; j++) {
        total_value += v[j];
        if (crit && crit[j]) hi_n++; else lo_total += v[j];
    }
    for (;;) {
        while (nxt < n && r[nxt] <= t) {                         // arrivals
            if (np_ < slots) {
                int pos = np_;
                while (pos > 0 && (d[pend[pos - 1]] > d[nxt])) pos--;   // after equal deadlines
                memmove(pend + pos + 1, pend + pos, (np_ - pos) * sizeof(int));
                pend[pos] = nxt;
                np_++;
            } else {
                rejected++;
                if (crit && crit[nxt]) hi_rej++;
            }
            nxt++;
        }
        while (np_ > 0 && d[pend[0]] <= t) {                     // deadlines passed
            int j = pend[0];
            memmove(pend, pend + 1, (np_ - 1) * sizeof(int));
            np_--;
            missed++;
            if (crit && crit[j]) hi_missed++;
            if (cur == j) cur = -1;
        }
        if (np_ == 0) {
            if (nxt >= n) break;
            t = r[nxt];
            cur = -1;
            continue;
        }
        V.t = t; V.cur = cur; V.n = np_;
        int flag;
        int k = decide(&P, &V, &flag);
        int job = pend[k];
        if (decisions == override_k && override_job >= 0) {
            for (int q = 0; q < np_; q++) if (pend[q] == override_job) { job = override_job; flag = 3; }
        }
        if (dlog && decisions < dlog_cap) {
            dlog[3 * decisions] = job; dlog[3 * decisions + 1] = np_; dlog[3 * decisions + 2] = flag;
        }
        decisions++;
        i64 cost = latency;
        if (cur >= 0 && job != cur) { cost += delta; preempt++; }
        i64 start = t + cost;
        i64 next_arrival = nxt < n ? r[nxt] : (i64)1 << 62;
        i64 end = start + p[job] - e[job];
        if (next_arrival < end) end = next_arrival;
        if (d[job] < end) end = d[job];
        cur = job;
        if (end <= start) { t = start; continue; }
        e[job] += end - start;
        t = end;
        if (e[job] >= p[job]) {
            value += v[job];
            done++;
            if (crit && crit[job]) hi_done++; else lo_value += v[job];
            int q = 0;
            while (pend[q] != job) q++;
            memmove(pend + q, pend + q + 1, (np_ - q - 1) * sizeof(int));
            np_--;
            cur = -1;
        }
    }
    out[0] = value; out[1] = done; out[2] = missed; out[3] = rejected; out[4] = decisions;
    out[5] = preempt; out[6] = P.calls; out[7] = total_value; out[8] = hi_n; out[9] = hi_done;
    out[10] = hi_missed; out[11] = hi_rej; out[12] = lo_value; out[13] = lo_total;
    return 0;
}
