"""Pack an IntModel into the co-processor's weight file, and write test vectors.

Weight file layout (32-bit words; bytes little-endian inside a word). H = hidden units
(4, 8, 16 or 32), WPC = H / 4 words hold one "column" of H int8 weights (one per MAC lane):
  columns 0-3 = Ws[:, k], 4..4+H-1 = Wa[:, k], 4+H..4+2H-1 = Wb[:, k], 4+2H..4+2H+3 = Wc[:, k]
  ADDR_WD  = (2H+8)*WPC   H words: Wd row h (4 int8, per-job inputs 0-3)
  ADDR_WO  = ADDR_WD + H   WPC words: wo
  ADDR_BS  = ADDR_WO + WPC H words: bs[h] (int32)
  ADDR_BB  = ADDR_BS + H   H words: b[h] (int32, at the common exponent EZ)
  ADDR_SH  = ADDR_BB + H   shifts: sh_phi | sh_a<<5 | sh_b<<10 | sh_c<<15 | sh_d<<20 | sh_h<<25
  ADDR_CFG = ADDR_SH + 1   bit 0 = skip the EDF guard when the DECIDE says budgets are estimates (noisy)
  ADDR_WD5 = ADDR_CFG + 1  WPC words: Wd column 4 (the overrun input; zero for 4-input models)
For H = 16 this is the original layout (Wd at 160, wo 176, bs 180, b 196, shifts 212, config 213)
plus the overrun column at 214..217.
"""
import numpy as np

AW = 40          # width of sums in the RTL


def layout(H):
    wpc = H // 4
    a = dict(WPC=wpc, COL_WS=0, COL_WA=4, COL_WB=4 + H, COL_WC=4 + 2 * H)
    a["ADDR_WD"] = (2 * H + 8) * wpc
    a["ADDR_WO"] = a["ADDR_WD"] + H
    a["ADDR_BS"] = a["ADDR_WO"] + wpc
    a["ADDR_BB"] = a["ADDR_BS"] + H
    a["ADDR_SH"] = a["ADDR_BB"] + H
    a["ADDR_CFG"] = a["ADDR_SH"] + 1
    a["ADDR_WD5"] = a["ADDR_CFG"] + 1
    a["NWORDS"] = a["ADDR_WD5"] + wpc
    return a


def _u8(x):
    return int(x) & 0xFF


def _u32(x):
    return int(x) & 0xFFFFFFFF


def check_widths(q, slots=32):
    """Worst-case sizes of every sum must fit the RTL registers."""
    H = len(q.W["wo"])
    Fd = q.W["Wd"].shape[1]
    lim = 2 ** (AW - 1)
    phi_acc = 4 * 127 * 127 + np.abs(q.W["bs"]).max()
    a = (H * 127 * 127) << q.sh["a"]
    P = slots * 127
    u = ((H * 127 * P) << q.sh["b"]) + ((4 * 127 * 128) << q.sh["c"]) + np.abs(q.W["b"]).max()
    z = a + ((Fd * 127 * 128) << q.sh["d"]) + u
    assert H % 4 == 0 and 4 <= H <= 32 and Fd in (4, 5), (H, Fd)
    assert np.abs(q.W["bs"]).max() < 2 ** 31 and np.abs(q.W["b"]).max() < 2 ** 31, "bias too big"
    assert max(phi_acc, a, u, z) < lim, "sum may overflow %d bits" % AW
    assert H * 127 * P < 2 ** 39, "pooled sum product"
    sh = [q.sh_phi, q.sh["a"], q.sh["b"], q.sh["c"], q.sh["d"], q.sh_h]
    assert all(0 <= s < 32 for s in sh), sh
    return dict(worst_z_bits=int(z).bit_length() + 1)


def weight_words(q, guard_noisy=True):
    check_widths(q)
    H = len(q.W["wo"])
    L = layout(H)
    wpc = L["WPC"]
    words = [0] * L["NWORDS"]

    def put_col(base, vec):
        for w in range(wpc):
            words[base + w] = sum(_u8(vec[w * 4 + b]) << (8 * b) for b in range(4))

    for k in range(4):
        put_col((L["COL_WS"] + k) * wpc, q.W["Ws"][:, k])
    for k in range(H):
        put_col((L["COL_WA"] + k) * wpc, q.W["Wa"][:, k])
    for k in range(H):
        put_col((L["COL_WB"] + k) * wpc, q.W["Wb"][:, k])
    for k in range(4):
        put_col((L["COL_WC"] + k) * wpc, q.W["Wc"][:, k])
    for h in range(H):
        words[L["ADDR_WD"] + h] = sum(_u8(q.W["Wd"][h, f]) << (8 * f) for f in range(4))
        words[L["ADDR_BS"] + h] = _u32(q.W["bs"][h])
        words[L["ADDR_BB"] + h] = _u32(q.W["b"][h])
    put_col(L["ADDR_WO"], q.W["wo"])
    sh = [q.sh_phi, q.sh["a"], q.sh["b"], q.sh["c"], q.sh["d"], q.sh_h]
    words[L["ADDR_SH"]] = sum(s << (5 * i) for i, s in enumerate(sh))
    words[L["ADDR_CFG"]] = 0 if guard_noisy else 1
    wd5 = q.W["Wd"][:, 4] if q.W["Wd"].shape[1] > 4 else np.zeros(H, np.int64)
    put_col(L["ADDR_WD5"], wd5)
    return words


def write_mem(words, path):
    """$readmemh-style file, one 32-bit word per line."""
    with open(path, "w") as f:
        for w in words:
            f.write("%08x\n" % w)


def write_vectors(log, words, path):
    """Command list for the RTL tests:
       W addr data | A slot C D v d crit | R slot | U slot ticks | D t cur noisy exp_slot exp_status | C
       exp_status: 0 = scorer, 1 = EDF guard, 2 = critical job first."""
    with open(path, "w") as f:
        for a, w in enumerate(words):
            f.write("W %d %d\n" % (a, w))
        for c in log:
            if c[0] == "ARRIVE":
                f.write("A %d %d %d %d %d %d\n" % c[1:])
            elif c[0] == "REMOVE":
                f.write("R %d\n" % c[1])
            elif c[0] == "RUN":
                f.write("U %d %d\n" % c[1:])
            elif c[0] == "DECIDE":
                t, cur, noisy, slot, status = c[1:]
                f.write("D %d %d %d %d %d\n" % (t, cur, noisy, -1 if slot is None else slot, status))
            elif c[0] == "CLEAR":
                f.write("C\n")
