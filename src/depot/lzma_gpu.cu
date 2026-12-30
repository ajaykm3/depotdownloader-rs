typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))

// Standard LZMA1 constants (identical to 7-Zip / Igor Pavlov spec)
#define kNumBitModelTotalBits 11
#define kBitModelTotal (1u << kNumBitModelTotalBits)
#define kNumMoveBits 5
#define kTopValue (1u << 24)

#define kNumPosBitsMax 4
#define kNumStates 12
#define kNumLenToPosStates 4
#define kNumAlignBits 4
#define kStartPosModelIndex 4
#define kEndPosModelIndex 14
#define kNumFullDistances (1u << (kEndPosModelIndex >> 1))
#define kMatchMinLen 2

// Offsets inside probs[] (standard 7-Zip layout)
#define IsMatch 0
#define IsRep (IsMatch + (kNumStates << kNumPosBitsMax))
#define IsRepG0 (IsRep + kNumStates)
#define IsRepG1 (IsRepG0 + kNumStates)
#define IsRepG2 (IsRepG1 + kNumStates)
#define IsRep0Long (IsRepG2 + kNumStates)
#define PosSlot (IsRep0Long + (kNumStates << kNumPosBitsMax))
#define SpecPos (PosSlot + (kNumLenToPosStates << 6))
#define Align (SpecPos + kNumFullDistances - kEndPosModelIndex)
#define LenCoder (Align + (1u << kNumAlignBits))
#define RepLenCoder (LenCoder + 2 + (16 << 3) + (16 << 3) + 256)
#define Literal (RepLenCoder + 2 + (16 << 3) + (16 << 3) + 256)

#define NORMALIZE() if (range < kTopValue) { range <<= 8; code = (code << 8) | (*src++); }

#define GET_BIT2(p, i, A0, A1) do { \
    uint32_t ttt = probs[p]; \
    uint32_t bound = (range >> kNumBitModelTotalBits) * ttt; \
    if (code < bound) { \
        range = bound; \
        probs[p] = (uint16_t)(ttt + ((kBitModelTotal - ttt) >> kNumMoveBits)); \
        NORMALIZE(); \
        A0; \
    } else { \
        range -= bound; \
        code -= bound; \
        probs[p] = (uint16_t)(ttt - (ttt >> kNumMoveBits)); \
        NORMALIZE(); \
        A1; \
    } \
} while (0)

#define BIT_TREE_DECODE(base, numBits, res) do { \
    uint32_t m = 1; \
    for (int _i = 0; _i < (numBits); _i++) { \
        GET_BIT2((base) + m, _i, m = (m << 1), m = (m << 1) | 1); \
    } \
    res = m - (1u << (numBits)); \
} while (0)

__device__ static int decode_lzma_one(
    const uint8_t *src, uint32_t src_len,
    uint8_t prop_byte,
    uint8_t *dst, uint32_t dst_len,
    uint16_t *probs
) {
    if (src_len < 5 || prop_byte >= 9 * 5 * 5) return -1;
    uint32_t lc = prop_byte % 9;
    uint32_t rem = prop_byte / 9;
    uint32_t lp = rem % 5;
    uint32_t pb = rem / 5;
    if (lc + lp > 4) return -2;

    uint32_t num_probs = Literal + (768u << (lc + lp));
    uint32_t *p32 = (uint32_t *)probs; uint32_t n32 = num_probs >> 1; for (uint32_t i = 0; i < n32; i++) p32[i] = 0x04000400u; if (num_probs & 1) probs[num_probs - 1] = 0x0400u;

    const uint8_t *src_end = src + src_len;
    if (src[0] != 0) return -3;
    uint32_t code = ((uint32_t)src[1] << 24) | ((uint32_t)src[2] << 16) | ((uint32_t)src[3] << 8) | (uint32_t)src[4];
    src += 5;
    uint32_t range = 0xFFFFFFFFu;

    uint32_t state = 0;
    uint32_t rep0 = 1, rep1 = 1, rep2 = 1, rep3 = 1;
    uint32_t pos = 0;
    uint32_t pb_mask = (1u << pb) - 1;
    uint32_t lp_mask = (1u << lp) - 1;

    while (pos < dst_len) {
        if (src > src_end) return -4;
        uint32_t pos_state = pos & pb_mask;
        uint32_t is_match_idx = IsMatch + (state << kNumPosBitsMax) + pos_state;
        uint32_t bit = 0;
        GET_BIT2(is_match_idx, 0, bit = 0, bit = 1);

        if (bit == 0) {
            // Literal
            uint8_t prev = (pos > 0) ? dst[pos - 1] : 0;
            uint32_t lit_base = Literal + 768u * (((pos & lp_mask) << lc) + (prev >> (8 - lc)));
            uint32_t symbol = 1;
            if (state >= 7) {
                if (rep0 > pos) return -5;
                uint32_t match_byte = dst[pos - rep0];
                do {
                    uint32_t match_bit = (match_byte >> 7) & 1;
                    match_byte <<= 1;
                    uint32_t b = 0;
                    GET_BIT2(lit_base + ((1 + match_bit) << 8) + symbol, 0, b = 0, b = 1);
                    symbol = (symbol << 1) | b;
                    if (match_bit != b) break;
                } while (symbol < 0x100);
            }
            while (symbol < 0x100) {
                uint32_t b = 0;
                GET_BIT2(lit_base + symbol, 0, b = 0, b = 1);
                symbol = (symbol << 1) | b;
            }
            dst[pos++] = (uint8_t)(symbol - 0x100);
            state = (state < 4) ? 0 : (state < 10 ? state - 3 : state - 6);
        } else {
            uint32_t len = 0;
            uint32_t is_rep = 0;
            GET_BIT2(IsRep + state, 0, is_rep = 0, is_rep = 1);
            if (is_rep == 0) {
                // Simple match
                rep3 = rep2; rep2 = rep1; rep1 = rep0;
                state = (state < 7) ? 7 : 10;
                uint32_t lc_base = LenCoder;
                uint32_t choice = 0;
                GET_BIT2(lc_base, 0, choice = 0, choice = 1);
                if (choice == 0) {
                    BIT_TREE_DECODE(lc_base + 2 + (pos_state << 3), 3, len);
                } else {
                    GET_BIT2(lc_base + 1, 0, choice = 0, choice = 1);
                    if (choice == 0) {
                        BIT_TREE_DECODE(lc_base + 2 + (16 << 3) + (pos_state << 3), 3, len);
                        len += 8;
                    } else {
                        BIT_TREE_DECODE(lc_base + 2 + (32 << 3), 8, len);
                        len += 16;
                    }
                }
                len += kMatchMinLen;

                uint32_t len_to_pos = (len - kMatchMinLen < kNumLenToPosStates) ? (len - kMatchMinLen) : (kNumLenToPosStates - 1);
                uint32_t pos_slot = 0;
                BIT_TREE_DECODE(PosSlot + (len_to_pos << 6), 6, pos_slot);
                if (pos_slot >= kStartPosModelIndex) {
                    uint32_t num_direct = (pos_slot >> 1) - 1;
                    uint32_t dist = (2u | (pos_slot & 1u)) << num_direct;
                    if (pos_slot < kEndPosModelIndex) {
                        uint32_t base = SpecPos + dist - pos_slot;
                        uint32_t m = 1;
                        for (uint32_t i = 0; i < num_direct; i++) {
                            uint32_t b = 0;
                            GET_BIT2(base + m, 0, b = 0, b = 1);
                            m = (m << 1) | b;
                            dist |= (b << i);
                        }
                    } else {
                        uint32_t direct_bits = num_direct - kNumAlignBits;
                        uint32_t t = 0;
                        for (uint32_t i = 0; i < direct_bits; i++) {
                            range >>= 1;
                            t <<= 1;
                            if (code >= range) { code -= range; t |= 1; }
                            NORMALIZE();
                        }
                        dist += (t << kNumAlignBits);
                        uint32_t m = 1;
                        for (uint32_t i = 0; i < kNumAlignBits; i++) {
                            uint32_t b = 0;
                            GET_BIT2(Align + m, 0, b = 0, b = 1);
                            m = (m << 1) | b;
                            dist |= (b << i);
                        }
                    }
                    if (dist == 0xFFFFFFFFu) break; // end marker
                    rep0 = dist + 1;
                } else {
                    rep0 = pos_slot + 1;
                }
            } else {
                // Rep match
                uint32_t g0 = 0;
                GET_BIT2(IsRepG0 + state, 0, g0 = 0, g0 = 1);
                if (g0 == 0) {
                    uint32_t g0l = 0;
                    GET_BIT2(IsRep0Long + (state << kNumPosBitsMax) + pos_state, 0, g0l = 0, g0l = 1);
                    if (g0l == 0) {
                        if (rep0 > pos) return -5;
                        dst[pos] = dst[pos - rep0];
                        pos++;
                        state = (state < 7) ? 9 : 11;
                        continue;
                    }
                } else {
                    uint32_t g1 = 0;
                    GET_BIT2(IsRepG1 + state, 0, g1 = 0, g1 = 1);
                    uint32_t dist;
                    if (g1 == 0) {
                        dist = rep1;
                    } else {
                        uint32_t g2 = 0;
                        GET_BIT2(IsRepG2 + state, 0, g2 = 0, g2 = 1);
                        if (g2 == 0) {
                            dist = rep2;
                        } else {
                            dist = rep3;
                            rep3 = rep2;
                        }
                        rep2 = rep1;
                    }
                    rep1 = rep0;
                    rep0 = dist;
                }
                state = (state < 7) ? 8 : 11;
                uint32_t lc_base = RepLenCoder;
                uint32_t choice = 0;
                GET_BIT2(lc_base, 0, choice = 0, choice = 1);
                if (choice == 0) {
                    BIT_TREE_DECODE(lc_base + 2 + (pos_state << 3), 3, len);
                } else {
                    GET_BIT2(lc_base + 1, 0, choice = 0, choice = 1);
                    if (choice == 0) {
                        BIT_TREE_DECODE(lc_base + 2 + (16 << 3) + (pos_state << 3), 3, len);
                        len += 8;
                    } else {
                        BIT_TREE_DECODE(lc_base + 2 + (32 << 3), 8, len);
                        len += 16;
                    }
                }
                len += kMatchMinLen;
            }
            if (rep0 > pos || rep0 == 0) return -6;
            uint32_t copy_end = pos + len;
            if (copy_end > dst_len) copy_end = dst_len;
            while (pos < copy_end) {
                dst[pos] = dst[pos - rep0];
                pos++;
            }
        }
    }
    return (pos == dst_len) ? 0 : -7;
}

// Mode A: 1 thread per block, probs[] in 16 KB on-chip Shared Memory (zero warp divergence!)
extern "C" __global__ void lzma_batch_smem(
    const uint8_t *src_all, const uint32_t *src_offs, const uint32_t *src_lens,
    const uint8_t *props_all,
    uint8_t *dst_all, const uint32_t *dst_offs, const uint32_t *dst_lens,
    int *results, uint32_t n_chunks
) {
    __shared__ uint16_t s_probs[Literal + (768u << 3)];
    uint32_t idx = __nvvm_read_ptx_sreg_ctaid_x();
    if (idx >= n_chunks) return;
    results[idx] = decode_lzma_one(
        src_all + src_offs[idx], src_lens[idx],
        props_all[idx],
        dst_all + dst_offs[idx], dst_lens[idx],
        s_probs
    );
}

// Mode B: N threads per block, probs[] in GDDR6/L1 (high parallelism across all CUDA cores!)
extern "C" __global__ void lzma_batch_gmem(
    const uint8_t *src_all, const uint32_t *src_offs, const uint32_t *src_lens,
    const uint8_t *props_all,
    uint8_t *dst_all, const uint32_t *dst_offs, const uint32_t *dst_lens,
    uint16_t *probs_all,
    int *results, uint32_t n_chunks
) {
    uint32_t idx = __nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x();
    if (idx >= n_chunks) return;
    uint16_t *probs = probs_all + (uint64_t)idx * 16384ULL;
    results[idx] = decode_lzma_one(
        src_all + src_offs[idx], src_lens[idx],
        props_all[idx],
        dst_all + dst_offs[idx], dst_lens[idx],
        probs
    );
}

// Mode C: 1 active thread per warp (lane 0 only), multiple warps per block -> 32 warps/SM with ZERO divergence!
extern "C" __global__ void lzma_batch_warp(
    const uint8_t * __restrict__ src_all, const uint32_t * __restrict__ src_offs, const uint32_t * __restrict__ src_lens,
    const uint8_t * __restrict__ props_all,
    uint8_t * __restrict__ dst_all, const uint32_t * __restrict__ dst_offs, const uint32_t * __restrict__ dst_lens,
    uint16_t * __restrict__ probs_all,
    int * __restrict__ results, uint32_t n_chunks
) {
    uint32_t tid = __nvvm_read_ptx_sreg_tid_x();
    if ((tid & 31u) != 0u) return;
    uint32_t warps_per_blk = __nvvm_read_ptx_sreg_ntid_x() >> 5;
    uint32_t idx = __nvvm_read_ptx_sreg_ctaid_x() * warps_per_blk + (tid >> 5);
    if (idx >= n_chunks) return;
    uint16_t *probs = probs_all + (uint64_t)idx * 16384ULL;
    results[idx] = decode_lzma_one(
        src_all + src_offs[idx], src_lens[idx],
        props_all[idx],
        dst_all + dst_offs[idx], dst_lens[idx],
        probs
    );
}
