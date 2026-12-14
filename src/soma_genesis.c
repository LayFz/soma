#include "soma_genesis.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GEN_MAX_STORED_EPS 4096
#define GEN_EP_MAX_MACROS  44

typedef struct {
    uint16_t syms[GEN_EP_MAX_MACROS];
    uint8_t  len;
    int8_t   sep_idx;
    uint8_t  is_interrogative;
    float    valence;
} GenStoredEp;

struct SomaGenesis {
    /* Layer 1: Raw character predictive synapses & rolling variational free energy */
    GenNode      *l1_nodes;          /* GEN_RAW_MAX */
    uint32_t     *raw_freq;          /* GEN_RAW_MAX */
    uint64_t      total_raw_tokens;
    uint32_t      raw_vocab_seen;
    float         rolling_free_energy;
    float         initial_free_energy;
    uint32_t      fe_samples;

    /* Layer 2: Contiguous n-gram surprise/branching table & emergent Macro-Columns */
    GenNgramSlot *ngrams;            /* GEN_NGRAM_SLOTS */
    GenChunk     *chunks;            /* GEN_MAX_CHUNKS */
    uint32_t      chunk_count;

    /* Layer 3: Macro-Column distributional positional vectors, emergent roles & skeletons */
    GenNode      *l2_seq;            /* GEN_TOTAL_SYMS sequential predictive transitions */
    uint32_t     *sym_freq;          /* GEN_TOTAL_SYMS */
    uint64_t     *sym_left_mask;     /* GEN_TOTAL_SYMS */
    uint64_t     *sym_right_mask;    /* GEN_TOTAL_SYMS */
    uint8_t      *sym_is_operator;   /* GEN_TOTAL_SYMS: 1 = emergent high-entropy functional operator */
    uint8_t      *sym_grounded;      /* GEN_TOTAL_SYMS: 1 = observed as standalone physical state/action/entity */
    int16_t      *sym_role;          /* GEN_TOTAL_SYMS: -1 or 0..GEN_MAX_ROLES-1 */
    float        *sym_valence;       /* GEN_TOTAL_SYMS: [-1, +1] learned interoceptive valence */
    float        *pos_vecs;          /* GEN_TOTAL_SYMS * GEN_POS_DIM */
    GenRole       roles[GEN_MAX_ROLES];
    uint32_t      role_count;
    GenSkeleton   skeletons[GEN_MAX_SKELETONS];
    uint32_t      skeleton_count;

    /* Stored macro-episodes for offline syntactic consolidation */
    GenStoredEp  *episodes;          /* GEN_MAX_STORED_EPS */
    uint32_t      episode_count;
    uint32_t      episode_write_cursor;
    uint32_t      sleep_cycles;

    /* Layer 4: Rao-Ballard Predictive World Model (with Kamin blocking) vs Naive Hebbian baseline */
    GenNode      *world_pc;          /* GEN_TOTAL_SYMS: local prediction-error causal weights */
    GenNode      *world_heb;         /* GEN_TOTAL_SYMS: naive co-occurrence baseline (for ablation proof) */
    GenNode       role_world[GEN_MAX_ROLES]; /* Inductive role-level causal priors */
    uint16_t     *sym_solo_obs;      /* GEN_TOTAL_SYMS: solo conditioning exposure count for NMDA coincidence gating */
    uint16_t      subset_obs[GEN_SUBSET_OBS_SLOTS]; /* Empirical k-subset trial exposure table for higher-order Occam gating */
    GenConjunct   conjuncts[GEN_MAX_CONJUNCTS]; /* Sparse k-ary nonlinear dendritic NMDA AND-gate interneurons */
    uint32_t      conjunct_count;
    uint16_t      proto_obs[256];    /* Experimental protocol hash counts for Occam-guided epistemic foraging */
    uint32_t      total_experiences;

    /* Prefrontal Decaying Working-Memory Trace (gates multi-turn temporal NMDA coincidence) */
    uint16_t      wm_syms[GEN_WM_SLOTS];
    float         wm_strength[GEN_WM_SLOTS];
    uint8_t       wm_count;

    /* Layer 5: Cerebellar Procedural Macro-Skills (Hierarchical Option Subroutines) */
    GenProceduralSkill skills[GEN_MAX_SKILLS];
    uint32_t           skill_count;

    /* Last Active-Inference / Broca rollout telemetry */
    int32_t       last_mode;
    float         last_expected_fe;
    float         last_pragmatic_risk;
    float         last_epistemic_gain;
    uint16_t      last_rollout_syms[8];
    uint8_t       last_rollout_count;
    uint16_t      last_chosen_action;
};

static inline uint64_t hash_tokens64(const uint16_t *toks, int len) {
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < len; ++i) {
        h ^= (uint64_t)toks[i];
        h *= 1099511628211ULL;
    }
    h ^= (uint64_t)len * 0x9E3779B97F4A7C15ULL;
    return (h == 0ULL) ? 1ULL : h;
}

static inline uint32_t mix_sym32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static int u16_equal(const uint16_t *a, int la, const uint16_t *b, int lb) {
    if (la != lb) return 0;
    for (int i = 0; i < la; ++i) {
        if (a[i] != b[i]) return 0;
    }
    return 1;
}

static int u16_contains_subspan(const uint16_t *hay, int hlen, const uint16_t *ndl, int nlen) {
    if (nlen <= 0 || hlen < nlen) return 0;
    for (int i = 0; i <= hlen - nlen; ++i) {
        if (u16_equal(hay + i, nlen, ndl, nlen)) return 1;
    }
    return 0;
}

static GenSynapse* node_find_edge(GenNode *node, uint32_t target) {
    for (uint32_t i = 0; i < node->count; ++i) {
        if (node->edges[i].target == target) return &node->edges[i];
    }
    return NULL;
}

static const GenSynapse* node_find_edge_const(const GenNode *node, uint32_t target) {
    for (uint32_t i = 0; i < node->count; ++i) {
        if (node->edges[i].target == target) return &node->edges[i];
    }
    return NULL;
}

static GenSynapse* node_upsert_edge(GenNode *node, uint32_t target, float init_w) {
    GenSynapse *e = node_find_edge(node, target);
    if (e) return e;
    if (node->count >= node->capacity) {
        uint32_t ncap = (node->capacity == 0) ? 8u : (node->capacity * 2u);
        GenSynapse *nb = (GenSynapse *)realloc(node->edges, (size_t)ncap * sizeof(GenSynapse));
        if (!nb) return NULL;
        node->edges = nb;
        node->capacity = ncap;
    }
    GenSynapse *ne = &node->edges[node->count++];
    ne->target = target;
    ne->weight = init_w;
    ne->count  = 0;
    return ne;
}

static void free_node_array(GenNode *arr, uint32_t n) {
    if (!arr) return;
    for (uint32_t i = 0; i < n; ++i) {
        free(arr[i].edges);
        arr[i].edges = NULL;
        arr[i].count = 0;
        arr[i].capacity = 0;
    }
}

SomaGenesis* soma_genesis_create(void) {
    SomaGenesis *g = (SomaGenesis *)calloc(1, sizeof(SomaGenesis));
    if (!g) return NULL;

    g->l1_nodes        = (GenNode *)calloc(GEN_RAW_MAX, sizeof(GenNode));
    g->raw_freq        = (uint32_t *)calloc(GEN_RAW_MAX, sizeof(uint32_t));
    g->ngrams          = (GenNgramSlot *)calloc(GEN_NGRAM_SLOTS, sizeof(GenNgramSlot));
    g->chunks          = (GenChunk *)calloc(GEN_MAX_CHUNKS, sizeof(GenChunk));
    g->l2_seq          = (GenNode *)calloc(GEN_TOTAL_SYMS, sizeof(GenNode));
    g->sym_freq        = (uint32_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint32_t));
    g->sym_left_mask   = (uint64_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint64_t));
    g->sym_right_mask  = (uint64_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint64_t));
    g->sym_is_operator = (uint8_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint8_t));
    g->sym_grounded    = (uint8_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint8_t));
    g->sym_role        = (int16_t *)malloc((size_t)GEN_TOTAL_SYMS * sizeof(int16_t));
    g->sym_valence     = (float *)calloc(GEN_TOTAL_SYMS, sizeof(float));
    g->pos_vecs        = (float *)calloc((size_t)GEN_TOTAL_SYMS * GEN_POS_DIM, sizeof(float));
    g->episodes        = (GenStoredEp *)calloc(GEN_MAX_STORED_EPS, sizeof(GenStoredEp));
    g->world_pc        = (GenNode *)calloc(GEN_TOTAL_SYMS, sizeof(GenNode));
    g->world_heb       = (GenNode *)calloc(GEN_TOTAL_SYMS, sizeof(GenNode));
    g->sym_solo_obs    = (uint16_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint16_t));

    if (!g->l1_nodes || !g->raw_freq || !g->ngrams || !g->chunks || !g->l2_seq ||
        !g->sym_freq || !g->sym_left_mask || !g->sym_right_mask || !g->sym_is_operator ||
        !g->sym_grounded || !g->sym_role || !g->sym_valence || !g->pos_vecs || !g->episodes ||
        !g->world_pc || !g->world_heb || !g->sym_solo_obs) {
        soma_genesis_destroy(g);
        return NULL;
    }

    for (uint32_t i = 0; i < GEN_TOTAL_SYMS; ++i) g->sym_role[i] = -1;
    g->rolling_free_energy = 11.0f;
    g->initial_free_energy = 0.0f;
    return g;
}

void soma_genesis_destroy(SomaGenesis *g) {
    if (!g) return;
    free_node_array(g->l1_nodes, GEN_RAW_MAX);
    free(g->l1_nodes);
    free(g->raw_freq);
    free(g->ngrams);
    free(g->chunks);
    free_node_array(g->l2_seq, GEN_TOTAL_SYMS);
    free(g->l2_seq);
    free(g->sym_freq);
    free(g->sym_left_mask);
    free(g->sym_right_mask);
    free(g->sym_is_operator);
    free(g->sym_grounded);
    free(g->sym_role);
    free(g->sym_valence);
    free(g->pos_vecs);
    free(g->episodes);
    free_node_array(g->world_pc, GEN_TOTAL_SYMS);
    free(g->world_pc);
    free_node_array(g->world_heb, GEN_TOTAL_SYMS);
    free(g->world_heb);
    free(g->sym_solo_obs);
    free_node_array(g->role_world, GEN_MAX_ROLES);
    free(g);
}

/* =========================================================================
 * LAYER 1 & 2: VARIATIONAL FREE-ENERGY STREAM & MORPHOLOGICAL NEUROGENESIS
 * ========================================================================= */

static void record_ngram_observation(
    SomaGenesis    *g,
    const uint16_t *toks,
    int             len,
    uint16_t        left_ctx,
    uint16_t        right_ctx
) {
    uint64_t h = hash_tokens64(toks, len);
    uint32_t mask = GEN_NGRAM_SLOTS - 1u;
    uint32_t slot = (uint32_t)h & mask;
    for (uint32_t probe = 0; probe < 32u; ++probe) {
        GenNgramSlot *s = &g->ngrams[(slot + probe) & mask];
        if (s->count == 0) {
            s->key_hash = h;
            s->len      = (uint8_t)len;
            s->promoted = 0;
            s->count    = 1;
            memcpy(s->tokens, toks, (size_t)len * sizeof(uint16_t));
            s->left_mask  = (1ULL << (mix_sym32(left_ctx) & 63u));
            s->right_mask = (1ULL << (mix_sym32(right_ctx) & 63u));
            return;
        }
        if (s->key_hash == h && s->len == (uint8_t)len && u16_equal(s->tokens, len, toks, len)) {
            s->count++;
            s->left_mask  |= (1ULL << (mix_sym32(left_ctx) & 63u));
            s->right_mask |= (1ULL << (mix_sym32(right_ctx) & 63u));
            return;
        }
    }
}

static uint32_t lookup_ngram_count(const SomaGenesis *g, const uint16_t *toks, int len) {
    uint64_t h = hash_tokens64(toks, len);
    uint32_t mask = GEN_NGRAM_SLOTS - 1u;
    uint32_t slot = (uint32_t)h & mask;
    for (uint32_t probe = 0; probe < 32u; ++probe) {
        const GenNgramSlot *s = &g->ngrams[(slot + probe) & mask];
        if (s->count == 0) return 0;
        if (s->key_hash == h && s->len == (uint8_t)len && u16_equal(s->tokens, len, toks, len)) {
            return s->count;
        }
    }
    return 0;
}

/* Update sparse predictive distribution at node u -> target v via local prediction error */
static float predictive_step_update(GenNode *u_node, uint32_t v, uint32_t vocab_est, float lr) {
    float sum_w = 0.0f;
    float w_v = 0.0f;
    for (uint32_t i = 0; i < u_node->count; ++i) {
        sum_w += u_node->edges[i].weight;
        if (u_node->edges[i].target == v) w_v = u_node->edges[i].weight;
    }
    float alpha = 0.05f;
    float denom = sum_w + alpha * (float)(vocab_est > 16u ? vocab_est : 256u);
    float p_hat = (w_v + alpha) / denom;
    float surprise_bits = -log2f(fmaxf(1e-6f, p_hat));

    /* Rao-Ballard local dendritic prediction-error update: delta_w_k = lr * (I[k==v] - p_hat_k) */
    if (sum_w > 1e-6f) {
        for (uint32_t i = 0; i < u_node->count; ++i) {
            float pk = u_node->edges[i].weight / denom;
            float target_y = (u_node->edges[i].target == v) ? 1.0f : 0.0f;
            float err = target_y - pk;
            u_node->edges[i].weight = fmaxf(0.01f, u_node->edges[i].weight + lr * err);
        }
    }
    GenSynapse *ev = node_upsert_edge(u_node, v, 0.0f);
    if (ev) {
        if (ev->count == 0) ev->weight = lr * (1.0f - p_hat);
        ev->count++;
    }
    u_node->total_obs++;
    return surprise_bits;
}

float soma_genesis_observe_raw(SomaGenesis *g, const uint16_t *raw_cols, int32_t len) {
    if (!g || !raw_cols || len <= 0) return 0.0f;

    float ep_fe_sum = 0.0f;
    int32_t ep_fe_n = 0;
    uint16_t prev = GEN_BOS;

    for (int32_t i = 0; i < len; ++i) {
        uint16_t c = raw_cols[i];
        if (c >= GEN_RAW_MAX) continue;
        if (c >= GEN_FIRST_RAW) {
            if (g->raw_freq[c] == 0) g->raw_vocab_seen++;
            g->raw_freq[c]++;
            g->total_raw_tokens++;
        }
        float fe = predictive_step_update(&g->l1_nodes[prev], c, g->raw_vocab_seen, 0.55f);
        if (c >= GEN_FIRST_RAW) {
            ep_fe_sum += fe;
            ep_fe_n++;
            g->fe_samples++;
            if (g->fe_samples <= 48u) {
                g->initial_free_energy += (fe - g->initial_free_energy) / (float)g->fe_samples;
            }
            g->rolling_free_energy = 0.96f * g->rolling_free_energy + 0.04f * fe;
        }
        prev = c;
    }
    predictive_step_update(&g->l1_nodes[prev], GEN_EOS, g->raw_vocab_seen, 0.45f);

    /* Extract contiguous raw sub-spans (between control symbols < 4) for surprise/branching morphology */
    int32_t seg_start = 0;
    while (seg_start < len) {
        while (seg_start < len && (raw_cols[seg_start] < GEN_FIRST_RAW || raw_cols[seg_start] >= GEN_RAW_MAX)) {
            seg_start++;
        }
        if (seg_start >= len) break;
        int32_t seg_end = seg_start;
        while (seg_end < len && raw_cols[seg_end] >= GEN_FIRST_RAW && raw_cols[seg_end] < GEN_RAW_MAX) {
            seg_end++;
        }
        int32_t slen = seg_end - seg_start;
        for (int32_t p = 0; p < slen; ++p) {
            uint16_t l_ctx = (seg_start + p > 0) ? raw_cols[seg_start + p - 1] : GEN_BOS;
            for (int n = 2; n <= 6 && (p + n) <= slen; ++n) {
                uint16_t r_ctx = (seg_start + p + n < len) ? raw_cols[seg_start + p + n] : GEN_EOS;
                record_ngram_observation(g, raw_cols + seg_start + p, n, l_ctx, r_ctx);
            }
        }
        seg_start = seg_end;
    }

    return (ep_fe_n > 0) ? (ep_fe_sum / (float)ep_fe_n) : g->rolling_free_energy;
}

typedef struct {
    uint32_t slot_idx;
    float    score;
    float    min_pmi;
    float    variety;
} CandMorph;

static int cmp_cand_morph_desc(const void *a, const void *b) {
    float sa = ((const CandMorph *)a)->score;
    float sb = ((const CandMorph *)b)->score;
    return (sb > sa) - (sb < sa);
}

int32_t soma_genesis_induce_morphology(SomaGenesis *g, uint32_t min_freq, float min_cohesion) {
    if (!g || g->total_raw_tokens < 16) return 0;
    if (min_freq < 2) min_freq = 2;

    const uint32_t max_cands = 32768u;
    CandMorph *cands = (CandMorph *)malloc((size_t)max_cands * sizeof(CandMorph));
    if (!cands) return 0;
    uint32_t cand_n = 0;
    double N_tok = (double)g->total_raw_tokens;

    for (uint32_t idx = 0; idx < GEN_NGRAM_SLOTS; ++idx) {
        const GenNgramSlot *s = &g->ngrams[idx];
        if (s->count < min_freq || s->len < 2 || s->len > 6) continue;

        int v_left  = __builtin_popcountll(s->left_mask);
        int v_right = __builtin_popcountll(s->right_mask);
        /* Harris Dual-Boundary Branching Criterion: true words occur across varied external left & right contexts */
        if (!((v_left >= 2 && v_right >= 2) || (v_left + v_right >= 3 && s->count >= min_freq + 2))) {
            continue;
        }

        /* Kempe / Tanaka-Ishii Internal Branching-Peak Rejection:
         * Reject n-grams that glue a high-frequency operator onto an unrelated noun (ps->count >= 2 * s->count). */
        int straddles_boundary = 0;
        if (s->len >= 3) {
            uint64_t mask = GEN_NGRAM_SLOTS - 1u;
            for (int split = 2; split <= (int)s->len - 1; ++split) {
                uint64_t hp = hash_tokens64(s->tokens, split);
                for (uint32_t pr = 0; pr < 32u; ++pr) {
                    const GenNgramSlot *ps = &g->ngrams[((uint32_t)hp + pr) & mask];
                    if (ps->count == 0) break;
                    if (ps->key_hash == hp && ps->len == (uint8_t)split && u16_equal(ps->tokens, split, s->tokens, split)) {
                        int pv_r = __builtin_popcountll(ps->right_mask);
                        if (pv_r >= 3 && ps->count * 2u >= s->count * 3u + 4u) straddles_boundary = 1;
                        break;
                    }
                }
            }
            for (int split = 1; !straddles_boundary && split <= (int)s->len - 2; ++split) {
                int sl = (int)s->len - split;
                uint64_t hs = hash_tokens64(s->tokens + split, sl);
                for (uint32_t pr = 0; pr < 32u; ++pr) {
                    const GenNgramSlot *ss = &g->ngrams[((uint32_t)hs + pr) & mask];
                    if (ss->count == 0) break;
                    if (ss->key_hash == hs && ss->len == (uint8_t)sl && u16_equal(ss->tokens, sl, s->tokens + split, sl)) {
                        int sv_l = __builtin_popcountll(ss->left_mask);
                        if (sv_l >= 3 && ss->count * 2u >= s->count * 3u + 4u) straddles_boundary = 1;
                        break;
                    }
                }
            }
        }
        if (straddles_boundary) continue;

        /* Internal Surprise-Trough Criterion: EVERY adjacent character pair inside the chunk must have high PMI */
        float worst_pmi = 99.0f;
        for (int k = 0; k + 1 < (int)s->len; ++k) {
            uint16_t pair[2] = { s->tokens[k], s->tokens[k + 1] };
            uint32_t c_pair = lookup_ngram_count(g, pair, 2);
            uint32_t c_a    = g->raw_freq[pair[0]];
            uint32_t c_b    = g->raw_freq[pair[1]];
            if (c_a == 0 || c_b == 0 || c_pair == 0) { worst_pmi = -10.0f; break; }
            float pmi = (float)log2((N_tok * (double)c_pair) / ((double)c_a * (double)c_b));
            if (pmi < worst_pmi) worst_pmi = pmi;
        }
        if (worst_pmi < min_cohesion) continue;

        /* Ensure internal continuation stability (rejects accidental cross-word prefix/suffix glue) */
        uint32_t prefix_cnt = (s->len == 2) ? g->raw_freq[s->tokens[0]] : lookup_ngram_count(g, s->tokens, s->len - 1);
        uint32_t suffix_cnt = (s->len == 2) ? g->raw_freq[s->tokens[1]] : lookup_ngram_count(g, s->tokens + 1, s->len - 1);
        float fwd_stick = (prefix_cnt > 0) ? ((float)s->count / (float)prefix_cnt) : 0.0f;
        float bwd_stick = (suffix_cnt > 0) ? ((float)s->count / (float)suffix_cnt) : 0.0f;
        if (fmaxf(fwd_stick, bwd_stick) < 0.32f) continue;

        float variety = (float)(v_left + v_right);
        float len_bonus = 1.0f + 0.28f * (float)(s->len - 2);
        float sc = worst_pmi * log2f(1.0f + (float)s->count) * (0.7f + 0.18f * variety) * len_bonus;

        if (cand_n < max_cands) {
            cands[cand_n].slot_idx = idx;
            cands[cand_n].score    = sc;
            cands[cand_n].min_pmi  = worst_pmi;
            cands[cand_n].variety  = variety;
            cand_n++;
        }
    }

    if (cand_n > 1) {
        qsort(cands, cand_n, sizeof(CandMorph), cmp_cand_morph_desc);
    }

    /* Sub-fragment Absorption: suppress incomplete substrings (e.g. 'AB' absorbed by 'ABC') */
    int32_t newly_born = 0;
    for (uint32_t i = 0; i < cand_n && g->chunk_count < GEN_MAX_CHUNKS; ++i) {
        GenNgramSlot *si = &g->ngrams[cands[i].slot_idx];
        int absorbed = 0;

        /* Check against already promoted chunks & longer strong candidates */
        for (uint32_t c = 0; c < g->chunk_count; ++c) {
            const GenChunk *ch = &g->chunks[c];
            if (!ch->active) continue;
            if (ch->len == si->len && u16_equal(ch->tokens, ch->len, si->tokens, si->len)) {
                absorbed = 1;
                break;
            }
            if (ch->len > si->len && u16_contains_subspan(ch->tokens, ch->len, si->tokens, si->len)) {
                if ((float)si->count <= 1.32f * (float)ch->freq) {
                    absorbed = 1;
                    break;
                }
            }
        }
        for (uint32_t j = 0; !absorbed && j < cand_n; ++j) {
            if (j == i) continue;
            const GenNgramSlot *sj = &g->ngrams[cands[j].slot_idx];
            if (sj->len > si->len && u16_contains_subspan(sj->tokens, sj->len, si->tokens, si->len)) {
                if ((float)si->count <= 1.32f * (float)sj->count) {
                    absorbed = 1;
                    break;
                }
            }
        }
        if (absorbed) continue;

        /* Also replace any previously promoted shorter sub-chunk that is strictly dominated by this longer word! */
        for (uint32_t c = 0; c < g->chunk_count; ++c) {
            GenChunk *ch = &g->chunks[c];
            if (ch->active && ch->len < si->len &&
                u16_contains_subspan(si->tokens, si->len, ch->tokens, ch->len) &&
                (float)ch->freq <= 1.32f * (float)si->count) {
                ch->active = 0;
            }
        }

        uint32_t cid = g->chunk_count++;
        GenChunk *nc = &g->chunks[cid];
        nc->active           = 1;
        nc->len              = si->len;
        nc->freq             = si->count;
        nc->cohesion_pmi     = cands[i].min_pmi;
        nc->boundary_variety = cands[i].variety;
        memcpy(nc->tokens, si->tokens, (size_t)si->len * sizeof(uint16_t));
        si->promoted = 1;
        newly_born++;
    }

    free(cands);
    return newly_born;
}

int32_t soma_genesis_segment(
    const SomaGenesis *g,
    const uint16_t    *raw_cols,
    int32_t            raw_len,
    uint16_t          *out_macro_syms,
    int32_t            max_out
) {
    if (!g || !raw_cols || !out_macro_syms || raw_len <= 0 || max_out <= 0) return 0;

    /* Viterbi Minimum-Description-Length (MDL) Cortical Segmentation:
     * Maximizes global sequence cohesion while avoiding stranded single-char fragments! */
    int32_t n = (raw_len < GEN_MAX_SEQ_LEN) ? raw_len : GEN_MAX_SEQ_LEN;
    float    dp[GEN_MAX_SEQ_LEN + 1];
    int32_t  back_len[GEN_MAX_SEQ_LEN + 1];
    uint16_t back_sym[GEN_MAX_SEQ_LEN + 1];

    dp[0] = 0.0f;
    for (int32_t i = 1; i <= n; ++i) {
        dp[i]       = -1e9f;
        back_len[i] = 1;
        back_sym[i] = raw_cols[i - 1];
    }

    for (int32_t i = 0; i < n; ++i) {
        if (dp[i] <= -1e8f) continue;
        uint16_t c = raw_cols[i];
        /* Single symbol transition (control symbols free; unchunked raw char incurs MDL singleton cost) */
        float s1 = dp[i] + ((c < GEN_FIRST_RAW || c >= GEN_RAW_MAX) ? 0.0f : -1.2f);
        if (s1 > dp[i + 1]) {
            dp[i + 1]       = s1;
            back_len[i + 1] = 1;
            back_sym[i + 1] = c;
        }
        if (c < GEN_FIRST_RAW || c >= GEN_RAW_MAX) continue;

        /* Multi-character emergent Macro-Column transitions */
        for (uint32_t k = 0; k < g->chunk_count; ++k) {
            const GenChunk *ch = &g->chunks[k];
            if (!ch->active || (i + (int32_t)ch->len) > n) continue;
            if (u16_equal(raw_cols + i, ch->len, ch->tokens, ch->len)) {
                float chunk_gain = (float)ch->len * (3.2f + 0.45f * ch->cohesion_pmi)
                                 + 0.35f * log2f(1.0f + (float)ch->freq);
                float cand = dp[i] + chunk_gain;
                int32_t nxt = i + (int32_t)ch->len;
                if (cand > dp[nxt]) {
                    dp[nxt]       = cand;
                    back_len[nxt] = ch->len;
                    back_sym[nxt] = (uint16_t)(GEN_RAW_MAX + k);
                }
            }
        }
    }

    uint16_t rev[GEN_MAX_SEQ_LEN];
    int32_t rn = 0;
    int32_t cur = n;
    while (cur > 0 && rn < GEN_MAX_SEQ_LEN) {
        rev[rn++] = back_sym[cur];
        cur -= back_len[cur];
    }
    int32_t out_n = 0;
    for (int32_t j = rn - 1; j >= 0 && out_n < max_out; --j) {
        out_macro_syms[out_n++] = rev[j];
    }
    return out_n;
}

int32_t soma_genesis_expand(
    const SomaGenesis *g,
    const uint16_t    *macro_syms,
    int32_t            macro_len,
    uint16_t          *out_raw_cols,
    int32_t            max_out
) {
    if (!g || !macro_syms || !out_raw_cols || macro_len <= 0 || max_out <= 0) return 0;
    int32_t out_n = 0;
    for (int32_t i = 0; i < macro_len && out_n < max_out; ++i) {
        uint16_t sym = macro_syms[i];
        if (sym >= GEN_RAW_MAX && (uint32_t)(sym - GEN_RAW_MAX) < g->chunk_count) {
            const GenChunk *ch = &g->chunks[sym - GEN_RAW_MAX];
            for (uint8_t k = 0; k < ch->len && out_n < max_out; ++k) {
                out_raw_cols[out_n++] = ch->tokens[k];
            }
        } else if (sym == GEN_SEP || (sym >= GEN_FIRST_RAW && sym < GEN_RAW_MAX)) {
            out_raw_cols[out_n++] = sym;
        }
    }
    return out_n;
}

/* =========================================================================
 * LAYER 3 & 4: POSITIONAL SYNTACTIC SIGNATURES, RAO-BALLARD CAUSAL WORLD
 * MODEL (WITH KAMIN BLOCKING), AND ACTIVE INFERENCE
 * ========================================================================= */

static void add_positional_ternary_sig(float *vec32, uint32_t ctx_sym, float gain) {
    uint32_t seed = mix_sym32(ctx_sym + 0x9E3779B9u);
    for (int t = 0; t < 12; ++t) {
        seed = mix_sym32(seed + (uint32_t)t * 17u);
        uint32_t d = ((uint32_t)(t * 2) + (seed & 7u)) & 31u;
        vec32[d] += (seed & 0x100u) ? gain : -gain;
    }
}

static inline uint64_t hash_canonical_pair64(uint16_t u1, uint16_t u2) {
    uint16_t p[2];
    p[0] = (u1 < u2) ? u1 : u2;
    p[1] = (u1 < u2) ? u2 : u1;
    return hash_tokens64(p, 2);
}

static int sort_unique_u16(const uint16_t *in, int n, uint16_t *out, int max_out) {
    int k = 0;
    for (int i = 0; i < n; ++i) {
        uint16_t v = in[i];
        int dup = 0;
        for (int j = 0; j < k; ++j) {
            if (out[j] == v) { dup = 1; break; }
        }
        if (!dup && k < max_out) {
            int pos = k;
            while (pos > 0 && out[pos - 1] > v) {
                out[pos] = out[pos - 1];
                pos--;
            }
            out[pos] = v;
            k++;
        }
    }
    return k;
}

static inline void record_subset_exposure(SomaGenesis *g, const uint16_t *sorted_syms, int k) {
    if (k < 1 || k > GEN_MAX_CONJ_ARITY) return;
    uint32_t idx = (uint32_t)(hash_tokens64(sorted_syms, k) & (uint64_t)(GEN_SUBSET_OBS_SLOTS - 1u));
    if (g->subset_obs[idx] < 65000u) g->subset_obs[idx]++;
}

static inline uint16_t lookup_subset_exposure(const SomaGenesis *g, const uint16_t *sorted_syms, int k) {
    if (k < 1 || k > GEN_MAX_CONJ_ARITY) return 0u;
    if (k == 1) return g->sym_solo_obs[sorted_syms[0]];
    uint32_t idx = (uint32_t)(hash_tokens64(sorted_syms, k) & (uint64_t)(GEN_SUBSET_OBS_SLOTS - 1u));
    return g->subset_obs[idx];
}

static const GenConjunct* find_conjunct_tuple_const(
    const SomaGenesis *g,
    const uint16_t    *sorted_syms,
    int                arity,
    uint16_t           target
) {
    if (arity < 2 || arity > GEN_MAX_CONJ_ARITY) return NULL;
    for (uint32_t i = 0; i < g->conjunct_count; ++i) {
        const GenConjunct *cj = &g->conjuncts[i];
        if (cj->active && cj->arity == (uint8_t)arity && cj->target == target &&
            u16_equal(cj->syms, arity, sorted_syms, arity)) {
            return cj;
        }
    }
    return NULL;
}

static GenConjunct* upsert_conjunct_tuple(
    SomaGenesis    *g,
    const uint16_t *sorted_syms,
    int             arity,
    uint16_t        target
) {
    if (arity < 2 || arity > GEN_MAX_CONJ_ARITY) return NULL;
    int32_t free_slot = -1;
    for (uint32_t i = 0; i < g->conjunct_count; ++i) {
        GenConjunct *cj = &g->conjuncts[i];
        if (cj->active && cj->arity == (uint8_t)arity && cj->target == target &&
            u16_equal(cj->syms, arity, sorted_syms, arity)) {
            return cj;
        }
        if (!cj->active && free_slot < 0) free_slot = (int32_t)i;
    }
    uint32_t idx = 0;
    if (free_slot >= 0) {
        idx = (uint32_t)free_slot;
    } else if (g->conjunct_count < GEN_MAX_CONJUNCTS) {
        idx = g->conjunct_count++;
    } else {
        return NULL;
    }
    GenConjunct *nc = &g->conjuncts[idx];
    memset(nc, 0, sizeof(GenConjunct));
    nc->active = 1;
    nc->arity  = (uint8_t)arity;
    memcpy(nc->syms, sorted_syms, (size_t)arity * sizeof(uint16_t));
    nc->target = target;
    return nc;
}

/* Evaluate exact or semi-lexical role-generalized k-ary NMDA coincidence weight W(q[0..k-1] -> target) */
static float eval_tuple_conjunctive_weight(
    const SomaGenesis *g,
    const uint16_t    *raw_syms,
    int                arity,
    uint16_t           target
) {
    if (arity < 2 || arity > GEN_MAX_CONJ_ARITY) return 0.0f;
    uint16_t q[GEN_MAX_CONJ_ARITY];
    int k = sort_unique_u16(raw_syms, arity, q, GEN_MAX_CONJ_ARITY);
    if (k != arity) return 0.0f;
    for (int i = 0; i < k; ++i) {
        if (q[i] < GEN_FIRST_RAW || q[i] >= GEN_TOTAL_SYMS) return 0.0f;
    }

    const GenConjunct *exact = find_conjunct_tuple_const(g, q, k, target);
    if (exact) return exact->weight;

    /* Defeasible Semi-Lexical Role-Generalized k-ary NMDA Transfer:
     * Only applies if this exact k-tuple has never been empirically tested & falsified! */
    if (lookup_subset_exposure(g, q, k) > 0u) return 0.0f;
    if (k == 2 && g->proto_obs[hash_canonical_pair64(q[0], q[1]) & 255u] > 0u) return 0.0f;

    float best_role_w = 0.0f;
    for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
        const GenConjunct *cj = &g->conjuncts[ci];
        if (!cj->active || cj->arity != (uint8_t)k || cj->target != target || cj->weight < 0.38f) continue;

        int exact_matches = 0;
        uint16_t cj_diff = 0;
        for (int m = 0; m < k; ++m) {
            int in_q = 0;
            for (int n = 0; n < k; ++n) {
                if (cj->syms[m] == q[n]) { in_q = 1; break; }
            }
            if (in_q) exact_matches++;
            else cj_diff = cj->syms[m];
        }
        if (exact_matches != k - 1) continue;

        uint16_t q_diff = 0;
        for (int n = 0; n < k; ++n) {
            int in_cj = 0;
            for (int m = 0; m < k; ++m) {
                if (q[n] == cj->syms[m]) { in_cj = 1; break; }
            }
            if (!in_cj) { q_diff = q[n]; break; }
        }
        if (q_diff > 0 && cj_diff > 0 &&
            g->sym_role[q_diff] >= 0 && g->sym_role[q_diff] == g->sym_role[cj_diff]) {
            float rw = 0.76f * cj->weight;
            if (rw > best_role_w) best_role_w = rw;
        }
    }
    return best_role_w;
}

static float eval_pair_conjunctive_weight(
    const SomaGenesis *g,
    uint16_t           u1,
    uint16_t           u2,
    uint16_t           target
) {
    uint16_t p[2] = { u1, u2 };
    return eval_tuple_conjunctive_weight(g, p, 2, target);
}

static int conjunct_is_subset_of(const GenConjunct *cj, const uint16_t *xs, int nx, uint16_t exclude_tgt) {
    if (!cj->active || cj->arity < 2 || cj->arity > GEN_MAX_CONJ_ARITY) return 0;
    for (uint8_t m = 0; m < cj->arity; ++m) {
        uint16_t s = cj->syms[m];
        if (s == exclude_tgt) return 0;
        int found = 0;
        for (int i = 0; i < nx; ++i) {
            if (xs[i] == s) { found = 1; break; }
        }
        if (!found) return 0;
    }
    return 1;
}

/* Core Rao-Ballard Local Prediction-Error World-Model Plasticity (explains away known causes -> Kamin Blocking!) */
static float update_world_predictive_coding(
    SomaGenesis    *g,
    const uint16_t *x_syms,
    int             x_len,
    const uint16_t *y_syms,
    int             y_len,
    float           lr_pos,
    float           lr_ext
) {
    if (x_len <= 0 || y_len <= 0) return 0.0f;

    /* Filter to distinct active Macro-Column content/state symbols (ignore unchunked L1 single chars when L2 chunks exist!) */
    uint16_t min_content_sym = (g->chunk_count > 4u) ? GEN_RAW_MAX : GEN_FIRST_RAW;
    uint16_t xs[24];
    int nx = 0;
    for (int i = 0; i < x_len && nx < 24; ++i) {
        uint16_t u = x_syms[i];
        if (u < min_content_sym || u >= GEN_TOTAL_SYMS || g->sym_is_operator[u]) continue;
        int dup = 0;
        for (int k = 0; k < nx; ++k) if (xs[k] == u) { dup = 1; break; }
        if (!dup) xs[nx++] = u;
    }
    uint16_t ys[24];
    int ny = 0;
    for (int j = 0; j < y_len && ny < 24; ++j) {
        uint16_t v = y_syms[j];
        if (v < min_content_sym || v >= GEN_TOTAL_SYMS || g->sym_is_operator[v]) continue;
        int dup = 0;
        for (int k = 0; k < ny; ++k) if (ys[k] == v) { dup = 1; break; }
        if (!dup) ys[ny++] = v;
    }
    if (nx == 0 || ny == 0) return 0.0f;

    /* Record empirical action/state trial exposure (solo, k-subset Occam table, and protocol hash!) */
    for (int i = 0; i < nx; ++i) {
        g->world_pc[xs[i]].total_obs++;
    }
    if (nx == 1 && g->sym_solo_obs[xs[0]] < 65000u) {
        g->sym_solo_obs[xs[0]]++;
    }
    uint16_t xs_sorted[24];
    int nx_sorted = sort_unique_u16(xs, nx, xs_sorted, 24);
    if (nx_sorted >= 1 && nx_sorted <= GEN_MAX_CONJ_ARITY) {
        record_subset_exposure(g, xs_sorted, nx_sorted);
    }
    uint64_t ph = (nx == 2) ? hash_canonical_pair64(xs[0], xs[1]) : hash_tokens64(xs_sorted, nx_sorted);
    g->proto_obs[ph & 255u]++;

    /* 1. Naive Hebbian Co-occurrence Baseline (blind to collective prediction error!) */
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            if (xs[i] == ys[j]) continue;
            GenSynapse *he = node_upsert_edge(&g->world_heb[xs[i]], ys[j], 0.0f);
            if (he) {
                he->weight = fminf(1.0f, he->weight + 0.35f * (1.0f - he->weight));
                he->count++;
            }
        }
    }

    /* 2. Collect union of observed outcomes Y and currently predicted outcomes from X (unary + k-ary NMDA conjuncts) */
    uint16_t targets[64];
    uint8_t  is_obs[64];
    int nt = 0;
    for (int j = 0; j < ny && nt < 64; ++j) {
        targets[nt] = ys[j];
        is_obs[nt]  = 1;
        nt++;
    }
    for (int i = 0; i < nx; ++i) {
        const GenNode *nd = &g->world_pc[xs[i]];
        for (uint32_t e = 0; e < nd->count && nt < 64; ++e) {
            uint16_t cand_t = (uint16_t)nd->edges[e].target;
            if (nd->edges[e].weight < 0.08f) continue;
            int exists = 0;
            for (int k = 0; k < nt; ++k) if (targets[k] == cand_t) { exists = 1; break; }
            if (!exists) {
                targets[nt] = cand_t;
                is_obs[nt]  = 0;
                nt++;
            }
        }
    }
    if (nx >= 2) {
        for (uint32_t ci = 0; ci < g->conjunct_count && nt < 64; ++ci) {
            const GenConjunct *cj = &g->conjuncts[ci];
            if (!cj->active || cj->weight < 0.08f) continue;
            if (!conjunct_is_subset_of(cj, xs, nx, 0)) continue;
            int exists = 0;
            for (int k = 0; k < nt; ++k) if (targets[k] == cj->target) { exists = 1; break; }
            if (!exists) {
                targets[nt] = cj->target;
                is_obs[nt]  = 0;
                nt++;
            }
        }
    }

    /* 3. Compute collective dendritic prediction y_hat_t = max(0, sum_unary + sum_kary_NMDA) & apply local signed error! */
    float mean_abs_err = 0.0f;
    float inv_nx = 1.0f / (float)nx;
    for (int t = 0; t < nt; ++t) {
        uint16_t tgt = targets[t];
        float raw_sum = 0.0f;
        float conj_sum = 0.0f;
        int anchored_excitators = 0;
        int anchored_lower_conj = 0;
        for (int i = 0; i < nx; ++i) {
            if (xs[i] == tgt) continue;
            const GenSynapse *se = node_find_edge_const(&g->world_pc[xs[i]], tgt);
            if (se) {
                raw_sum += se->weight;
                if (se->weight >= 0.55f && se->count >= 4u) anchored_excitators++;
            }
        }
        if (nx >= 2) {
            for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
                const GenConjunct *cj = &g->conjuncts[ci];
                if (cj->target != tgt) continue;
                if (conjunct_is_subset_of(cj, xs, nx, tgt)) {
                    conj_sum += cj->weight;
                    if (cj->arity < (uint8_t)nx_sorted && cj->weight >= 0.55f) anchored_lower_conj++;
                }
            }
        }
        float y_hat = fmaxf(0.0f, fminf(1.2f, raw_sum + conj_sum));
        float y_true = is_obs[t] ? 1.0f : 0.0f;
        float err = y_true - y_hat;
        mean_abs_err += fabsf(err);

        if (is_obs[t] && err > 0.01f) {
            int handled_kary = 0;
            /* 3A. Higher-Order k-ary (k = 3 or 4) Dendritic NMDA Triad/Tetrad Recruitment:
             * Recruits arity-k clause ONLY when all k subsets of size (k-1) have been empirically observed (>= 2 trials)
             * without explaining tgt (Occam's Razor + Higher-Order Kamin Blocking of innocent bystanders)! */
            uint16_t cand_tup[GEN_MAX_CONJ_ARITY];
            int k_eff = 0;
            if (nx_sorted >= 3 && nx_sorted <= GEN_MAX_CONJ_ARITY && anchored_excitators == 0 && anchored_lower_conj == 0) {
                for (int i = 0; i < nx_sorted && k_eff < GEN_MAX_CONJ_ARITY; ++i) {
                    if (xs_sorted[i] != tgt) cand_tup[k_eff++] = xs_sorted[i];
                }
            }
            if (k_eff >= 3 && k_eff <= GEN_MAX_CONJ_ARITY) {
                const GenConjunct *ex_hi = find_conjunct_tuple_const(g, cand_tup, k_eff, tgt);
                int all_sub_tested_benign = 1;
                if (!ex_hi) {
                    if (raw_sum >= 0.35f) all_sub_tested_benign = 0;
                    for (int drop = 0; drop < k_eff && all_sub_tested_benign; ++drop) {
                        uint16_t sub_tup[GEN_MAX_CONJ_ARITY];
                        int sk = 0;
                        for (int m = 0; m < k_eff; ++m) {
                            if (m != drop) sub_tup[sk++] = cand_tup[m];
                        }
                        if (lookup_subset_exposure(g, sub_tup, sk) < 2u) {
                            all_sub_tested_benign = 0;
                            break;
                        }
                        const GenConjunct *sub_cj = find_conjunct_tuple_const(g, sub_tup, sk, tgt);
                        if (sub_cj && sub_cj->weight >= 0.32f) {
                            all_sub_tested_benign = 0;
                            break;
                        }
                    }
                }
                if (ex_hi != NULL || all_sub_tested_benign) {
                    GenConjunct *hcj = upsert_conjunct_tuple(g, cand_tup, k_eff, tgt);
                    if (hcj) {
                        hcj->weight = fminf(1.0f, hcj->weight + lr_pos * err);
                        hcj->count++;
                    }
                    /* Suppress weak lower-order unary & sub-clause leakage */
                    for (int m = 0; m < k_eff; ++m) {
                        GenNode *nd = &g->world_pc[cand_tup[m]];
                        for (uint32_t e = 0; e < nd->count; ) {
                            if (nd->edges[e].target == tgt && nd->edges[e].weight > 0.0f && nd->edges[e].weight < 0.35f) {
                                nd->edges[e].weight *= 0.45f;
                                if (nd->edges[e].weight < 0.04f) { nd->edges[e] = nd->edges[--nd->count]; continue; }
                            }
                            ++e;
                        }
                    }
                    for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
                        GenConjunct *lcj = &g->conjuncts[ci];
                        if (lcj->active && lcj->target == tgt && lcj->arity < (uint8_t)k_eff &&
                            lcj->weight < 0.35f && conjunct_is_subset_of(lcj, cand_tup, k_eff, tgt)) {
                            lcj->weight *= 0.45f;
                            if (lcj->weight < 0.05f) { lcj->active = 0; lcj->weight = 0.0f; }
                        }
                    }
                    handled_kary = 1;
                }
            }

            if (!handled_kary) {
                /* 3B. Pairwise 2-ary Dendritic NMDA Coincidence Recruitment (Rescorla Positive Patterning / XOR) */
                uint16_t nmda_a[16], nmda_b[16];
                int n_nmda = 0;
                if (nx >= 2 && anchored_excitators == 0 && anchored_lower_conj == 0) {
                    for (int i = 0; i < nx && n_nmda < 16; ++i) {
                        for (int j = i + 1; j < nx && n_nmda < 16; ++j) {
                            uint16_t ua = xs[i], ub = xs[j];
                            if (ua == tgt || ub == tgt) continue;
                            uint16_t p_ab[2];
                            p_ab[0] = (ua < ub) ? ua : ub;
                            p_ab[1] = (ua < ub) ? ub : ua;
                            const GenConjunct *ex_cj = find_conjunct_tuple_const(g, p_ab, 2, tgt);
                            const GenSynapse *sa = node_find_edge_const(&g->world_pc[ua], tgt);
                            const GenSynapse *sb = node_find_edge_const(&g->world_pc[ub], tgt);
                            float wa = sa ? sa->weight : 0.0f;
                            float wb = sb ? sb->weight : 0.0f;
                            if (ex_cj != NULL ||
                                (g->sym_solo_obs[ua] >= 2u && g->sym_solo_obs[ub] >= 2u && wa < 0.32f && wb < 0.32f)) {
                                nmda_a[n_nmda] = p_ab[0];
                                nmda_b[n_nmda] = p_ab[1];
                                n_nmda++;
                            }
                        }
                    }
                }
                if (n_nmda > 0) {
                    float c_gain = lr_pos / (float)n_nmda;
                    for (int k = 0; k < n_nmda; ++k) {
                        uint16_t p_ab[2] = { nmda_a[k], nmda_b[k] };
                        GenConjunct *cj = upsert_conjunct_tuple(g, p_ab, 2, tgt);
                        if (cj) {
                            cj->weight = fminf(1.0f, cj->weight + c_gain * err);
                            cj->count++;
                        }
                        for (int pi = 0; pi < 2; ++pi) {
                            GenNode *nd = &g->world_pc[p_ab[pi]];
                            for (uint32_t e = 0; e < nd->count; ) {
                                if (nd->edges[e].target == tgt && nd->edges[e].weight > 0.0f && nd->edges[e].weight < 0.32f) {
                                    nd->edges[e].weight *= 0.45f;
                                    if (nd->edges[e].weight < 0.04f) {
                                        nd->edges[e] = nd->edges[--nd->count];
                                        continue;
                                    }
                                }
                                ++e;
                            }
                        }
                    }
                } else {
                    for (int i = 0; i < nx; ++i) {
                        if (xs[i] == tgt) continue;
                        GenSynapse *se = node_upsert_edge(&g->world_pc[xs[i]], tgt, 0.0f);
                        if (se) {
                            float gain = lr_pos * inv_nx;
                            if (se->weight < 0.0f && se->count <= 3u) {
                                se->weight = fmaxf(0.0f, se->weight + 2.2f * gain * err);
                            } else {
                                se->weight = fminf(1.0f, se->weight + gain * err);
                            }
                            se->count++;
                        }
                    }
                }
            }
        } else if (!is_obs[t] && y_hat > 0.12f) {
            /* Counterfactual extinction on active k-ary NMDA conjuncts if compound failed to produce tgt */
            if (nx >= 2 && conj_sum > 0.05f) {
                for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
                    GenConjunct *cj = &g->conjuncts[ci];
                    if (cj->active && cj->target == tgt && conjunct_is_subset_of(cj, xs, nx, tgt)) {
                        cj->weight += lr_ext * err;
                        if (cj->weight < 0.05f) {
                            cj->active = 0;
                            cj->weight = 0.0f;
                        }
                    }
                }
            }
            /* Outcome predicted by unary X failed to happen (err < 0):
             * - If nx >= 2 and an armored solo excitator A is present alongside modulator B, B acquires GABAergic inhibition (W < 0)!
             * - Otherwise (solo counterfactual extinction), the unconfirmed excitator decays toward 0 and is pruned! */
            if (raw_sum > 0.08f) {
                if (nx >= 2 && anchored_excitators > 0) {
                    for (int i = 0; i < nx; ++i) {
                        if (xs[i] == tgt) continue;
                        GenSynapse *existing = node_find_edge(&g->world_pc[xs[i]], tgt);
                        if (existing && existing->weight >= 0.55f && existing->count >= 4u) {
                            /* Armored primary cause resists erasure during compound inhibition trial */
                            existing->weight = fmaxf(0.45f, existing->weight + 0.04f * lr_ext * err);
                        } else {
                            /* Conditioned Inhibitor B grows GABAergic negative synapse W(B -> tgt) < 0! */
                            GenSynapse *inh = node_upsert_edge(&g->world_pc[xs[i]], tgt, 0.0f);
                            if (inh) {
                                inh->weight = fmaxf(-1.0f, inh->weight + 0.85f * lr_ext * err);
                                inh->count++;
                            }
                        }
                    }
                } else {
                    for (int i = 0; i < nx; ++i) {
                        GenNode *nd = &g->world_pc[xs[i]];
                        for (uint32_t e = 0; e < nd->count; ) {
                            if (nd->edges[e].target == tgt) {
                                nd->edges[e].weight += lr_ext * inv_nx * err;
                                if (fabsf(nd->edges[e].weight) < 0.04f) {
                                    nd->edges[e] = nd->edges[--nd->count];
                                    continue;
                                }
                            }
                            ++e;
                        }
                    }
                }
            }
        }
    }

    return (nt > 0) ? (mean_abs_err / (float)nt) : 0.0f;
}

void soma_genesis_experience_episode(
    SomaGenesis    *g,
    const uint16_t *raw_cols,
    int32_t         raw_len,
    float           valence,
    int32_t         is_interrogative
) {
    if (!g || !raw_cols || raw_len <= 0) return;

    uint16_t macros[GEN_MAX_SEQ_LEN];
    int32_t mlen = soma_genesis_segment(g, raw_cols, raw_len, macros, GEN_MAX_SEQ_LEN);
    if (mlen <= 0) return;

    /* Syntactic Bootstrapping (1-Shot Residual Word Neurogenesis):
     * Once a foundational chunk lexicon exists (chunk_count >= 8), any 2..6 raw-token residual island
     * flanked on BOTH sides by known chunks or episode boundaries (BOS / SEP / EOS) in a declarative
     * conditioning episode (sep_pos > 0) is immediately recruited as a new Macro-Column word! */
    int has_sep_tok = 0;
    int32_t raw_after_sep = 0;
    for (int32_t i = 0; i < raw_len; ++i) {
        if (raw_cols[i] == GEN_SEP) {
            has_sep_tok = 1;
            raw_after_sep = raw_len - (i + 1);
            break;
        }
    }
    if (!is_interrogative && has_sep_tok && raw_after_sep >= 2 && raw_after_sep <= 11 &&
        g->chunk_count >= 8u && g->chunk_count < GEN_MAX_CHUNKS) {
        int born_residual = 0;
        int32_t i = 0;
        while (i < mlen && g->chunk_count < GEN_MAX_CHUNKS) {
            if (macros[i] >= GEN_FIRST_RAW && macros[i] < GEN_RAW_MAX) {
                int32_t rs = i;
                while (i < mlen && macros[i] >= GEN_FIRST_RAW && macros[i] < GEN_RAW_MAX) i++;
                int32_t rlen = i - rs;
                int left_anchored  = (rs == 0 || macros[rs - 1] == GEN_SEP || macros[rs - 1] >= GEN_RAW_MAX);
                int right_anchored = (i == mlen || macros[i] == GEN_SEP || macros[i] >= GEN_RAW_MAX);
                if (rlen >= 2 && rlen <= 6 && left_anchored && right_anchored) {
                    int exists = 0;
                    for (uint32_t c = 0; c < g->chunk_count; ++c) {
                        if (g->chunks[c].active && g->chunks[c].len == (uint8_t)rlen &&
                            u16_equal(g->chunks[c].tokens, rlen, macros + rs, rlen)) {
                            exists = 1;
                            break;
                        }
                    }
                    if (!exists) {
                        GenChunk *nc = &g->chunks[g->chunk_count++];
                        nc->active           = 1;
                        nc->len              = (uint8_t)rlen;
                        nc->freq             = 2;
                        nc->cohesion_pmi     = 3.2f;
                        nc->boundary_variety = 2.0f;
                        memcpy(nc->tokens, macros + rs, (size_t)rlen * sizeof(uint16_t));
                        born_residual++;
                    }
                }
            } else {
                i++;
            }
        }
        if (born_residual > 0) {
            mlen = soma_genesis_segment(g, raw_cols, raw_len, macros, GEN_MAX_SEQ_LEN);
            if (mlen <= 0) return;
        }
    }

    int32_t sep_pos = -1;
    uint16_t prev = GEN_BOS;
    for (int32_t i = 0; i < mlen; ++i) {
        uint16_t u = macros[i];
        if (u == GEN_SEP) {
            if (sep_pos < 0) sep_pos = i;
            prev = GEN_SEP;
            continue;
        }
        if (u < GEN_FIRST_RAW || u >= GEN_TOTAL_SYMS) continue;

        g->sym_freq[u]++;
        uint16_t l_ctx = (i > 0) ? macros[i - 1] : GEN_BOS;
        uint16_t r_ctx = (i + 1 < mlen) ? macros[i + 1] : GEN_EOS;
        g->sym_left_mask[u]  |= (1ULL << (mix_sym32(l_ctx) & 63u));
        g->sym_right_mask[u] |= (1ULL << (mix_sym32(r_ctx) & 63u));

        /* Build 64-D positional left/right context vector:
         * Downweight universal BOS/EOS/SEP boundaries (0.10) and high-entropy functional operators (0.20)
         * via cortical habituation so domain-specific lexical predicates cleanly separate semantic equivalence classes! */
        float *pv = g->pos_vecs + ((size_t)u * GEN_POS_DIM);
        float lw = (l_ctx < GEN_FIRST_RAW) ? 0.10f : (g->sym_is_operator[l_ctx] ? 0.20f : 1.0f);
        float rw = (r_ctx < GEN_FIRST_RAW) ? 0.10f : (g->sym_is_operator[r_ctx] ? 0.20f : 1.0f);
        add_positional_ternary_sig(pv, l_ctx, lw);
        add_positional_ternary_sig(pv + 32, r_ctx, rw);
        if (i >= 2 && macros[i - 2] >= GEN_FIRST_RAW) {
            float l2w = g->sym_is_operator[macros[i - 2]] ? 0.10f : 0.45f;
            add_positional_ternary_sig(pv, macros[i - 2], l2w);
        }
        if (i + 2 < mlen && macros[i + 2] >= GEN_FIRST_RAW) {
            float r2w = g->sym_is_operator[macros[i + 2]] ? 0.10f : 0.45f;
            add_positional_ternary_sig(pv + 32, macros[i + 2], r2w);
        }

        /* Pre-detect high-branching ungrounded syntactic operators live */
        int live_vl = __builtin_popcountll(g->sym_left_mask[u]);
        int live_vr = __builtin_popcountll(g->sym_right_mask[u]);
        if (!g->sym_grounded[u] && g->sym_freq[u] >= 5 &&
            ((live_vl >= 3 && live_vr >= 3) || live_vr >= 5 || live_vl >= 5)) {
            g->sym_is_operator[u] = 1;
            g->sym_valence[u]     = 0.0f;
        }

        predictive_step_update(&g->l2_seq[prev], u, g->raw_vocab_seen + g->chunk_count, 0.50f);
        prev = u;
    }
    predictive_step_update(&g->l2_seq[prev], GEN_EOS, g->raw_vocab_seen + g->chunk_count, 0.45f);

    /* Mark standalone conditioning subject (sep_pos == 1) as a grounded physical/conceptual entity! */
    if (sep_pos == 1 && macros[0] >= GEN_FIRST_RAW && macros[0] < GEN_TOTAL_SYMS) {
        g->sym_grounded[macros[0]]    = 1;
        g->sym_is_operator[macros[0]] = 0;
    }

    /* Interoceptive Rescorla-Wagner valence update + Rao-Ballard world-model transition learning:
     * Direct state-transition episodes (rhs_len <= 3 and !is_interrogative) update physical causal matrix world_pc,
     * whereas longer multi-clause discourse episodes train L3 syntactic roles & Broca skeletons without spurious cross-clause shortcuts! */
    if (sep_pos > 0 && sep_pos + 1 < mlen && !is_interrogative) {
        int32_t rhs_len = mlen - (sep_pos + 1);
        if (rhs_len <= 3) {
            /* The terminal outcome state in a short causal transition is also a grounded state entity */
            uint16_t out_state = macros[mlen - 1];
            if (out_state >= GEN_FIRST_RAW && out_state < GEN_TOTAL_SYMS) {
                g->sym_grounded[out_state]    = 1;
                g->sym_is_operator[out_state] = 0;
            }
            int32_t x_off = 0;
            if (sep_pos == 2 && !g->sym_grounded[macros[0]] && g->sym_freq[macros[0]] >= 4 &&
                g->world_pc[macros[0]].count == 0 && macros[1] >= GEN_RAW_MAX) {
                x_off = 1;
            }
            if (x_off == 1) {
                g->sym_grounded[macros[1]]    = 1;
                g->sym_is_operator[macros[1]] = 0;
            }
            update_world_predictive_coding(
                g,
                macros + x_off, sep_pos - x_off,
                macros + sep_pos + 1, rhs_len,
                0.52f, 0.44f
            );
            /* Only terminal outcomes (no outgoing causal hops) absorb raw episode valence; intermediate mediators stay neutral! */
            if (fabsf(valence) > 0.02f && out_state >= GEN_FIRST_RAW && out_state < GEN_TOTAL_SYMS &&
                g->world_pc[out_state].count == 0) {
                g->sym_valence[out_state] += 0.40f * (valence - g->sym_valence[out_state]);
            }
        }
    } else if (sep_pos < 0 && fabsf(valence) > 0.02f && mlen <= 5) {
        uint16_t focal = macros[mlen - 1];
        if (focal >= GEN_FIRST_RAW && focal < GEN_TOTAL_SYMS) {
            g->sym_grounded[focal]    = 1;
            g->sym_is_operator[focal] = 0;
            g->sym_valence[focal] += 0.35f * (valence - g->sym_valence[focal]);
        }
    }

    uint32_t ep_slot = 0;
    if (g->episode_count < GEN_MAX_STORED_EPS) {
        ep_slot = g->episode_count++;
    } else {
        /* Reservoir ring replacement: preserve multi-clause valence/interrogative discourse episodes! */
        uint32_t tries = 0;
        while (tries < 64u) {
            uint32_t cand_idx = (g->episode_write_cursor++) % GEN_MAX_STORED_EPS;
            const GenStoredEp *old = &g->episodes[cand_idx];
            if (!old->is_interrogative && fabsf(old->valence) < 0.25f && old->sep_idx < 0) {
                ep_slot = cand_idx;
                break;
            }
            ep_slot = cand_idx;
            tries++;
        }
    }
    {
        GenStoredEp *ep = &g->episodes[ep_slot];
        int32_t copy_n = (mlen < GEN_EP_MAX_MACROS) ? mlen : GEN_EP_MAX_MACROS;
        memcpy(ep->syms, macros, (size_t)copy_n * sizeof(uint16_t));
        ep->len              = (uint8_t)copy_n;
        ep->sep_idx          = (sep_pos < copy_n) ? (int8_t)sep_pos : -1;
        ep->is_interrogative = (uint8_t)(is_interrogative ? 1 : 0);
        ep->valence          = valence;
    }
    g->total_experiences++;
}

static void ensure_grounded_entity_chunk(SomaGenesis *g, const uint16_t *raw, int32_t len) {
    if (!g || !raw || len < 2 || len > 6 || g->chunk_count < 8u || g->chunk_count >= GEN_MAX_CHUNKS) {
        return;
    }
    for (int32_t i = 0; i < len; ++i) {
        if (raw[i] < GEN_FIRST_RAW || raw[i] >= GEN_RAW_MAX) return;
    }
    uint16_t seg[12];
    int32_t sn = soma_genesis_segment(g, raw, len, seg, 12);
    if (sn == 1 && seg[0] >= GEN_RAW_MAX) return;
    for (int32_t i = 0; i < sn; ++i) {
        if (seg[i] >= GEN_RAW_MAX) return;
    }
    for (uint32_t c = 0; c < g->chunk_count; ++c) {
        if (g->chunks[c].active && g->chunks[c].len == (uint8_t)len &&
            u16_equal(g->chunks[c].tokens, len, raw, len)) {
            return;
        }
    }
    GenChunk *nc = &g->chunks[g->chunk_count++];
    nc->active           = 1;
    nc->len              = (uint8_t)len;
    nc->freq             = 2;
    nc->cohesion_pmi     = 3.0f;
    nc->boundary_variety = 2.0f;
    memcpy(nc->tokens, raw, (size_t)len * sizeof(uint16_t));
}

float soma_genesis_env_step(
    SomaGenesis    *g,
    const uint16_t *state_raw,
    int32_t         state_len,
    const uint16_t *action_raw,
    int32_t         action_len,
    const uint16_t *outcome_raw,
    int32_t         outcome_len,
    float           valence
) {
    if (!g) return 0.0f;
    ensure_grounded_entity_chunk(g, state_raw, state_len);
    ensure_grounded_entity_chunk(g, action_raw, action_len);
    ensure_grounded_entity_chunk(g, outcome_raw, outcome_len);
    uint16_t xa[48];
    int32_t n_xa = 0;
    if (state_raw && state_len > 0) {
        n_xa += soma_genesis_segment(g, state_raw, state_len, xa, 28);
    }
    if (action_raw && action_len > 0 && n_xa < 44) {
        n_xa += soma_genesis_segment(g, action_raw, action_len, xa + n_xa, 48 - n_xa);
    }
    uint16_t yo[28];
    int32_t n_yo = 0;
    if (outcome_raw && outcome_len > 0) {
        n_yo = soma_genesis_segment(g, outcome_raw, outcome_len, yo, 28);
    }

    for (int32_t i = 0; i < n_xa; ++i) {
        if (xa[i] >= GEN_FIRST_RAW && xa[i] < GEN_TOTAL_SYMS) {
            g->sym_freq[xa[i]]++;
            g->sym_grounded[xa[i]]    = 1;
            g->sym_is_operator[xa[i]] = 0;
        }
    }
    for (int32_t j = 0; j < n_yo; ++j) {
        uint16_t v = yo[j];
        if (v >= GEN_FIRST_RAW && v < GEN_TOTAL_SYMS) {
            g->sym_freq[v]++;
            g->sym_grounded[v]    = 1;
            g->sym_is_operator[v] = 0;
            if (fabsf(valence) > 0.01f) {
                g->sym_valence[v] += 0.42f * (valence - g->sym_valence[v]);
            }
        }
    }
    g->total_experiences++;
    return update_world_predictive_coding(g, xa, n_xa, yo, n_yo, 0.52f, 0.48f);
}

static float vec_cosine64(const float *a, const float *b) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (int d = 0; d < GEN_POS_DIM; ++d) {
        dot += a[d] * b[d];
        na  += a[d] * a[d];
        nb  += b[d] * b[d];
    }
    if (na < 1e-6f || nb < 1e-6f) return 0.0f;
    return dot / sqrtf(na * nb);
}

int32_t soma_genesis_consolidate_syntax(SomaGenesis *g) {
    if (!g) return 0;

    /* 1. Unsupervised Separation of High-Entropy Functional Operators vs Grounded Content Symbols:
     * Grammatical operators exhibit high left/right branching variety and never act as standalone grounded states. */
    for (uint32_t u = GEN_FIRST_RAW; u < GEN_TOTAL_SYMS; ++u) {
        g->sym_is_operator[u] = 0;
        g->sym_role[u]        = -1;
        if (g->sym_freq[u] == 0) continue;
        int vl = __builtin_popcountll(g->sym_left_mask[u]);
        int vr = __builtin_popcountll(g->sym_right_mask[u]);
        if (!g->sym_grounded[u] && g->sym_freq[u] >= 5 && ((vl >= 3 && vr >= 3) || vr >= 5 || vl >= 5)) {
            g->sym_is_operator[u] = 1;
            g->sym_valence[u]     = 0.0f;
            g->world_pc[u].count  = 0;
            g->world_heb[u].count = 0;
        }
    }
    for (uint32_t u = GEN_FIRST_RAW; u < GEN_TOTAL_SYMS; ++u) {
        GenNode *nd = &g->world_pc[u];
        for (uint32_t e = 0; e < nd->count; ) {
            if (nd->edges[e].target < GEN_TOTAL_SYMS && g->sym_is_operator[nd->edges[e].target]) {
                nd->edges[e] = nd->edges[--nd->count];
                continue;
            }
            ++e;
        }
    }
    for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
        GenConjunct *cj = &g->conjuncts[ci];
        if (!cj->active) continue;
        int op_found = g->sym_is_operator[cj->target] ? 1 : 0;
        for (uint8_t m = 0; m < cj->arity && !op_found; ++m) {
            if (g->sym_is_operator[cj->syms[m]]) op_found = 1;
        }
        if (op_found) {
            cj->active = 0;
            cj->weight = 0.0f;
        }
    }

    /* 2. Normalize 64-D positional context vectors and induce Proto-POS Role Clusters over Macro-Columns */
    memset(g->roles, 0, sizeof(g->roles));
    g->role_count = 0;
    uint32_t role_sym_start = (g->chunk_count > 4u) ? GEN_RAW_MAX : GEN_FIRST_RAW;

    for (uint32_t u = role_sym_start; u < GEN_TOTAL_SYMS; ++u) {
        if (g->sym_freq[u] < 2 || g->sym_is_operator[u]) continue;
        float *pv = g->pos_vecs + ((size_t)u * GEN_POS_DIM);
        float n2 = 0.0f;
        for (int d = 0; d < GEN_POS_DIM; ++d) n2 += pv[d] * pv[d];
        if (n2 < 1e-6f) continue;
        float inv = 1.0f / sqrtf(n2);
        for (int d = 0; d < GEN_POS_DIM; ++d) pv[d] *= inv;

        int best_r = -1;
        float best_sim = 0.62f;
        for (uint32_t r = 0; r < g->role_count; ++r) {
            float sim = vec_cosine64(pv, g->roles[r].centroid);
            if (sim > best_sim) {
                best_sim = sim;
                best_r   = (int)r;
            }
        }
        if (best_r >= 0) {
            g->sym_role[u] = (int16_t)best_r;
            GenRole *rl = &g->roles[best_r];
            rl->member_count++;
            float alpha = 1.0f / (float)rl->member_count;
            float cn2 = 0.0f;
            for (int d = 0; d < GEN_POS_DIM; ++d) {
                rl->centroid[d] = (1.0f - alpha) * rl->centroid[d] + alpha * pv[d];
                cn2 += rl->centroid[d] * rl->centroid[d];
            }
            if (cn2 > 1e-6f) {
                float cinv = 1.0f / sqrtf(cn2);
                for (int d = 0; d < GEN_POS_DIM; ++d) rl->centroid[d] *= cinv;
            }
        } else if (g->role_count < GEN_MAX_ROLES) {
            uint32_t nr = g->role_count++;
            g->roles[nr].active       = 1;
            g->roles[nr].member_count = 1;
            memcpy(g->roles[nr].centroid, pv, GEN_POS_DIM * sizeof(float));
            g->sym_role[u] = (int16_t)nr;
        }
    }

    /* Spherical refinement sweep: dissolve 1-member singletons after sweep 0 so every word binds to its nearest multi-member equivalence class! */
    for (int sweep = 0; sweep < 3; ++sweep) {
        if (sweep == 1) {
            for (uint32_t r = 0; r < g->role_count; ++r) {
                if (g->roles[r].member_count <= 1) g->roles[r].active = 0;
            }
        }
        for (uint32_t r = 0; r < g->role_count; ++r) g->roles[r].member_count = 0;
        float accum[GEN_MAX_ROLES][GEN_POS_DIM];
        memset(accum, 0, sizeof(accum));

        float min_cos = (sweep == 2) ? 0.18f : ((sweep == 1) ? 0.45f : 0.55f);
        for (uint32_t u = role_sym_start; u < GEN_TOTAL_SYMS; ++u) {
            if (g->sym_freq[u] < 2 || g->sym_is_operator[u]) continue;
            const float *pv = g->pos_vecs + ((size_t)u * GEN_POS_DIM);
            int best_r = -1;
            float best_sim = min_cos;
            for (uint32_t r = 0; r < g->role_count; ++r) {
                if (!g->roles[r].active) continue;
                float sim = vec_cosine64(pv, g->roles[r].centroid);
                if (sim > best_sim) { best_sim = sim; best_r = (int)r; }
            }
            if (best_r < 0 && sweep == 2) {
                /* Bind remaining content word only if it shares genuine distributional affinity (>= 0.28 cosine) */
                float fb_sim = 0.28f;
                for (uint32_t r = 0; r < g->role_count; ++r) {
                    if (!g->roles[r].active) continue;
                    float sim = vec_cosine64(pv, g->roles[r].centroid);
                    if (sim > fb_sim) { fb_sim = sim; best_r = (int)r; }
                }
            }
            g->sym_role[u] = (int16_t)best_r;
            if (best_r >= 0) {
                g->roles[best_r].member_count++;
                for (int d = 0; d < GEN_POS_DIM; ++d) accum[best_r][d] += pv[d];
            }
        }
        for (uint32_t r = 0; r < g->role_count; ++r) {
            if (g->roles[r].member_count == 0) { g->roles[r].active = 0; continue; }
            float cn2 = 0.0f;
            for (int d = 0; d < GEN_POS_DIM; ++d) cn2 += accum[r][d] * accum[r][d];
            if (cn2 > 1e-6f) {
                float cinv = 1.0f / sqrtf(cn2);
                for (int d = 0; d < GEN_POS_DIM; ++d) g->roles[r].centroid[d] = accum[r][d] * cinv;
            }
        }
    }

    /* 3. Induce Role-Level Causal Priors (enables zero-shot causal rollout on unseen sibling concepts!) */
    free_node_array(g->role_world, GEN_MAX_ROLES);
    for (uint32_t r = 0; r < g->role_count; ++r) {
        if (!g->roles[r].active || g->roles[r].member_count < 2) continue;
        for (uint32_t u = GEN_FIRST_RAW; u < GEN_TOTAL_SYMS; ++u) {
            if (g->sym_role[u] != (int16_t)r) continue;
            const GenNode *wn = &g->world_pc[u];
            for (uint32_t e = 0; e < wn->count; ++e) {
                if (wn->edges[e].weight < 0.15f) continue;
                GenSynapse *re = node_upsert_edge(&g->role_world[r], wn->edges[e].target, 0.0f);
                if (re) {
                    re->weight += wn->edges[e].weight;
                    re->count++;
                }
            }
        }
        float denom = fmaxf(2.0f, (float)g->roles[r].member_count * 0.85f);
        for (uint32_t e = 0; e < g->role_world[r].count; ++e) {
            GenSynapse *re = &g->role_world[r].edges[e];
            re->weight = (re->count >= 2u) ? fminf(0.88f, re->weight / denom) : 0.0f;
        }
    }

    /* 4. Re-segment stored episodes with latest chunks and induce Emergent Anchor-Role Discourse Skeletons */
    memset(g->skeletons, 0, sizeof(g->skeletons));
    g->skeleton_count = 0;

    for (uint32_t ei = 0; ei < g->episode_count; ++ei) {
        const GenStoredEp *ep = &g->episodes[ei];
        if (ep->sep_idx < 0) continue;
        int start = (int)ep->sep_idx + 1;
        int slen  = (int)ep->len - start;
        if (slen < 3 || slen > GEN_MAX_SKEL_LEN) continue;

        GenSkelItem cand_items[GEN_MAX_SKEL_LEN];
        int n_items = 0;
        int has_neg = 0, has_pos = 0, role_slots = 0, anchor_slots = 0;

        for (int k = start; k < (int)ep->len && n_items < GEN_MAX_SKEL_LEN; ++k) {
            uint16_t u = ep->syms[k];
            if (u < GEN_FIRST_RAW || u >= GEN_TOTAL_SYMS) continue;
            if (g->sym_valence[u] < -0.20f) has_neg = 1;
            if (g->sym_valence[u] >  0.20f) has_pos = 1;

            /* For interrogative episodes (X | X ... ?), detect echoed stimulus variable vs invariant question operators! */
            if (ep->is_interrogative && ep->sep_idx > 0) {
                int is_echo_var = 0;
                for (int s0 = 0; s0 < (int)ep->sep_idx; ++s0) {
                    if (ep->syms[s0] == u) { is_echo_var = 1; break; }
                }
                if (is_echo_var) {
                    cand_items[n_items].is_anchor     = 0;
                    cand_items[n_items].slot_polarity = 0;
                    cand_items[n_items].sym_or_role   = (g->sym_role[u] >= 0) ? (uint16_t)g->sym_role[u] : 0;
                    role_slots++;
                } else {
                    cand_items[n_items].is_anchor     = 1;
                    cand_items[n_items].slot_polarity = 0;
                    cand_items[n_items].sym_or_role   = u;
                    anchor_slots++;
                }
                n_items++;
                continue;
            }

            if (g->sym_is_operator[u] || g->sym_role[u] < 0) {
                cand_items[n_items].is_anchor     = 1;
                cand_items[n_items].slot_polarity = 0;
                cand_items[n_items].sym_or_role   = u;
                anchor_slots++;
            } else {
                int8_t pol = 0;
                if (g->sym_valence[u] < -0.20f) pol = -1;
                else if (g->sym_valence[u] > 0.20f) pol = 1;
                cand_items[n_items].is_anchor     = 0;
                cand_items[n_items].slot_polarity = pol;
                cand_items[n_items].sym_or_role   = (uint16_t)g->sym_role[u];
                role_slots++;
            }
            n_items++;
        }
        if (role_slots < 1 || anchor_slots < 1) continue;

        uint8_t regime = 0;
        if (ep->is_interrogative) regime = 3;
        else if ((has_neg && has_pos) || ep->valence < -0.25f) regime = 1;
        else if (has_pos || ep->valence > 0.25f) regime = 2;

        int matched_sk = -1;
        for (uint32_t s = 0; s < g->skeleton_count; ++s) {
            GenSkeleton *sk = &g->skeletons[s];
            if (sk->len != (uint8_t)n_items || sk->valence_regime != regime) continue;
            int same = 1;
            for (int k = 0; k < n_items; ++k) {
                if (sk->items[k].is_anchor != cand_items[k].is_anchor ||
                    sk->items[k].slot_polarity != cand_items[k].slot_polarity ||
                    sk->items[k].sym_or_role != cand_items[k].sym_or_role) {
                    same = 0;
                    break;
                }
            }
            if (same) { matched_sk = (int)s; break; }
        }
        if (matched_sk >= 0) {
            g->skeletons[matched_sk].support_count++;
            g->skeletons[matched_sk].score = (float)g->skeletons[matched_sk].support_count * (1.0f + 0.2f * (float)role_slots);
        } else if (g->skeleton_count < GEN_MAX_SKELETONS) {
            GenSkeleton *sk = &g->skeletons[g->skeleton_count++];
            sk->active         = 1;
            sk->len            = (uint8_t)n_items;
            sk->valence_regime = regime;
            sk->support_count  = 1;
            sk->score          = 1.0f + 0.2f * (float)role_slots;
            memcpy(sk->items, cand_items, (size_t)n_items * sizeof(GenSkelItem));
        }
    }

    int32_t active_roles = 0;
    for (uint32_t r = 0; r < g->role_count; ++r) {
        if (g->roles[r].active && g->roles[r].member_count >= 2) active_roles++;
    }
    return active_roles;
}

int32_t soma_genesis_sleep_dream(SomaGenesis *g, uint32_t dream_rollouts) {
    if (!g) return 0;
    int32_t ops_done = 0;

    /* 1. Homeostatic N-Gram Table Apoptosis: free unpromoted single-occurrence transient noise */
    for (uint32_t idx = 0; idx < GEN_NGRAM_SLOTS; ++idx) {
        GenNgramSlot *s = &g->ngrams[idx];
        if (s->count == 1 && !s->promoted) {
            memset(s, 0, sizeof(GenNgramSlot));
            ops_done++;
        }
    }

    /* 2. World-Model Weak-Synapse Pruning & REM Sharp-Wave Ripple Replay */
    for (uint32_t u = GEN_FIRST_RAW; u < GEN_TOTAL_SYMS; ++u) {
        GenNode *nd = &g->world_pc[u];
        for (uint32_t e = 0; e < nd->count; ) {
            if (fabsf(nd->edges[e].weight) < 0.05f) {
                nd->edges[e] = nd->edges[--nd->count];
                ops_done++;
                continue;
            }
            ++e;
        }
    }
    for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
        GenConjunct *cj = &g->conjuncts[ci];
        if (cj->active && cj->weight < 0.05f) {
            cj->active = 0;
            cj->weight = 0.0f;
            ops_done++;
        }
    }
    g->wm_count = 0;

    if (g->episode_count > 0) {
        uint32_t step = (g->episode_count > dream_rollouts && dream_rollouts > 0)
                      ? (g->episode_count / dream_rollouts)
                      : 1u;
        for (uint32_t i = 0, r = 0; i < g->episode_count && r < dream_rollouts; i += step, ++r) {
            const GenStoredEp *ep = &g->episodes[i];
            if (ep->sep_idx > 0 && ep->sep_idx + 1 < (int8_t)ep->len && !ep->is_interrogative) {
                int32_t rhs_len = (int32_t)ep->len - (ep->sep_idx + 1);
                if (rhs_len <= 3) {
                    update_world_predictive_coding(
                        g, ep->syms, ep->sep_idx, ep->syms + ep->sep_idx + 1, rhs_len, 0.22f, 0.18f
                    );
                    ops_done++;
                }
            }
        }
    }

    soma_genesis_induce_morphology(g, 7, 2.70f);
    soma_genesis_consolidate_syntax(g);
    g->sleep_cycles++;
    return ops_done;
}

/* Multi-hop signed excitatory + GABAergic inhibitory predictive rollout from active symbol set S0 */
static void predictive_rollout_3hop(
    const SomaGenesis *g,
    const uint16_t    *seed_syms,
    int                seed_n,
    float             *out_act,      /* GEN_TOTAL_SYMS */
    uint16_t          *out_chain,    /* up to 4 best chain nodes: [trigger, hop1, hop2, hop3] */
    int               *out_chain_len
) {
    memset(out_act, 0, (size_t)GEN_TOTAL_SYMS * sizeof(float));
    if (out_chain_len) *out_chain_len = 0;

    uint16_t min_c_sym = (g->chunk_count > 4u) ? GEN_RAW_MAX : GEN_FIRST_RAW;
    uint16_t frontier[32];
    int fn = 0;
    for (int i = 0; i < seed_n && fn < 32; ++i) {
        uint16_t u = seed_syms[i];
        if (u < min_c_sym || u >= GEN_TOTAL_SYMS || g->sym_is_operator[u]) continue;
        int dup = 0;
        for (int k = 0; k < fn; ++k) if (frontier[k] == u) { dup = 1; break; }
        if (!dup) {
            out_act[u] = 1.0f;
            frontier[fn++] = u;
        }
    }

    /* Hop 1: Sum signed excitatory (W > 0) + GABAergic inhibitory (W < 0) currents across all active seeds! */
    uint16_t h1_targs[64];
    float    h1_net[64];
    uint16_t h1_best_src[64];
    float    h1_best_src_w[64];
    int      nh1 = 0;

    for (int i = 0; i < fn; ++i) {
        uint16_t u = frontier[i];
        const GenNode *wn = &g->world_pc[u];
        int has_pos_edge = 0;
        for (uint32_t e = 0; e < wn->count; ++e) {
            if (wn->edges[e].weight > 0.10f) has_pos_edge = 1;
            uint32_t t = wn->edges[e].target;
            float w = wn->edges[e].weight;
            if (fabsf(w) < 0.08f || t >= GEN_TOTAL_SYMS) continue;
            int idx = -1;
            for (int k = 0; k < nh1; ++k) if (h1_targs[k] == (uint16_t)t) { idx = k; break; }
            if (idx < 0 && nh1 < 64) {
                idx = nh1++;
                h1_targs[idx]      = (uint16_t)t;
                h1_net[idx]        = 0.0f;
                h1_best_src[idx]   = u;
                h1_best_src_w[idx] = -1e9f;
            }
            if (idx >= 0) {
                h1_net[idx] += w;
                if (w > h1_best_src_w[idx]) {
                    h1_best_src_w[idx] = w;
                    h1_best_src[idx]   = u;
                }
            }
        }
        if (!has_pos_edge && g->sym_role[u] >= 0) {
            /* Zero-shot inductive causal prior via emergent syntactic role */
            const GenNode *rn = &g->role_world[g->sym_role[u]];
            for (uint32_t e = 0; e < rn->count; ++e) {
                uint32_t t = rn->edges[e].target;
                float w = 0.72f * rn->edges[e].weight;
                if (w < 0.14f || t >= GEN_TOTAL_SYMS) continue;
                int idx = -1;
                for (int k = 0; k < nh1; ++k) if (h1_targs[k] == (uint16_t)t) { idx = k; break; }
                if (idx < 0 && nh1 < 64) {
                    idx = nh1++;
                    h1_targs[idx]      = (uint16_t)t;
                    h1_net[idx]        = 0.0f;
                    h1_best_src[idx]   = u;
                    h1_best_src_w[idx] = -1e9f;
                }
                if (idx >= 0) {
                    h1_net[idx] += w;
                    if (w > h1_best_src_w[idx]) {
                        h1_best_src_w[idx] = w;
                        h1_best_src[idx]   = u;
                    }
                }
            }
        }
    }

    /* Hop 1B: k-ary (k = 2, 3, 4) Dendritic NMDA Coincidence Interneurons across active frontier + zero-shot role transfer! */
    if (fn >= 2 && g->conjunct_count > 0) {
        int has_k3 = 0, has_k4 = 0;
        for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
            if (!g->conjuncts[ci].active || g->conjuncts[ci].weight < 0.12f) continue;
            if (g->conjuncts[ci].arity == 3) has_k3 = 1;
            else if (g->conjuncts[ci].arity == 4) has_k4 = 1;
        }

        /* Collect distinct candidate targets from active conjuncts */
        uint16_t distinct_targs[48];
        int      ndt = 0;
        for (uint32_t ci = 0; ci < g->conjunct_count && ndt < 48; ++ci) {
            const GenConjunct *cj = &g->conjuncts[ci];
            if (!cj->active || cj->weight < 0.12f || cj->target >= GEN_TOTAL_SYMS) continue;
            int ex = 0;
            for (int k = 0; k < ndt; ++k) if (distinct_targs[k] == cj->target) { ex = 1; break; }
            if (!ex) distinct_targs[ndt++] = cj->target;
        }

        for (int i = 0; i < fn; ++i) {
            for (int j = i + 1; j < fn; ++j) {
                uint16_t tup2[2] = { frontier[i], frontier[j] };
                for (int ti = 0; ti < ndt; ++ti) {
                    uint16_t t = distinct_targs[ti];
                    float w = eval_tuple_conjunctive_weight(g, tup2, 2, t);
                    if (w < 0.14f) continue;
                    int idx = -1;
                    for (int h = 0; h < nh1; ++h) if (h1_targs[h] == t) { idx = h; break; }
                    if (idx < 0 && nh1 < 64) {
                        idx = nh1++;
                        h1_targs[idx]      = t;
                        h1_net[idx]        = 0.0f;
                        h1_best_src[idx]   = frontier[j];
                        h1_best_src_w[idx] = -1e9f;
                    }
                    if (idx >= 0) {
                        h1_net[idx] += w;
                        if (w > h1_best_src_w[idx]) {
                            h1_best_src_w[idx] = w;
                            h1_best_src[idx]   = frontier[j];
                        }
                    }
                }

                if (has_k3 && fn >= 3) {
                    for (int m = j + 1; m < fn; ++m) {
                        uint16_t tup3[3] = { frontier[i], frontier[j], frontier[m] };
                        for (int ti = 0; ti < ndt; ++ti) {
                            uint16_t t = distinct_targs[ti];
                            float w = eval_tuple_conjunctive_weight(g, tup3, 3, t);
                            if (w < 0.14f) continue;
                            int idx = -1;
                            for (int h = 0; h < nh1; ++h) if (h1_targs[h] == t) { idx = h; break; }
                            if (idx < 0 && nh1 < 64) {
                                idx = nh1++;
                                h1_targs[idx]      = t;
                                h1_net[idx]        = 0.0f;
                                h1_best_src[idx]   = frontier[m];
                                h1_best_src_w[idx] = -1e9f;
                            }
                            if (idx >= 0) {
                                h1_net[idx] += w;
                                if (w > h1_best_src_w[idx]) {
                                    h1_best_src_w[idx] = w;
                                    h1_best_src[idx]   = frontier[m];
                                }
                            }
                        }

                        if (has_k4 && fn >= 4) {
                            for (int p = m + 1; p < fn; ++p) {
                                uint16_t tup4[4] = { frontier[i], frontier[j], frontier[m], frontier[p] };
                                for (int ti = 0; ti < ndt; ++ti) {
                                    uint16_t t = distinct_targs[ti];
                                    float w = eval_tuple_conjunctive_weight(g, tup4, 4, t);
                                    if (w < 0.14f) continue;
                                    int idx = -1;
                                    for (int h = 0; h < nh1; ++h) if (h1_targs[h] == t) { idx = h; break; }
                                    if (idx < 0 && nh1 < 64) {
                                        idx = nh1++;
                                        h1_targs[idx]      = t;
                                        h1_net[idx]        = 0.0f;
                                        h1_best_src[idx]   = frontier[p];
                                        h1_best_src_w[idx] = -1e9f;
                                    }
                                    if (idx >= 0) {
                                        h1_net[idx] += w;
                                        if (w > h1_best_src_w[idx]) {
                                            h1_best_src_w[idx] = w;
                                            h1_best_src[idx]   = frontier[p];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    uint16_t best_trig = 0, best_h1 = 0, best_h2 = 0, best_h3 = 0;
    float best_h1_w = 0.0f, best_h2_w = 0.0f, best_h3_w = 0.0f;
    uint16_t av_trig = 0, av_h1 = 0, av_h2 = 0;
    float best_av_score = 0.18f;
    uint16_t next_f[32];
    uint16_t next_f_src[32];
    int nfn = 0;

    for (int k = 0; k < nh1; ++k) {
        float act = fminf(1.0f, h1_net[k]);
        if (act < 0.14f) continue; /* Suppressed below firing threshold by GABAergic inhibition! */
        uint16_t t = h1_targs[k];
        if (act > out_act[t]) {
            out_act[t] = act;
            if (nfn < 32) {
                next_f_src[nfn] = h1_best_src[k];
                next_f[nfn++]   = t;
            }
        }
        if (g->sym_valence[t] < -0.25f) {
            float avs = act * (-g->sym_valence[t]);
            if (avs > best_av_score) {
                best_av_score = avs;
                av_trig       = h1_best_src[k];
                av_h1         = t;
                av_h2         = 0;
            }
        }
        if (act > best_h1_w) {
            best_h1_w = act;
            best_trig = h1_best_src[k];
            best_h1   = t;
        }
    }

    /* Hop 2 (also respects direct GABAergic inhibition from active seed frontier!) */
    uint16_t next_f2[32];
    int nfn2 = 0;
    for (int i = 0; i < nfn; ++i) {
        uint16_t u = next_f[i];
        uint16_t u_src = next_f_src[i];
        const GenNode *wn = &g->world_pc[u];
        for (uint32_t e = 0; e < wn->count; ++e) {
            uint32_t t = wn->edges[e].target;
            if (wn->edges[e].weight < 0.10f || t >= GEN_TOTAL_SYMS || t == u_src) continue;
            float inh = 0.0f;
            for (int s = 0; s < fn; ++s) {
                const GenSynapse *ie = node_find_edge_const(&g->world_pc[frontier[s]], t);
                if (ie && ie->weight < 0.0f) inh += ie->weight;
            }
            float w = fmaxf(0.0f, out_act[u] * wn->edges[e].weight + inh);
            if (w < 0.12f) continue;
            if (w > out_act[t]) {
                out_act[t] = w;
                if (nfn2 < 32) next_f2[nfn2++] = (uint16_t)t;
            }
            if (g->sym_valence[t] < -0.25f) {
                float avs = w * (-g->sym_valence[t]);
                if (avs > best_av_score) {
                    best_av_score = avs;
                    av_trig       = u_src;
                    av_h1         = u;
                    av_h2         = (uint16_t)t;
                }
            }
            if (u == best_h1 && w > best_h2_w) { best_h2_w = w; best_h2 = (uint16_t)t; }
        }
    }

    /* Amygdala Threat-Salience Prioritization: homeostatic survival hazards override benign background effects */
    if (av_trig > 0 && av_h1 > 0) {
        best_trig = av_trig;
        best_h1   = av_h1;
        best_h2   = av_h2;
    }

    /* Hop 3 */
    for (int i = 0; i < nfn2; ++i) {
        uint16_t u = next_f2[i];
        const GenNode *wn = &g->world_pc[u];
        for (uint32_t e = 0; e < wn->count; ++e) {
            uint32_t t = wn->edges[e].target;
            if (wn->edges[e].weight < 0.10f || t >= GEN_TOTAL_SYMS || t == best_trig || t == best_h1) continue;
            float w = out_act[u] * wn->edges[e].weight;
            if (w < 0.10f) continue;
            if (w > out_act[t]) out_act[t] = w;
            if (u == best_h2 && w > best_h3_w) { best_h3_w = w; best_h3 = (uint16_t)t; }
        }
    }

    if (out_chain && out_chain_len && best_trig > 0 && best_h1 > 0) {
        int cl = 0;
        out_chain[cl++] = best_trig;
        out_chain[cl++] = best_h1;
        if (best_h2 > 0) out_chain[cl++] = best_h2;
        if (best_h3 > 0) out_chain[cl++] = best_h3;
        *out_chain_len = cl;
    }
}

/* Evaluate Friston Expected Free Energy G(a) = PragmaticRisk(a) - gamma * EpistemicGain(a) */
static float compute_expected_free_energy(
    const SomaGenesis *g,
    const uint16_t    *state_macros,
    int                state_n,
    const uint16_t    *act_macros,
    int                act_n,
    float              epistemic_gamma,
    float             *act_buf,
    float             *out_risk,
    float             *out_info_gain
) {
    uint16_t joint[36];
    int jn = 0;
    for (int i = 0; i < state_n && jn < 24; ++i) joint[jn++] = state_macros[i];
    for (int i = 0; i < act_n && jn < 36; ++i) joint[jn++] = act_macros[i];

    predictive_rollout_3hop(g, joint, jn, act_buf, NULL, NULL);

    /* Pragmatic Homeostatic Risk: penalize predicted aversive states (V < 0), reward relief states (V > 0) */
    float risk = 0.0f;
    for (uint32_t u = GEN_FIRST_RAW; u < GEN_TOTAL_SYMS; ++u) {
        if (act_buf[u] < 0.05f) continue;
        /* Ignore baseline state symbols unless amplified by action */
        int in_state = 0;
        for (int s = 0; s < state_n; ++s) if (state_macros[s] == u) { in_state = 1; break; }
        if (in_state) continue;

        float v = g->sym_valence[u];
        if (v < 0.0f) risk += act_buf[u] * (-2.6f * v);
        else if (v > 0.0f) risk -= act_buf[u] * (1.5f * v);
    }

    /* Epistemic Information Gain with Occam's Razor Control-Variable Prior:
     * Under high epistemic drive, isolate 1-factor variables BEFORE testing 2-factor interaction protocols! */
    uint16_t clean_acts[16];
    int valid_act_syms = 0;
    int macro_factors  = 0;
    uint32_t min_single_obs = 999999u;
    float entropy = 0.0f;
    for (int i = 0; i < act_n; ++i) {
        uint16_t a = act_macros[i];
        if (a < GEN_FIRST_RAW || a >= GEN_TOTAL_SYMS || g->sym_is_operator[a]) continue;
        int dup = 0;
        for (int k = 0; k < valid_act_syms; ++k) if (clean_acts[k] == a) { dup = 1; break; }
        if (!dup && valid_act_syms < 16) {
            clean_acts[valid_act_syms++] = a;
            if (a >= GEN_RAW_MAX) macro_factors++;
        }

        uint32_t sobs = g->world_pc[a].total_obs;
        if (sobs < min_single_obs) min_single_obs = sobs;
        const GenNode *wn = &g->world_pc[a];
        float sum_pos_w = 0.0f;
        for (uint32_t e = 0; e < wn->count; ++e) {
            if (wn->edges[e].weight > 0.0f) sum_pos_w += wn->edges[e].weight;
        }
        if (sum_pos_w > 1e-5f && wn->count > 1) {
            for (uint32_t e = 0; e < wn->count; ++e) {
                if (wn->edges[e].weight <= 0.0f) continue;
                float p = wn->edges[e].weight / sum_pos_w;
                if (p > 1e-5f) entropy += -p * log2f(p);
            }
        }
    }
    if (min_single_obs == 999999u) min_single_obs = 0u;
    uint64_t act_ph = (valid_act_syms == 2)
                    ? hash_canonical_pair64(clean_acts[0], clean_acts[1])
                    : hash_tokens64(clean_acts, valid_act_syms);
    uint32_t proto_cnt = (valid_act_syms > 0) ? g->proto_obs[act_ph & 255u] : 0u;
    /* Occam's Razor: single-factor isolation (or unchunked novel stimulus with min_single_obs==0) leads before 2-macro interactions */
    float occam_factor = (macro_factors <= 1) ? 1.35f : ((min_single_obs >= 4u) ? 1.15f : 0.65f);
    float unmapped_bonus = (min_single_obs == 0u) ? 0.35f : 0.0f;
    float novelty_gain = (occam_factor / (1.0f + 0.55f * (float)proto_cnt)) + unmapped_bonus;
    float info_gain    = novelty_gain + 0.12f * entropy;

    if (out_risk) *out_risk = risk;
    if (out_info_gain) *out_info_gain = info_gain;
    /* During active scientific discovery (epistemic_gamma >= 0.9), epistemic information gain dominates pragmatic reward exploitation! */
    float eff_risk = (epistemic_gamma >= 0.9f) ? (0.10f * risk) : risk;
    return eff_risk - epistemic_gamma * info_gain;
}

int32_t soma_genesis_select_action(
    SomaGenesis    *g,
    const uint16_t *state_raw,
    int32_t         state_len,
    const uint16_t *actions_packed_raw,
    int32_t         actions_packed_len,
    float           epistemic_gamma,
    float          *out_best_G
) {
    if (!g || !actions_packed_raw || actions_packed_len <= 0) return -1;
    float *act_buf = (float *)malloc((size_t)GEN_TOTAL_SYMS * sizeof(float));
    if (!act_buf) return -1;

    uint16_t state_m[24];
    int state_n = (state_raw && state_len > 0)
                ? soma_genesis_segment(g, state_raw, state_len, state_m, 24)
                : 0;

    int32_t best_idx = 0;
    float best_G = 1e9f, best_risk = 0.0f, best_ig = 0.0f;
    uint16_t best_act_sym = 0;

    int32_t pos = 0;
    int32_t act_idx = 0;
    while (pos < actions_packed_len) {
        int32_t end = pos;
        while (end < actions_packed_len && actions_packed_raw[end] != GEN_SEP) end++;
        if (end > pos) {
            uint16_t act_m[12];
            int act_n = soma_genesis_segment(g, actions_packed_raw + pos, end - pos, act_m, 12);
            float r = 0.0f, ig = 0.0f;
            float G = compute_expected_free_energy(
                g, state_m, state_n, act_m, act_n, epistemic_gamma, act_buf, &r, &ig
            );
            if (G < best_G) {
                best_G    = G;
                best_idx  = act_idx;
                best_risk = r;
                best_ig   = ig;
                best_act_sym = (act_n > 0) ? act_m[0] : 0;
            }
            act_idx++;
        }
        pos = end + 1;
    }

    g->last_expected_fe    = best_G;
    g->last_pragmatic_risk = best_risk;
    g->last_epistemic_gain = best_ig;
    g->last_chosen_action  = best_act_sym;
    if (out_best_G) *out_best_G = best_G;
    free(act_buf);
    return best_idx;
}

/* =========================================================================
 * PURE-C BROCA DYNAMICAL ATTRACTOR SENTENCE SYNTHESIS (0 TEMPLATES!)
 * ========================================================================= */

int32_t soma_genesis_respond(
    SomaGenesis    *g,
    const uint16_t *stimulus_raw,
    int32_t         stimulus_len,
    float           epistemic_gamma,
    uint16_t       *out_response_raw,
    int32_t         max_out
) {
    if (!g || !stimulus_raw || stimulus_len <= 0 || !out_response_raw || max_out <= 0) return 0;
    g->last_mode           = GEN_MODE_SILENT;
    g->last_chosen_action  = 0;
    g->last_expected_fe    = 0.0f;
    g->last_pragmatic_risk = 0.0f;
    g->last_epistemic_gain = 0.0f;
    g->last_rollout_count  = 0;

    uint16_t stim_m[32];
    int stim_n = soma_genesis_segment(g, stimulus_raw, stimulus_len, stim_m, 32);
    if (stim_n <= 0) return 0;

    float *act_buf  = (float *)malloc((size_t)GEN_TOTAL_SYMS * sizeof(float));
    float *goal_cur = (float *)calloc(GEN_TOTAL_SYMS, sizeof(float));
    uint8_t *used   = (uint8_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint8_t));
    if (!act_buf || !goal_cur || !used) {
        free(act_buf); free(goal_cur); free(used);
        return 0;
    }

    /* 1. Run 3-hop Predictive-Coding World-Model Rollout from stimulus (+ Multi-Turn k-ary Working-Memory NMDA Coincidence!) */
    uint16_t min_c_sym = (g->chunk_count > 4u) ? GEN_RAW_MAX : GEN_FIRST_RAW;
    uint16_t nmda_partners[GEN_MAX_CONJ_ARITY];
    int      n_nmda_partners = 0;

    /* Build combined pool: [active WM symbols not in stim_m] + [content symbols in stim_m] */
    uint16_t pool_syms[40];
    uint8_t  pool_from_wm[40];
    float    pool_str[40];
    int      pool_n = 0;

    for (uint8_t w = 0; w < g->wm_count && pool_n < 16; ++w) {
        uint16_t wu = g->wm_syms[w];
        float    ws = g->wm_strength[w];
        if (ws < 0.30f || wu < min_c_sym || wu >= GEN_TOTAL_SYMS || g->sym_is_operator[wu]) continue;
        int in_stim = 0;
        for (int i = 0; i < stim_n; ++i) if (stim_m[i] == wu) { in_stim = 1; break; }
        if (!in_stim) {
            pool_syms[pool_n]    = wu;
            pool_from_wm[pool_n] = 1;
            pool_str[pool_n]     = ws;
            pool_n++;
        }
    }
    int stim_content_start = pool_n;
    for (int i = 0; i < stim_n && pool_n < 40; ++i) {
        uint16_t su = stim_m[i];
        if (su < min_c_sym || su >= GEN_TOTAL_SYMS || g->sym_is_operator[su]) continue;
        int dup = 0;
        for (int k = stim_content_start; k < pool_n; ++k) if (pool_syms[k] == su) { dup = 1; break; }
        if (!dup) {
            pool_syms[pool_n]    = su;
            pool_from_wm[pool_n] = 0;
            pool_str[pool_n]     = 1.0f;
            pool_n++;
        }
    }

    uint16_t eff_stim_m[44];
    int      eff_stim_n = 0;
    if (g->conjunct_count > 0 && pool_n >= 2 && pool_n > stim_content_start) {
        float best_nmda_sc = 0.16f;
        uint16_t best_tuple[GEN_MAX_CONJ_ARITY];
        uint8_t  best_from_wm[GEN_MAX_CONJ_ARITY];
        int      best_k = 0;

        /* Scan 2-ary and 3-ary (and 4-ary) combinations that include AT LEAST ONE current-turn symbol (>= stim_content_start) */
        int has_k3 = 0;
        uint16_t dtargs[48];
        int ndt = 0;
        for (uint32_t ci = 0; ci < g->conjunct_count && ndt < 48; ++ci) {
            const GenConjunct *cj = &g->conjuncts[ci];
            if (!cj->active || cj->weight < 0.20f) continue;
            if (cj->arity >= 3) has_k3 = 1;
            int ex = 0;
            for (int k = 0; k < ndt; ++k) if (dtargs[k] == cj->target) { ex = 1; break; }
            if (!ex) dtargs[ndt++] = cj->target;
        }

        for (int i = 0; i < pool_n; ++i) {
            for (int j = (i + 1 > stim_content_start ? i + 1 : stim_content_start); j < pool_n; ++j) {
                uint16_t tup2[2] = { pool_syms[i], pool_syms[j] };
                float str2 = fminf(pool_str[i], pool_str[j]);
                for (int ti = 0; ti < ndt; ++ti) {
                    float cw = str2 * eval_tuple_conjunctive_weight(g, tup2, 2, dtargs[ti]);
                    if (cw > best_nmda_sc) {
                        best_nmda_sc = cw;
                        best_k = 2;
                        best_tuple[0] = pool_syms[i]; best_from_wm[0] = pool_from_wm[i];
                        best_tuple[1] = pool_syms[j]; best_from_wm[1] = pool_from_wm[j];
                    }
                }
            }
        }
        if (has_k3 && pool_n >= 3) {
            for (int i = 0; i < pool_n; ++i) {
                for (int j = i + 1; j < pool_n; ++j) {
                    int k_start = (j + 1 > stim_content_start) ? (j + 1) : stim_content_start;
                    for (int m = k_start; m < pool_n; ++m) {
                        uint16_t tup3[3] = { pool_syms[i], pool_syms[j], pool_syms[m] };
                        float str3 = fminf(pool_str[i], fminf(pool_str[j], pool_str[m]));
                        for (int ti = 0; ti < ndt; ++ti) {
                            /* Slight arity specificity bonus (1.08x) so full 3-way triad dominates 2-way partial overlap */
                            float cw = 1.08f * str3 * eval_tuple_conjunctive_weight(g, tup3, 3, dtargs[ti]);
                            if (cw > best_nmda_sc) {
                                best_nmda_sc = cw;
                                best_k = 3;
                                best_tuple[0] = pool_syms[i]; best_from_wm[0] = pool_from_wm[i];
                                best_tuple[1] = pool_syms[j]; best_from_wm[1] = pool_from_wm[j];
                                best_tuple[2] = pool_syms[m]; best_from_wm[2] = pool_from_wm[m];
                            }
                        }
                    }
                }
            }
        }

        if (best_k >= 2) {
            /* All literals except the final current-turn trigger act as conditioning NMDA partners */
            for (int m = 0; m < best_k - 1 && n_nmda_partners < GEN_MAX_CONJ_ARITY; ++m) {
                nmda_partners[n_nmda_partners++] = best_tuple[m];
                if (best_from_wm[m] && eff_stim_n < 40) {
                    eff_stim_m[eff_stim_n++] = best_tuple[m];
                }
            }
        }
    }
    for (int i = 0; i < stim_n && eff_stim_n < 44; ++i) {
        eff_stim_m[eff_stim_n++] = stim_m[i];
    }

    uint16_t chain[8];
    int chain_len = 0;
    predictive_rollout_3hop(g, eff_stim_m, eff_stim_n, act_buf, chain, &chain_len);

    g->last_rollout_count = (uint8_t)chain_len;
    for (int i = 0; i < chain_len; ++i) g->last_rollout_syms[i] = chain[i];

    /* Check epistemic ignorance: if stimulus failed to match any known Macro-Column chunk/concept! */
    uint16_t unknown_span[16];
    int unknown_n = 0;
    int known_content = 0;
    for (int i = 0; i < stim_n; ++i) {
        uint16_t u = stim_m[i];
        if (u < GEN_FIRST_RAW || u >= GEN_TOTAL_SYMS || g->sym_is_operator[u]) continue;
        if (u < min_c_sym || (g->sym_freq[u] <= 1 && g->sym_role[u] < 0 && g->world_pc[u].count == 0)) {
            if (unknown_n < 16) unknown_span[unknown_n++] = u;
        } else {
            known_content++;
        }
    }

    if (known_content == 0 && unknown_n >= 1 && epistemic_gamma > 0.05f) {
        /* Epistemic Active Inference Mode: high surprise -> spontaneously synthesize an inquiry via regime-3 skeleton! */
        g->last_mode           = GEN_MODE_EPISTEMIC_INQUIRY;
        g->last_epistemic_gain = 1.0f;
        g->last_pragmatic_risk = 0.0f;
        g->last_expected_fe    = -epistemic_gamma;
        g->last_chosen_action  = 0;
        g->last_rollout_count  = 0;

        int best_sk = -1;
        float best_sk_sc = -1.0f;
        for (uint32_t s = 0; s < g->skeleton_count; ++s) {
            if (g->skeletons[s].active && g->skeletons[s].valence_regime == 3 && g->skeletons[s].score > best_sk_sc) {
                best_sk_sc = g->skeletons[s].score;
                best_sk    = (int)s;
            }
        }
        uint16_t out_m[GEN_MAX_SKEL_LEN * 2];
        int out_mn = 0;
        int emitted_unk = 0;
        if (best_sk >= 0) {
            const GenSkeleton *sk = &g->skeletons[best_sk];
            for (uint8_t k = 0; k < sk->len && out_mn < GEN_MAX_SKEL_LEN * 2 - 16; ++k) {
                if (sk->items[k].is_anchor) {
                    out_m[out_mn++] = sk->items[k].sym_or_role;
                } else if (!emitted_unk) {
                    /* Splice the entire novel ungrounded symbol span into the interrogative subject slot! */
                    for (int uk = 0; uk < stim_n && out_mn < GEN_MAX_SKEL_LEN * 2 - 2; ++uk) {
                        if (stim_m[uk] >= GEN_FIRST_RAW) out_m[out_mn++] = stim_m[uk];
                    }
                    emitted_unk = 1;
                }
            }
        }
        if (out_mn == 0) {
            for (int uk = 0; uk < unknown_n; ++uk) out_m[out_mn++] = unknown_span[uk];
        }
        int32_t raw_n = soma_genesis_expand(g, out_m, out_mn, out_response_raw, max_out);
        free(act_buf); free(goal_cur); free(used);
        return raw_n;
    }

    /* 2. Compute predicted downstream valence & select homeostatic counter-action via Expected Free Energy G(a)! */
    float net_pred_valence = 0.0f;
    for (int i = 1; i < chain_len; ++i) {
        net_pred_valence += g->sym_valence[chain[i]];
    }
    for (uint32_t u = GEN_FIRST_RAW; u < GEN_TOTAL_SYMS; ++u) {
        if (act_buf[u] > 0.25f && fabsf(g->sym_valence[u]) > 0.2f) {
            int in_stim = 0;
            for (int k = 0; k < stim_n; ++k) if (stim_m[k] == u) { in_stim = 1; break; }
            if (!in_stim) net_pred_valence += 0.35f * act_buf[u] * g->sym_valence[u];
        }
    }

    /* Secondary value back-propagation: remedies that causally lead to relief OR GABAergically inhibit negative states inherit positive utility! */
    float *eff_valence = (float *)malloc((size_t)GEN_TOTAL_SYMS * sizeof(float));
    if (!eff_valence) {
        free(act_buf); free(goal_cur); free(used);
        return 0;
    }
    for (uint32_t u = 0; u < GEN_TOTAL_SYMS; ++u) {
        float v = g->sym_valence[u];
        const GenNode *wn = &g->world_pc[u];
        for (uint32_t e = 0; e < wn->count; ++e) {
            uint32_t tgt = wn->edges[e].target;
            if (tgt >= GEN_TOTAL_SYMS) continue;
            float ew = wn->edges[e].weight;
            if (ew > 0.0f) {
                v += 0.75f * ew * g->sym_valence[tgt];
            } else if (ew < -0.20f) {
                /* Inhibiting an upstream node of an aversive chain yields mechanistic protective value! */
                float downstream_neg = fminf(0.0f, g->sym_valence[tgt]);
                const GenNode *tn = &g->world_pc[tgt];
                for (uint32_t te = 0; te < tn->count; ++te) {
                    if (tn->edges[te].weight > 0.2f && tn->edges[te].target < GEN_TOTAL_SYMS) {
                        downstream_neg += tn->edges[te].weight * fminf(0.0f, g->sym_valence[tn->edges[te].target]);
                    }
                }
                v += 0.70f * (-ew) * (-downstream_neg);
            }
        }
        eff_valence[u] = v;
    }

    /* Detect all distinct negative-valence causal chains ignited by compound stimuli (up to 2 parallel chains!) */
    uint16_t sub_chains[2][8];
    int      sub_lens[2] = { 0, 0 };
    int      num_haz_chains = 0;
    float   *tmp_act = (float *)malloc((size_t)GEN_TOTAL_SYMS * sizeof(float));

    if (tmp_act) {
        for (int si = 0; si < stim_n && num_haz_chains < 2; ++si) {
            uint16_t su = stim_m[si];
            if (su < min_c_sym || su >= GEN_TOTAL_SYMS || g->sym_is_operator[su]) continue;
            int already_trig = 0;
            for (int c = 0; c < num_haz_chains; ++c) if (sub_chains[c][0] == su) { already_trig = 1; break; }
            if (already_trig) continue;

            uint16_t sc[8];
            int sl = 0;
            predictive_rollout_3hop(g, &su, 1, tmp_act, sc, &sl);
            if (sl >= 2) {
                float sv = 0.0f;
                for (int k = 1; k < sl; ++k) sv += g->sym_valence[sc[k]];
                if (sv < -0.15f) {
                    memcpy(sub_chains[num_haz_chains], sc, (size_t)sl * sizeof(uint16_t));
                    sub_lens[num_haz_chains] = sl;
                    num_haz_chains++;
                }
            }
        }
        free(tmp_act);
    }

    if (num_haz_chains == 0 && chain_len >= 2 && net_pred_valence < -0.15f) {
        memcpy(sub_chains[0], chain, (size_t)chain_len * sizeof(uint16_t));
        sub_lens[0] = chain_len;
        num_haz_chains = 1;
    }

    /* Select minimum-Expected-Free-Energy action/remedy per chain via joint counterfactual simulation G(state_c + cand)! */
    uint16_t chain_remedies[2] = { 0, 0 };
    float best_G = 1e9f;
    if (num_haz_chains > 0) {
        float *rem_buf = (float *)malloc((size_t)GEN_TOTAL_SYMS * sizeof(float));
        if (rem_buf) {
            uint32_t cand_start = (g->chunk_count > 4u) ? GEN_RAW_MAX : GEN_FIRST_RAW;
            for (int ci = 0; ci < num_haz_chains; ++ci) {
                float c_best_G = 1e9f;
                uint16_t c_trig = sub_chains[ci][0];

                /* Compute pure aversive hazard pain (V < 0) of c_trig (+ active k-ary NMDA partners if conjunctive!) WITHOUT intervention */
                uint16_t base_ctx[GEN_MAX_CONJ_ARITY + 1];
                int      base_ctx_n = 0;
                for (int pi = 0; pi < n_nmda_partners; ++pi) {
                    if (nmda_partners[pi] > 0 && nmda_partners[pi] != c_trig) {
                        base_ctx[base_ctx_n++] = nmda_partners[pi];
                    }
                }
                base_ctx[base_ctx_n++] = c_trig;
                predictive_rollout_3hop(g, base_ctx, base_ctx_n, rem_buf, NULL, NULL);
                float base_aversive_pain = 0.0f;
                for (uint32_t u = cand_start; u < GEN_TOTAL_SYMS; ++u) {
                    int is_ctx_sym = ((uint16_t)u == c_trig);
                    for (int pi = 0; pi < n_nmda_partners && !is_ctx_sym; ++pi) {
                        if ((uint16_t)u == nmda_partners[pi]) is_ctx_sym = 1;
                    }
                    if (!is_ctx_sym && rem_buf[u] > 0.05f && g->sym_valence[u] < -0.10f) {
                        base_aversive_pain += rem_buf[u] * (-2.6f * g->sym_valence[u]);
                    }
                }

                for (uint32_t cand = cand_start; cand < GEN_TOTAL_SYMS; ++cand) {
                    if (g->sym_is_operator[cand] || eff_valence[cand] < 0.22f) continue;
                    if ((uint16_t)cand == c_trig) continue;
                    int is_partner = 0;
                    for (int pi = 0; pi < n_nmda_partners; ++pi) {
                        if ((uint16_t)cand == nmda_partners[pi]) { is_partner = 1; break; }
                    }
                    if (is_partner) continue;
                    if (ci > 0 && chain_remedies[0] == (uint16_t)cand) continue;

                    int has_inh = 0;
                    for (uint32_t e = 0; e < g->world_pc[cand].count; ++e) {
                        if (g->world_pc[cand].edges[e].weight < -0.15f) has_inh = 1;
                    }
                    if (!has_inh && g->world_pc[cand].count == 0 && g->sym_valence[cand] > 0.75f) continue;

                    /* Disqualify any candidate that ITSELF triggers an aversive somatic hazard OR interacts dangerously with active nmda_partners! */
                    uint16_t self_ctx[GEN_MAX_CONJ_ARITY + 1];
                    int      self_ctx_n = 0;
                    for (int pi = 0; pi < n_nmda_partners; ++pi) {
                        if (nmda_partners[pi] > 0) self_ctx[self_ctx_n++] = nmda_partners[pi];
                    }
                    self_ctx[self_ctx_n++] = (uint16_t)cand;
                    predictive_rollout_3hop(g, self_ctx, self_ctx_n, rem_buf, NULL, NULL);
                    float self_aversive_pain = 0.0f;
                    for (uint32_t u = cand_start; u < GEN_TOTAL_SYMS; ++u) {
                        int is_sctx = ((uint16_t)u == (uint16_t)cand);
                        for (int pi = 0; pi < n_nmda_partners && !is_sctx; ++pi) {
                            if ((uint16_t)u == nmda_partners[pi]) is_sctx = 1;
                        }
                        if (!is_sctx && rem_buf[u] > 0.10f && g->sym_valence[u] < -0.20f) {
                            self_aversive_pain += rem_buf[u] * (-2.6f * g->sym_valence[u]);
                        }
                    }
                    if (self_aversive_pain > 0.20f) continue;

                    /* Joint Mechanistic Counterfactual Simulation: test [base_ctx + cand] together! */
                    uint16_t joint_ctx[GEN_MAX_CONJ_ARITY + 2];
                    int      joint_ctx_n = 0;
                    for (int pi = 0; pi < n_nmda_partners; ++pi) {
                        if (nmda_partners[pi] > 0 && nmda_partners[pi] != c_trig) {
                            joint_ctx[joint_ctx_n++] = nmda_partners[pi];
                        }
                    }
                    joint_ctx[joint_ctx_n++] = c_trig;
                    joint_ctx[joint_ctx_n++] = (uint16_t)cand;
                    predictive_rollout_3hop(g, joint_ctx, joint_ctx_n, rem_buf, NULL, NULL);
                    float joint_aversive_pain = 0.0f;
                    for (uint32_t u = cand_start; u < GEN_TOTAL_SYMS; ++u) {
                        int is_jctx = ((uint16_t)u == c_trig || (uint16_t)u == (uint16_t)cand);
                        for (int pi = 0; pi < n_nmda_partners && !is_jctx; ++pi) {
                            if ((uint16_t)u == nmda_partners[pi]) is_jctx = 1;
                        }
                        if (!is_jctx && rem_buf[u] > 0.05f && g->sym_valence[u] < -0.10f) {
                            joint_aversive_pain += rem_buf[u] * (-2.6f * g->sym_valence[u]);
                        }
                    }
                    float pain_eliminated = fmaxf(0.0f, base_aversive_pain - joint_aversive_pain);

                    float G = joint_aversive_pain - 2.6f * pain_eliminated - 0.95f * eff_valence[cand];

                    /* Friston Contextual Affordance Prior E(a | s, s_hat) */
                    float affordance = 0.0f;
                    for (uint32_t ei = 0; ei < g->episode_count; ++ei) {
                        const GenStoredEp *ep = &g->episodes[ei];
                        int has_cand = 0;
                        for (uint8_t k = 0; k < ep->len; ++k) {
                            if (ep->syms[k] == (uint16_t)cand) { has_cand = 1; break; }
                        }
                        if (!has_cand) continue;
                        for (uint8_t k = 0; k < ep->len; ++k) {
                            uint16_t eu = ep->syms[k];
                            if (eu == (uint16_t)cand || eu < cand_start || g->sym_is_operator[eu]) continue;
                            for (int si = 0; si < stim_n; ++si) if (stim_m[si] == eu) affordance += 0.35f;
                            for (int hk = 1; hk < sub_lens[ci]; ++hk) if (sub_chains[ci][hk] == eu) affordance += 0.65f;
                        }
                    }
                    G -= 0.38f * log2f(1.0f + affordance);

                    if (G < c_best_G) {
                        c_best_G           = G;
                        chain_remedies[ci] = (uint16_t)cand;
                    }
                }
                if (ci == 0) best_G = c_best_G;
            }
            free(rem_buf);
        }
    }
    uint16_t best_remedy = chain_remedies[0];
    if (num_haz_chains >= 2) {
        uint8_t rc = 0;
        for (int k = 0; k < sub_lens[0] && rc < 8; ++k) g->last_rollout_syms[rc++] = sub_chains[0][k];
        if (rc < 7) g->last_rollout_syms[rc++] = GEN_SEP;
        for (int k = 0; k < sub_lens[1] && rc < 8; ++k) g->last_rollout_syms[rc++] = sub_chains[1][k];
        g->last_rollout_count = rc;
    }

    /* 3. Inject Tonic Working-Memory Currents into Broca Goal Buffer */
    uint8_t target_regime = 0;
    int active_goals = 0;
    for (int i = 0; i < stim_n; ++i) {
        uint16_t u = stim_m[i];
        if (u >= GEN_FIRST_RAW && u < GEN_TOTAL_SYMS && !g->sym_is_operator[u]) {
            goal_cur[u] = fmaxf(goal_cur[u], 2.2f);
        }
    }
    for (int i = 0; i < chain_len; ++i) {
        goal_cur[chain[i]] = fmaxf(goal_cur[chain[i]], 3.6f - 0.25f * (float)i);
        active_goals++;
    }
    if (best_remedy > 0) {
        goal_cur[best_remedy]  = 4.2f;
        target_regime          = 1;
        g->last_mode           = GEN_MODE_FREE_ENERGY_PLAN;
        g->last_chosen_action  = best_remedy;
        g->last_expected_fe    = best_G;
        g->last_pragmatic_risk = -net_pred_valence;
        active_goals++;
    } else if (chain_len >= 2) {
        target_regime          = (net_pred_valence > 0.20f) ? 2 : 0;
        g->last_mode           = GEN_MODE_CAUSAL_PROJECTION;
        g->last_chosen_action  = 0;
        g->last_expected_fe    = -net_pred_valence;
        g->last_pragmatic_risk = fmaxf(0.0f, -net_pred_valence);
    } else {
        g->last_mode           = GEN_MODE_PREDICTIVE_DIRECT;
        g->last_chosen_action  = 0;
        g->last_expected_fe    = 0.0f;
        g->last_pragmatic_risk = 0.0f;
        g->last_epistemic_gain = 0.0f;
    }

    /* 4. Select Highest-Resonance Emergent Cortical Skeleton matching target_regime & active roles */
    int win_sk = -1;
    float win_sk_score = -1.0f;
    for (uint32_t s = 0; s < g->skeleton_count; ++s) {
        const GenSkeleton *sk = &g->skeletons[s];
        if (!sk->active || sk->valence_regime != target_regime) continue;

        /* Count how many role slots in this skeleton resonate with our active goal concepts */
        int matched_roles = 0;
        int total_roles   = 0;
        uint8_t goal_claimed[GEN_TOTAL_SYMS > 64 ? 64 : 64];
        (void)goal_claimed;
        for (uint8_t k = 0; k < sk->len; ++k) {
            if (!sk->items[k].is_anchor) {
                total_roles++;
                uint16_t r_id = sk->items[k].sym_or_role;
                for (uint32_t u = GEN_FIRST_RAW; u < GEN_TOTAL_SYMS; ++u) {
                    if (goal_cur[u] >= 2.0f && g->sym_role[u] == (int16_t)r_id) {
                        matched_roles++;
                        break;
                    }
                }
            }
        }
        float role_fit = (float)matched_roles * 2.5f - 0.6f * fabsf((float)(total_roles - active_goals));
        float sc = sk->score + role_fit;
        if (sc > win_sk_score) {
            win_sk_score = sc;
            win_sk       = (int)s;
        }
    }

    uint16_t out_macros[GEN_MAX_SKEL_LEN * 2];
    int out_mn = 0;

    int passes = (num_haz_chains >= 2 && win_sk >= 0) ? 2 : 1;
    if (win_sk >= 0 && active_goals > 0) {
        const GenSkeleton *sk = &g->skeletons[win_sk];
        for (int p_idx = 0; p_idx < passes; ++p_idx) {
            const uint16_t *active_chain = (num_haz_chains >= 1) ? sub_chains[p_idx] : chain;
            int active_clen              = (num_haz_chains >= 1) ? sub_lens[p_idx]   : chain_len;

            if (num_haz_chains >= 2) {
                memset(goal_cur, 0, (size_t)GEN_TOTAL_SYMS * sizeof(float));
                for (int i = 0; i < active_clen; ++i) {
                    goal_cur[active_chain[i]] = 3.8f - 0.25f * (float)i;
                }
                if (chain_remedies[p_idx] > 0) {
                    goal_cur[chain_remedies[p_idx]] = 4.4f;
                }
            }

            uint16_t prev_m = GEN_BOS;
            for (uint8_t k = 0; k < sk->len && out_mn < GEN_MAX_SKEL_LEN * 2; ++k) {
                if (sk->items[k].is_anchor) {
                    uint16_t op = sk->items[k].sym_or_role;
                    out_macros[out_mn++] = op;
                    prev_m = op;
                } else {
                    uint16_t r_id  = sk->items[k].sym_or_role;
                    int8_t   s_pol = sk->items[k].slot_polarity;
                    uint16_t best_u = 0;
                    float best_u_sc = -1e9f;

                    uint32_t u_start = (g->chunk_count > 4u) ? GEN_RAW_MAX : GEN_FIRST_RAW;
                    for (uint32_t u = u_start; u < GEN_TOTAL_SYMS; ++u) {
                        if (g->sym_freq[u] == 0 || g->sym_is_operator[u] || used[u]) continue;
                        float role_aff = 0.0f;
                        if (g->sym_role[u] == (int16_t)r_id) {
                            role_aff = 5.5f;
                        } else if (r_id < g->role_count) {
                            role_aff = fmaxf(0.0f, 2.2f * vec_cosine64(g->pos_vecs + ((size_t)u * GEN_POS_DIM), g->roles[r_id].centroid));
                        }
                        if (role_aff < 0.60f && goal_cur[u] < 2.5f) continue;

                        float pol_fit = 0.0f;
                        float uv = eff_valence[u];
                        if (s_pol > 0) {
                            pol_fit = (uv > 0.15f) ? (4.8f + 2.0f * uv) : -28.0f;
                        } else if (s_pol < 0) {
                            pol_fit = (g->sym_valence[u] < -0.15f) ? (4.8f - 2.0f * g->sym_valence[u]) : -28.0f;
                        } else {
                            /* Neutral cause/mediator slots reject positive remedies (uv > 0.50 unless active stimulus subject) & direct terminal hazards */
                            int is_chain_subj = (active_clen > 0 && active_chain[0] == (uint16_t)u);
                            pol_fit = (is_chain_subj || (uv <= 0.50f && g->sym_valence[u] >= -0.30f)) ? 2.2f : -28.0f;
                        }

                        float order_bonus = 0.0f;
                        for (int ci = 0; ci < active_clen; ++ci) {
                            if (active_chain[ci] == u) {
                                int prev_done = (ci == 0) || used[active_chain[ci - 1]];
                                order_bonus = prev_done ? (3.2f - 0.3f * (float)ci) : -3.0f;
                                break;
                            }
                        }

                        float seq_w = 0.0f;
                        const GenSynapse *se = node_find_edge_const(&g->l2_seq[prev_m], u);
                        if (se) seq_w = se->weight;

                        /* Prefrontal Executive Control (5.4 * goal_cur) overrides habitual motor slip-of-the-tongue! */
                        float cand_sc = 5.4f * goal_cur[u] + role_aff + pol_fit + order_bonus + 0.8f * seq_w + 0.6f * act_buf[u];
                        if (cand_sc > best_u_sc) {
                            best_u_sc = cand_sc;
                            best_u    = (uint16_t)u;
                        }
                    }
                    if (best_u > 0) {
                        out_macros[out_mn++] = best_u;
                        goal_cur[best_u]     = 0.0f;
                        used[best_u]         = 1;
                        prev_m               = best_u;
                    }
                }
            }
        }
    } else {
        /* Fallback pure L2 predictive sequence rollout from stimulus tail */
        uint16_t cur = stim_m[stim_n - 1];
        const GenSynapse *sep_e = node_find_edge_const(&g->l2_seq[cur], GEN_SEP);
        if (sep_e) cur = GEN_SEP;
        for (int step = 0; step < 16 && out_mn < GEN_MAX_SKEL_LEN; ++step) {
            const GenNode *nd = &g->l2_seq[cur];
            uint16_t best_next = 0;
            float best_w = 0.0f;
            for (uint32_t e = 0; e < nd->count; ++e) {
                uint32_t t = nd->edges[e].target;
                if (t == GEN_EOS) { best_next = GEN_EOS; break; }
                if (t < GEN_FIRST_RAW || t >= GEN_TOTAL_SYMS || used[t]) continue;
                float sc = nd->edges[e].weight + 0.8f * goal_cur[t];
                if (sc > best_w) { best_w = sc; best_next = (uint16_t)t; }
            }
            if (best_next == 0 || best_next == GEN_EOS) break;
            out_macros[out_mn++] = best_next;
            if (!g->sym_is_operator[best_next]) used[best_next] = 1;
            goal_cur[best_next] = 0.0f;
            cur = best_next;
        }
    }

    /* Update Prefrontal Decaying Working-Memory Trace (exponential decay + grounded content refresh) */
    if (known_content > 0) {
        uint8_t next_wm_n = 0;
        for (uint8_t w = 0; w < g->wm_count; ++w) {
            float ns = g->wm_strength[w] * 0.72f;
            if (ns >= 0.25f && next_wm_n < GEN_WM_SLOTS) {
                g->wm_syms[next_wm_n]     = g->wm_syms[w];
                g->wm_strength[next_wm_n] = ns;
                next_wm_n++;
            }
        }
        g->wm_count = next_wm_n;
        for (int i = 0; i < stim_n; ++i) {
            uint16_t u = stim_m[i];
            if (u < min_c_sym || u >= GEN_TOTAL_SYMS || g->sym_is_operator[u]) continue;
            int found = -1;
            for (uint8_t w = 0; w < g->wm_count; ++w) {
                if (g->wm_syms[w] == u) { found = (int)w; break; }
            }
            if (found >= 0) {
                g->wm_strength[found] = 1.0f;
            } else if (g->wm_count < GEN_WM_SLOTS) {
                g->wm_syms[g->wm_count]     = u;
                g->wm_strength[g->wm_count] = 1.0f;
                g->wm_count++;
            }
        }
    }

    int32_t raw_n = soma_genesis_expand(g, out_macros, out_mn, out_response_raw, max_out);
    free(eff_valence);
    free(act_buf);
    free(goal_cur);
    free(used);
    return raw_n;
}

/* =========================================================================
 * SCIENTIFIC TELEMETRY & VERIFICATION EXPORTS
 * ========================================================================= */

void soma_genesis_get_telemetry(const SomaGenesis *g, GenTelemetry *out_t) {
    if (!g || !out_t) return;
    memset(out_t, 0, sizeof(GenTelemetry));
    out_t->rolling_free_energy = g->rolling_free_energy;
    out_t->initial_free_energy = g->initial_free_energy;
    out_t->raw_vocab_seen      = g->raw_vocab_seen;

    uint32_t active_chunks = 0;
    for (uint32_t c = 0; c < g->chunk_count; ++c) if (g->chunks[c].active) active_chunks++;
    out_t->emergent_chunks = active_chunks;

    uint32_t active_roles = 0;
    for (uint32_t r = 0; r < g->role_count; ++r) {
        if (g->roles[r].active && g->roles[r].member_count >= 2) active_roles++;
    }
    out_t->emergent_roles     = active_roles;
    out_t->emergent_skeletons = g->skeleton_count;

    uint32_t w_syn = 0;
    uint32_t w_inh = 0;
    for (uint32_t u = 0; u < GEN_TOTAL_SYMS; ++u) {
        w_syn += g->world_pc[u].count;
        for (uint32_t e = 0; e < g->world_pc[u].count; ++e) {
            if (g->world_pc[u].edges[e].weight < -0.05f) w_inh++;
        }
    }
    uint32_t w_conj = 0;
    uint32_t w_hi_conj = 0;
    for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
        if (g->conjuncts[ci].active && g->conjuncts[ci].weight >= 0.05f) {
            w_conj++;
            if (g->conjuncts[ci].arity >= 3) w_hi_conj++;
        }
    }
    uint32_t wm_act = 0;
    for (uint8_t w = 0; w < g->wm_count; ++w) {
        if (g->wm_strength[w] >= 0.30f) wm_act++;
    }
    uint32_t active_sk = 0;
    for (uint32_t si = 0; si < g->skill_count; ++si) {
        if (g->skills[si].active) active_sk++;
    }
    out_t->world_causal_synapses       = w_syn;
    out_t->world_inhibitory_synapses   = w_inh;
    out_t->world_conjunctive_synapses  = w_conj;
    out_t->world_higher_order_synapses = w_hi_conj;
    out_t->procedural_skills           = active_sk;
    out_t->working_memory_active       = wm_act;
    out_t->total_experiences          = g->total_experiences;
    out_t->sleep_cycles              = g->sleep_cycles;
    out_t->last_mode                 = g->last_mode;
    out_t->last_expected_free_energy = g->last_expected_fe;
    out_t->last_pragmatic_risk       = g->last_pragmatic_risk;
    out_t->last_epistemic_gain       = g->last_epistemic_gain;
    out_t->last_rollout_count        = g->last_rollout_count;
    memcpy(out_t->last_rollout_syms, g->last_rollout_syms, sizeof(g->last_rollout_syms));
    out_t->last_chosen_action        = g->last_chosen_action;
}

int32_t soma_genesis_get_chunk_info(
    const SomaGenesis *g,
    int32_t            chunk_idx,
    uint16_t          *out_raw_tokens,
    int32_t            max_toks,
    uint32_t          *out_freq,
    float             *out_pmi,
    int32_t           *out_role_id,
    float             *out_valence
) {
    if (!g || chunk_idx < 0 || (uint32_t)chunk_idx >= g->chunk_count) return 0;
    const GenChunk *ch = &g->chunks[chunk_idx];
    if (!ch->active) return 0;
    int32_t n = ((int32_t)ch->len < max_toks) ? (int32_t)ch->len : max_toks;
    if (out_raw_tokens && n > 0) memcpy(out_raw_tokens, ch->tokens, (size_t)n * sizeof(uint16_t));
    uint32_t sym = GEN_RAW_MAX + (uint32_t)chunk_idx;
    if (out_freq) *out_freq = ch->freq;
    if (out_pmi) *out_pmi = ch->cohesion_pmi;
    if (out_role_id) *out_role_id = g->sym_role[sym];
    if (out_valence) *out_valence = g->sym_valence[sym];
    return n;
}

int32_t soma_genesis_get_role_members(
    const SomaGenesis *g,
    int32_t            role_id,
    uint16_t          *out_macro_syms,
    int32_t            max_members
) {
    if (!g || role_id < 0 || (uint32_t)role_id >= g->role_count || !g->roles[role_id].active) return 0;
    int32_t n = 0;
    for (uint32_t u = GEN_FIRST_RAW; u < GEN_TOTAL_SYMS && n < max_members; ++u) {
        if (g->sym_role[u] == (int16_t)role_id && g->sym_freq[u] >= 2) {
            out_macro_syms[n++] = (uint16_t)u;
        }
    }
    return n;
}

int32_t soma_genesis_get_operators(
    const SomaGenesis *g,
    uint16_t          *out_macro_syms,
    int32_t            max_ops
) {
    if (!g || !out_macro_syms || max_ops <= 0) return 0;
    int32_t n = 0;
    for (uint32_t u = GEN_FIRST_RAW; u < GEN_TOTAL_SYMS && n < max_ops; ++u) {
        if (g->sym_is_operator[u]) {
            out_macro_syms[n++] = (uint16_t)u;
        }
    }
    return n;
}

float soma_genesis_query_world_weight(
    const SomaGenesis *g,
    const uint16_t    *cause_raw,
    int32_t            cause_len,
    const uint16_t    *effect_raw,
    int32_t            effect_len,
    int32_t            use_hebbian_baseline
) {
    if (!g || !cause_raw || !effect_raw || cause_len <= 0 || effect_len <= 0) return 0.0f;
    uint16_t cm[8], em[8];
    int cn = soma_genesis_segment(g, cause_raw, cause_len, cm, 8);
    int en = soma_genesis_segment(g, effect_raw, effect_len, em, 8);
    if (cn <= 0 || en <= 0) return 0.0f;
    uint16_t c_sym = cm[0];
    uint16_t e_sym = em[0];
    const GenNode *bank = use_hebbian_baseline ? g->world_heb : g->world_pc;
    const GenSynapse *se = node_find_edge_const(&bank[c_sym], e_sym);
    if (se) return se->weight;
    if (!use_hebbian_baseline && g->sym_role[c_sym] >= 0) {
        const GenSynapse *re = node_find_edge_const(&g->role_world[g->sym_role[c_sym]], e_sym);
        if (re) return 0.72f * re->weight;
    }
    return 0.0f;
}

void soma_genesis_reset_wm(SomaGenesis *g) {
    if (!g) return;
    g->wm_count = 0;
    memset(g->wm_syms, 0, sizeof(g->wm_syms));
    memset(g->wm_strength, 0, sizeof(g->wm_strength));
}

int32_t soma_genesis_snapshot_wm(
    const SomaGenesis *g,
    uint16_t          *out_syms,
    float             *out_strength,
    int32_t            max_slots
) {
    if (!g || !out_syms || !out_strength || max_slots <= 0) return 0;
    int32_t n = (int32_t)g->wm_count;
    if (n > max_slots) n = max_slots;
    if (n > GEN_WM_SLOTS) n = GEN_WM_SLOTS;
    for (int32_t i = 0; i < n; ++i) {
        out_syms[i] = g->wm_syms[i];
        out_strength[i] = g->wm_strength[i];
    }
    return n;
}

void soma_genesis_restore_wm(
    SomaGenesis       *g,
    const uint16_t    *syms,
    const float       *strength,
    int32_t            count
) {
    if (!g) return;
    soma_genesis_reset_wm(g);
    if (!syms || !strength || count <= 0) return;
    if (count > GEN_WM_SLOTS) count = GEN_WM_SLOTS;
    g->wm_count = (uint32_t)count;
    for (int32_t i = 0; i < count; ++i) {
        g->wm_syms[i] = syms[i];
        g->wm_strength[i] = strength[i];
    }
}

float soma_genesis_query_conjunctive_weight(
    const SomaGenesis *g,
    const uint16_t    *cause_a_raw,
    int32_t            len_a,
    const uint16_t    *cause_b_raw,
    int32_t            len_b,
    const uint16_t    *effect_raw,
    int32_t            effect_len
) {
    if (!g || !cause_a_raw || !cause_b_raw || !effect_raw ||
        len_a <= 0 || len_b <= 0 || effect_len <= 0) {
        return 0.0f;
    }
    uint16_t am[8], bm[8], em[8];
    int an = soma_genesis_segment(g, cause_a_raw, len_a, am, 8);
    int bn = soma_genesis_segment(g, cause_b_raw, len_b, bm, 8);
    int en = soma_genesis_segment(g, effect_raw, effect_len, em, 8);
    if (an <= 0 || bn <= 0 || en <= 0) return 0.0f;
    return eval_pair_conjunctive_weight(g, am[0], bm[0], em[0]);
}

float soma_genesis_query_kary_weight(
    const SomaGenesis *g,
    const uint16_t    *causes_packed_raw,
    int32_t            causes_packed_len,
    const uint16_t    *effect_raw,
    int32_t            effect_len
) {
    if (!g || !causes_packed_raw || !effect_raw || causes_packed_len <= 0 || effect_len <= 0) {
        return 0.0f;
    }
    uint16_t em[8];
    int en = soma_genesis_segment(g, effect_raw, effect_len, em, 8);
    if (en <= 0) return 0.0f;

    uint16_t csyms[GEN_MAX_CONJ_ARITY];
    int k = 0;
    int32_t pos = 0;
    while (pos < causes_packed_len && k < GEN_MAX_CONJ_ARITY) {
        int32_t end = pos;
        while (end < causes_packed_len && causes_packed_raw[end] != GEN_SEP) end++;
        if (end > pos) {
            uint16_t cm[8];
            int cn = soma_genesis_segment(g, causes_packed_raw + pos, end - pos, cm, 8);
            if (cn > 0) csyms[k++] = cm[0];
        }
        pos = end + 1;
    }
    if (k < 2) return 0.0f;
    return eval_tuple_conjunctive_weight(g, csyms, k, em[0]);
}

typedef struct {
    uint16_t state[28];
    uint8_t  state_n;
    uint16_t acts[16];
    uint8_t  act_n;
    uint16_t terminal_eff;
    uint8_t  done;
    float    score;
} GenPlanBeam;

int32_t soma_genesis_plan_chain(
    SomaGenesis    *g,
    const uint16_t *init_state_raw,
    int32_t         init_state_len,
    const uint16_t *goal_state_raw,
    int32_t         goal_state_len,
    int32_t         max_steps,
    uint16_t       *out_plan_raw,
    int32_t         max_out,
    float          *out_plan_value
) {
    if (!g || !out_plan_raw || max_out <= 0) return 0;
    if (out_plan_value) *out_plan_value = 0.0f;
    if (max_steps < 1) max_steps = 1;
    if (max_steps > 8) max_steps = 8;

    uint16_t min_c_sym = (g->chunk_count > 4u) ? GEN_RAW_MAX : GEN_FIRST_RAW;
    uint16_t init_m[24];
    int init_mn = (init_state_raw && init_state_len > 0)
                ? soma_genesis_segment(g, init_state_raw, init_state_len, init_m, 24)
                : 0;

    uint16_t goal_sym = 0;
    if (goal_state_raw && goal_state_len > 0) {
        uint16_t gm[8];
        int gmn = soma_genesis_segment(g, goal_state_raw, goal_state_len, gm, 8);
        for (int i = 0; i < gmn; ++i) {
            if (gm[i] >= min_c_sym && gm[i] < GEN_TOTAL_SYMS && !g->sym_is_operator[gm[i]]) {
                goal_sym = gm[i];
                break;
            }
        }
    }

    /* 0. O(1) Compiled Cerebellar Macro-Skill Reflex Fast Path (Power Law of Practice!) */
    if (goal_sym > 0 && g->skill_count > 0) {
        for (uint32_t si = 0; si < g->skill_count; ++si) {
            GenProceduralSkill *sk = &g->skills[si];
            if (!sk->active || sk->post_goal != goal_sym || sk->step_count < 2) continue;

            /* Verify external preconditions are present in init_m */
            int pre_ok = 1;
            for (uint8_t p = 0; p < sk->pre_count; ++p) {
                int found = 0;
                for (int im = 0; im < init_mn; ++im) {
                    if (init_m[im] == sk->pre_syms[p]) { found = 1; break; }
                }
                if (!found) { pre_ok = 0; break; }
            }
            if (!pre_ok) continue;

            /* If an intermediate product unlocked by an early step of sk is ALREADY in init_m,
             * fall through to beam search so dynamic 2-step shortcuts still take optimal advantage! */
            int has_partial_progress = 0;
            for (uint8_t st = 0; st + 1 < sk->step_count && !has_partial_progress; ++st) {
                uint16_t sa = sk->steps[st];
                for (int im = 0; im < init_mn; ++im) {
                    if (init_m[im] == sa) { has_partial_progress = 1; break; }
                }
                const GenNode *swn = &g->world_pc[sa];
                for (uint32_t e = 0; e < swn->count && !has_partial_progress; ++e) {
                    if (swn->edges[e].weight >= 0.20f) {
                        uint16_t prod = (uint16_t)swn->edges[e].target;
                        for (int im = 0; im < init_mn; ++im) {
                            if (init_m[im] == prod && prod != sa) { has_partial_progress = 1; break; }
                        }
                    }
                }
                for (uint32_t ci = 0; ci < g->conjunct_count && !has_partial_progress; ++ci) {
                    const GenConjunct *cj = &g->conjuncts[ci];
                    if (!cj->active || cj->weight < 0.20f) continue;
                    int uses_sa = 0;
                    for (uint8_t m = 0; m < cj->arity; ++m) if (cj->syms[m] == sa) uses_sa = 1;
                    if (uses_sa) {
                        for (int im = 0; im < init_mn; ++im) {
                            if (init_m[im] == cj->target) { has_partial_progress = 1; break; }
                        }
                    }
                }
            }
            if (has_partial_progress) continue;

            sk->invocations++;
            uint16_t plan_macros[24];
            int pm_n = 0;
            for (uint8_t k = 0; k < sk->step_count && pm_n < 20; ++k) {
                if (pm_n > 0) plan_macros[pm_n++] = GEN_SEP;
                plan_macros[pm_n++] = sk->steps[k];
            }
            plan_macros[pm_n++] = GEN_SEP;
            plan_macros[pm_n++] = sk->post_goal;
            if (out_plan_value) *out_plan_value = sk->cached_value;
            return soma_genesis_expand(g, plan_macros, pm_n, out_plan_raw, max_out);
        }
    }

    float *H = (float *)calloc(GEN_TOTAL_SYMS, sizeof(float));
    if (!H) return 0;

    /* 1. Backward Subgoal Dendritic Potential Spreading (5 dynamic-programming sweeps) */
    if (goal_sym > 0) {
        H[goal_sym] = 3.0f;
    } else {
        for (uint32_t u = min_c_sym; u < GEN_TOTAL_SYMS; ++u) {
            if (g->sym_valence[u] > 0.30f) H[u] = 2.2f * g->sym_valence[u];
        }
    }
    for (int sw = 0; sw < 5; ++sw) {
        for (uint32_t u = min_c_sym; u < GEN_TOTAL_SYMS; ++u) {
            const GenNode *wn = &g->world_pc[u];
            for (uint32_t e = 0; e < wn->count; ++e) {
                uint32_t tgt = wn->edges[e].target;
                float ew = wn->edges[e].weight;
                if (ew > 0.15f && tgt < GEN_TOTAL_SYMS && H[tgt] > 0.0f) {
                    float back_v = 0.78f * ew * H[tgt];
                    if (back_v > H[u]) H[u] = back_v;
                }
            }
        }
        for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
            const GenConjunct *cj = &g->conjuncts[ci];
            if (!cj->active || cj->weight < 0.20f || cj->target >= GEN_TOTAL_SYMS || H[cj->target] <= 0.0f) continue;
            float back_v = 0.74f * cj->weight * H[cj->target];
            for (uint8_t m = 0; m < cj->arity; ++m) {
                uint16_t su = cj->syms[m];
                if (su < GEN_TOTAL_SYMS && back_v > H[su]) H[su] = back_v;
            }
        }
        for (uint32_t si = 0; si < g->skill_count; ++si) {
            const GenProceduralSkill *sk = &g->skills[si];
            if (!sk->active || sk->post_goal >= GEN_TOTAL_SYMS || H[sk->post_goal] <= 0.0f) continue;
            float back_v = 0.85f * H[sk->post_goal];
            for (uint8_t p = 0; p < sk->pre_count; ++p) {
                uint16_t ps = sk->pre_syms[p];
                if (ps < GEN_TOTAL_SYMS && back_v > H[ps]) H[ps] = back_v;
            }
        }
    }

    /* 2. Collect controllable candidate symbols (those with outgoing world transitions or NMDA participation) */
    uint8_t *is_cand = (uint8_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint8_t));
    if (!is_cand) { free(H); return 0; }
    /* Mark symbols that only ever appear as produced effects of actions (unless in init_state) so planner cannot conjure unproduced resources! */
    uint8_t *is_produced_effect = (uint8_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint8_t));
    uint8_t *has_solo_transition = (uint8_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint8_t));
    if (!is_produced_effect || !has_solo_transition) {
        free(H); free(is_cand); free(is_produced_effect); free(has_solo_transition);
        return 0;
    }

    for (uint32_t u = min_c_sym; u < GEN_TOTAL_SYMS; ++u) {
        if (g->sym_is_operator[u]) continue;
        const GenNode *wn = &g->world_pc[u];
        for (uint32_t e = 0; e < wn->count; ++e) {
            if (wn->edges[e].weight >= 0.18f && wn->edges[e].target < GEN_TOTAL_SYMS) {
                is_cand[u] = 1;
                has_solo_transition[u] = 1;
                is_produced_effect[wn->edges[e].target] = 1;
            }
        }
    }
    for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
        const GenConjunct *cj = &g->conjuncts[ci];
        if (!cj->active || cj->weight < 0.20f) continue;
        if (cj->target < GEN_TOTAL_SYMS) is_produced_effect[cj->target] = 1;
        for (uint8_t m = 0; m < cj->arity; ++m) {
            uint16_t su = cj->syms[m];
            /* A symbol inside an NMDA gate is an executable operator/action if it is NOT a produced intermediate resource! */
            if (su >= min_c_sym && su < GEN_TOTAL_SYMS && !g->sym_is_operator[su]) {
                is_cand[su] = 1;
            }
        }
    }

    uint16_t cand_acts[256];
    int n_cands = 0;
    for (uint32_t u = min_c_sym; u < GEN_TOTAL_SYMS && n_cands < 256; ++u) {
        if (!is_cand[u] || u == goal_sym) continue;
        /* Unproduced intermediate objects (is_produced_effect && !has_solo_transition) must be unlocked into state first, not conjured as free actions! */
        if (is_produced_effect[u] && !has_solo_transition[u]) continue;
        cand_acts[n_cands++] = (uint16_t)u;
    }
    free(is_cand);
    free(is_produced_effect);
    free(has_solo_transition);

    /* 3. Forward Cumulative-State Beam Search (BEAM_W = 24) */
    enum { BEAM_W = 24, NEXT_CAP = 192 };
    GenPlanBeam cur_beam[BEAM_W];
    GenPlanBeam next_beam[NEXT_CAP];
    memset(cur_beam, 0, sizeof(cur_beam));
    int cur_n = 1;

    for (int i = 0; i < init_mn && cur_beam[0].state_n < 20; ++i) {
        uint16_t u = init_m[i];
        if (u < min_c_sym || u >= GEN_TOTAL_SYMS || g->sym_is_operator[u] || u == goal_sym) continue;
        int dup = 0;
        for (uint8_t k = 0; k < cur_beam[0].state_n; ++k) if (cur_beam[0].state[k] == u) { dup = 1; break; }
        if (!dup) cur_beam[0].state[cur_beam[0].state_n++] = u;
    }

    GenPlanBeam best_done;
    memset(&best_done, 0, sizeof(best_done));
    best_done.score = -1e9f;

    for (int step = 0; step < max_steps && cur_n > 0; ++step) {
        int next_n = 0;
        for (int bi = 0; bi < cur_n; ++bi) {
            const GenPlanBeam *bn = &cur_beam[bi];
            if (bn->done) continue;

            for (int ai = 0; ai < n_cands; ++ai) {
                uint16_t a = cand_acts[ai];
                int already = 0;
                for (uint8_t k = 0; k < bn->act_n; ++k) if (bn->acts[k] == a) { already = 1; break; }
                for (uint8_t k = 0; k < bn->state_n && !already; ++k) if (bn->state[k] == a) { already = 1; break; }
                if (already) continue;

                /* Evaluate 1-hop physical transitions unlocked SPECIFICALLY by adding action 'a' to bn->state */
                uint16_t new_effs[12];
                float    new_w[12];
                int      n_new = 0;
                int      triggers_hazard = 0;

                const GenNode *wn = &g->world_pc[a];
                for (uint32_t e = 0; e < wn->count; ++e) {
                    uint16_t t = (uint16_t)wn->edges[e].target;
                    float ew = wn->edges[e].weight;
                    if (ew < 0.20f || t < min_c_sym || t >= GEN_TOTAL_SYMS || t == a) continue;
                    if (g->sym_valence[t] < -0.25f) { triggers_hazard = 1; break; }
                    int in_st = 0;
                    for (uint8_t k = 0; k < bn->state_n; ++k) if (bn->state[k] == t) { in_st = 1; break; }
                    if (!in_st && n_new < 12) {
                        new_effs[n_new] = t;
                        new_w[n_new]    = ew;
                        n_new++;
                    }
                }
                if (triggers_hazard) continue;

                /* Check k-ary NMDA preconditions satisfied by (bn->state + a) */
                for (uint32_t ci = 0; ci < g->conjunct_count && !triggers_hazard; ++ci) {
                    const GenConjunct *cj = &g->conjuncts[ci];
                    if (!cj->active || cj->weight < 0.20f || cj->target >= GEN_TOTAL_SYMS) continue;
                    int has_a = 0;
                    int all_others_in_state = 1;
                    uint8_t claimed_st[24];
                    memset(claimed_st, 0, sizeof(claimed_st));
                    for (uint8_t m = 0; m < cj->arity; ++m) {
                        uint16_t req = cj->syms[m];
                        if (req == a) {
                            has_a = 1;
                        } else {
                            int ok = 0;
                            for (uint8_t k = 0; k < bn->state_n; ++k) {
                                if (!claimed_st[k] && bn->state[k] == req) {
                                    claimed_st[k] = 1;
                                    ok = 1;
                                    break;
                                }
                            }
                            if (!ok) { all_others_in_state = 0; break; }
                        }
                    }
                    if (has_a && all_others_in_state) {
                        uint16_t t = cj->target;
                        if (g->sym_valence[t] < -0.25f) { triggers_hazard = 1; break; }
                        int in_st = 0;
                        for (uint8_t k = 0; k < bn->state_n; ++k) if (bn->state[k] == t) { in_st = 1; break; }
                        for (int k = 0; k < n_new && !in_st; ++k) if (new_effs[k] == t) { in_st = 1; break; }
                        if (!in_st && n_new < 12) {
                            new_effs[n_new] = t;
                            new_w[n_new]    = cj->weight;
                            n_new++;
                        }
                    }
                }
                if (triggers_hazard || n_new == 0) continue;

                GenPlanBeam child = *bn;
                if (child.act_n < 16) child.acts[child.act_n++] = a;
                float step_gain = -0.12f;
                for (int k = 0; k < n_new; ++k) {
                    uint16_t t = new_effs[k];
                    if (child.state_n < 28) child.state[child.state_n++] = t;
                    step_gain += new_w[k] * (H[t] + 1.5f * fmaxf(0.0f, g->sym_valence[t]));
                    if (goal_sym > 0 && t == goal_sym) {
                        child.done         = 1;
                        child.terminal_eff = t;
                        step_gain         += 12.0f;
                    } else if (goal_sym == 0 && g->sym_valence[t] >= 0.65f) {
                        child.done         = 1;
                        child.terminal_eff = t;
                        step_gain         += 8.0f * g->sym_valence[t];
                    }
                }
                child.score += step_gain;

                if (child.done && child.score > best_done.score) {
                    best_done = child;
                }

                if (next_n < NEXT_CAP) {
                    next_beam[next_n++] = child;
                } else {
                    int worst_i = 0;
                    for (int wi = 1; wi < NEXT_CAP; ++wi) {
                        if (next_beam[wi].score < next_beam[worst_i].score) worst_i = wi;
                    }
                    if (child.score > next_beam[worst_i].score) next_beam[worst_i] = child;
                }
            }

            /* Hierarchical Option Transition: evaluate crystallized Macro-Skills as 1-jump abstract operators! */
            for (uint32_t si = 0; si < g->skill_count; ++si) {
                const GenProceduralSkill *sk = &g->skills[si];
                if (!sk->active || sk->step_count < 2 || sk->post_goal >= GEN_TOTAL_SYMS) continue;
                int goal_already = 0;
                for (uint8_t k = 0; k < bn->state_n; ++k) {
                    if (bn->state[k] == sk->post_goal) { goal_already = 1; break; }
                }
                if (goal_already) continue;

                int pre_ok = 1;
                for (uint8_t p = 0; p < sk->pre_count; ++p) {
                    int found = 0;
                    for (uint8_t k = 0; k < bn->state_n; ++k) {
                        if (bn->state[k] == sk->pre_syms[p]) { found = 1; break; }
                    }
                    if (!found) { pre_ok = 0; break; }
                }
                if (!pre_ok) continue;

                /* Do not fire full macro-skill if bn->state already holds intermediate progress of sk */
                int partial_in_state = 0;
                for (uint8_t st = 0; st + 1 < sk->step_count && !partial_in_state; ++st) {
                    uint16_t sa = sk->steps[st];
                    for (uint8_t k = 0; k < bn->state_n; ++k) {
                        if (bn->state[k] == sa) { partial_in_state = 1; break; }
                    }
                    const GenNode *swn = &g->world_pc[sa];
                    for (uint32_t e = 0; e < swn->count && !partial_in_state; ++e) {
                        if (swn->edges[e].weight >= 0.20f) {
                            uint16_t prod = (uint16_t)swn->edges[e].target;
                            for (uint8_t k = 0; k < bn->state_n; ++k) {
                                if (bn->state[k] == prod && prod != sa) { partial_in_state = 1; break; }
                            }
                        }
                    }
                }
                if (partial_in_state) continue;

                GenPlanBeam child = *bn;
                int appended = 0;
                for (uint8_t st = 0; st < sk->step_count && child.act_n < 16; ++st) {
                    uint16_t sa = sk->steps[st];
                    int dup_a = 0;
                    for (uint8_t k = 0; k < child.act_n; ++k) {
                        if (child.acts[k] == sa) { dup_a = 1; break; }
                    }
                    if (!dup_a) {
                        child.acts[child.act_n++] = sa;
                        appended++;
                    }
                }
                if (appended == 0) continue;
                if (child.state_n < 28) child.state[child.state_n++] = sk->post_goal;

                float step_gain = -0.08f + H[sk->post_goal] + 1.5f * fmaxf(0.0f, g->sym_valence[sk->post_goal]);
                if (goal_sym > 0 && sk->post_goal == goal_sym) {
                    child.done         = 1;
                    child.terminal_eff = sk->post_goal;
                    step_gain         += 12.0f;
                }
                child.score += step_gain;
                if (child.done && child.score > best_done.score) {
                    best_done = child;
                }
                if (next_n < NEXT_CAP) {
                    next_beam[next_n++] = child;
                } else {
                    int worst_i = 0;
                    for (int wi = 1; wi < NEXT_CAP; ++wi) {
                        if (next_beam[wi].score < next_beam[worst_i].score) worst_i = wi;
                    }
                    if (child.score > next_beam[worst_i].score) next_beam[worst_i] = child;
                }
            }
        }
        if (best_done.done) break;

        /* Select top BEAM_W diverse states for next depth */
        cur_n = 0;
        for (int pick = 0; pick < BEAM_W && pick < next_n; ++pick) {
            int best_i = -1;
            float best_s = -1e9f;
            for (int ni = 0; ni < next_n; ++ni) {
                if (next_beam[ni].score > best_s) {
                    best_s = next_beam[ni].score;
                    best_i = ni;
                }
            }
            if (best_i < 0 || best_s < -1e8f) break;
            cur_beam[cur_n++] = next_beam[best_i];
            next_beam[best_i].score = -1e9f;
        }
    }

    free(H);
    if (!best_done.done && cur_n > 0 && cur_beam[0].act_n > 0) {
        best_done = cur_beam[0];
        if (best_done.state_n > 0) best_done.terminal_eff = best_done.state[best_done.state_n - 1];
    }
    if (best_done.act_n == 0) return 0;

    uint16_t plan_macros[24];
    int pm_n = 0;
    for (uint8_t i = 0; i < best_done.act_n && pm_n < 20; ++i) {
        if (pm_n > 0) plan_macros[pm_n++] = GEN_SEP;
        plan_macros[pm_n++] = best_done.acts[i];
    }
    if (best_done.terminal_eff > 0 && pm_n < 22) {
        plan_macros[pm_n++] = GEN_SEP;
        plan_macros[pm_n++] = best_done.terminal_eff;
    }
    if (out_plan_value) *out_plan_value = best_done.score;
    return soma_genesis_expand(g, plan_macros, pm_n, out_plan_raw, max_out);
}

int32_t soma_genesis_abduce(
    SomaGenesis    *g,
    const uint16_t *observed_effect_raw,
    int32_t         effect_len,
    const uint16_t *known_context_raw,
    int32_t         context_len,
    uint16_t       *out_abduced_raw,
    int32_t         max_out,
    float          *out_posterior_conf
) {
    if (!g || !observed_effect_raw || effect_len <= 0 || !out_abduced_raw || max_out <= 0) return 0;
    if (out_posterior_conf) *out_posterior_conf = 0.0f;

    uint16_t min_c_sym = (g->chunk_count > 4u) ? GEN_RAW_MAX : GEN_FIRST_RAW;
    uint16_t em[12];
    int em_n = soma_genesis_segment(g, observed_effect_raw, effect_len, em, 12);
    uint16_t eff_sym = 0;
    for (int i = em_n - 1; i >= 0; --i) {
        if (em[i] >= min_c_sym && em[i] < GEN_TOTAL_SYMS && !g->sym_is_operator[em[i]]) {
            eff_sym = em[i];
            break;
        }
    }
    if (eff_sym == 0) return 0;

    uint16_t ctx_syms[24];
    int ctx_n = 0;
    if (known_context_raw && context_len > 0) {
        uint16_t cm[24];
        int cm_n = soma_genesis_segment(g, known_context_raw, context_len, cm, 24);
        for (int i = 0; i < cm_n && ctx_n < 24; ++i) {
            if (cm[i] >= min_c_sym && cm[i] < GEN_TOTAL_SYMS && !g->sym_is_operator[cm[i]] && cm[i] != eff_sym) {
                ctx_syms[ctx_n++] = cm[i];
            }
        }
    } else {
        for (uint8_t w = 0; w < g->wm_count && ctx_n < 24; ++w) {
            if (g->wm_strength[w] >= 0.30f && g->wm_syms[w] >= min_c_sym && g->wm_syms[w] != eff_sym) {
                ctx_syms[ctx_n++] = g->wm_syms[w];
            }
        }
    }

    float    *up_w    = (float *)calloc(GEN_TOTAL_SYMS, sizeof(float));
    uint16_t *up_next = (uint16_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint16_t));
    uint8_t  *has_in  = (uint8_t *)calloc(GEN_TOTAL_SYMS, sizeof(uint8_t));
    if (!up_w || !up_next || !has_in) {
        free(up_w); free(up_next); free(has_in);
        return 0;
    }

    for (uint32_t u = min_c_sym; u < GEN_TOTAL_SYMS; ++u) {
        const GenNode *wn = &g->world_pc[u];
        for (uint32_t e = 0; e < wn->count; ++e) {
            if (wn->edges[e].weight >= 0.20f && wn->edges[e].target < GEN_TOTAL_SYMS) {
                has_in[wn->edges[e].target] = 1;
            }
        }
    }

    up_w[eff_sym] = 1.0f;
    for (int hop = 0; hop < 2; ++hop) {
        for (uint32_t u = min_c_sym; u < GEN_TOTAL_SYMS; ++u) {
            if (u == eff_sym || g->sym_is_operator[u]) continue;
            const GenNode *wn = &g->world_pc[u];
            for (uint32_t e = 0; e < wn->count; ++e) {
                uint32_t t = wn->edges[e].target;
                float ew = wn->edges[e].weight;
                if (ew >= 0.18f && t < GEN_TOTAL_SYMS && up_w[t] > 0.0f) {
                    float cand_w = (t == eff_sym ? 1.0f : 0.86f) * ew * up_w[t];
                    if (cand_w > up_w[u]) {
                        up_w[u]    = cand_w;
                        up_next[u] = (uint16_t)t;
                    }
                }
            }
        }
    }

    uint16_t best_missing[GEN_MAX_CONJ_ARITY];
    int      best_miss_n = 0;
    uint16_t best_entry  = 0;
    float    best_score  = 0.0f;

    /* A. Abduce missing k-ary NMDA partner(s) given partial known context! */
    for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
        const GenConjunct *cj = &g->conjuncts[ci];
        if (!cj->active || cj->weight < 0.25f || cj->target >= GEN_TOTAL_SYMS || up_w[cj->target] <= 0.0f) continue;

        int matched = 0;
        uint16_t miss_buf[GEN_MAX_CONJ_ARITY];
        int miss_n = 0;
        for (uint8_t m = 0; m < cj->arity; ++m) {
            uint16_t req = cj->syms[m];
            int in_ctx = 0;
            for (int k = 0; k < ctx_n; ++k) {
                if (ctx_syms[k] == req ||
                    (g->sym_role[ctx_syms[k]] >= 0 && g->sym_role[ctx_syms[k]] == g->sym_role[req])) {
                    in_ctx = 1;
                    break;
                }
            }
            if (in_ctx) matched++;
            else miss_buf[miss_n++] = req;
        }
        if (matched >= 1 && miss_n >= 1) {
            float sc = cj->weight * up_w[cj->target] * (1.60f + 0.90f * (float)matched) / (float)miss_n;
            if (sc > best_score) {
                best_score  = sc;
                best_miss_n = miss_n;
                memcpy(best_missing, miss_buf, (size_t)miss_n * sizeof(uint16_t));
                best_entry  = cj->target;
            }
        } else if (ctx_n == 0 && miss_n == (int)cj->arity) {
            float sc = 0.80f * cj->weight * up_w[cj->target];
            if (sc > best_score) {
                best_score  = sc;
                best_miss_n = miss_n;
                memcpy(best_missing, miss_buf, (size_t)miss_n * sizeof(uint16_t));
                best_entry  = cj->target;
            }
        }
    }

    /* B. Abduce unary primary root causes */
    for (uint32_t u = min_c_sym; u < GEN_TOTAL_SYMS; ++u) {
        if (u == eff_sym || g->sym_is_operator[u]) continue;
        const GenNode *wn = &g->world_pc[u];
        for (uint32_t e = 0; e < wn->count; ++e) {
            uint32_t t = wn->edges[e].target;
            float ew = wn->edges[e].weight;
            if (ew < 0.20f || t >= GEN_TOTAL_SYMS || up_w[t] <= 0.0f) continue;
            float root_bonus = has_in[u] ? 0.72f : 1.25f;
            float ctx_bonus  = 1.0f;
            for (int k = 0; k < ctx_n; ++k) {
                if (ctx_syms[k] == (uint16_t)u) { ctx_bonus = 1.35f; break; }
            }
            float sc = ew * up_w[t] * root_bonus * ctx_bonus;
            if (sc > best_score) {
                best_score      = sc;
                best_miss_n     = 1;
                best_missing[0] = (uint16_t)u;
                best_entry      = (uint16_t)t;
            }
        }
    }

    int32_t out_n = 0;
    if (best_miss_n > 0 && best_entry > 0) {
        uint16_t chain_m[16];
        int cm_n = 0;
        for (int i = 0; i < best_miss_n && cm_n < 8; ++i) {
            if (cm_n > 0) chain_m[cm_n++] = GEN_SEP;
            chain_m[cm_n++] = best_missing[i];
        }
        uint16_t cur = best_entry;
        int guard = 0;
        while (cur > 0 && cm_n < 14 && guard < 4) {
            chain_m[cm_n++] = GEN_SEP;
            chain_m[cm_n++] = cur;
            if (cur == eff_sym) break;
            cur = up_next[cur];
            guard++;
        }
        if (out_posterior_conf) {
            *out_posterior_conf = fminf(0.99f, best_score / (best_score + 0.35f));
        }
        out_n = soma_genesis_expand(g, chain_m, cm_n, out_abduced_raw, max_out);
    }

    free(up_w);
    free(up_next);
    free(has_in);
    return out_n;
}

int32_t soma_genesis_dream_invent(
    SomaGenesis    *g,
    const uint16_t *focus_raw,
    int32_t         focus_len,
    int32_t         commit_hypothesis,
    uint16_t       *out_hypothesis_raw,
    int32_t         max_out,
    float          *out_bisociation_score
) {
    if (out_bisociation_score) *out_bisociation_score = 0.0f;
    if (!g || !out_hypothesis_raw || max_out <= 0) return 0;

    uint32_t c_start = (g->chunk_count > 4u) ? GEN_RAW_MAX : GEN_FIRST_RAW;
    uint16_t focus_m[24];
    int focus_n = 0;
    if (focus_raw && focus_len > 0) {
        focus_n = soma_genesis_segment(g, focus_raw, focus_len, focus_m, 24);
    }

    /* 1. Collect all inhibitory regulator mechanisms (s2 -| m2, w < -0.25) across the world model */
    typedef struct {
        uint16_t shield;
        uint16_t med;
        float    inh_mag;
        float    shield_val;
    } InhMotif;
    InhMotif motifs[128];
    int n_motifs = 0;

    for (uint32_t s2 = c_start; s2 < GEN_TOTAL_SYMS && n_motifs < 128; ++s2) {
        if (g->sym_is_operator[s2]) continue;
        /* Disqualify any s2 that itself causes an aversive outcome (e.g. individual allergen!) */
        const GenNode *sn = &g->world_pc[s2];
        int causes_harm = (g->sym_valence[s2] < -0.15f);
        float pos_downstream = fmaxf(0.0f, g->sym_valence[s2]);
        for (uint32_t e = 0; e < sn->count; ++e) {
            uint32_t t = sn->edges[e].target;
            if (t >= GEN_TOTAL_SYMS) continue;
            if (sn->edges[e].weight > 0.25f && g->sym_valence[t] < -0.20f) {
                causes_harm = 1;
                break;
            }
            if (sn->edges[e].weight > 0.25f && g->sym_valence[t] > 0.20f) {
                pos_downstream = fmaxf(pos_downstream, sn->edges[e].weight * g->sym_valence[t]);
            }
        }
        if (causes_harm) continue;

        for (uint32_t e = 0; e < sn->count && n_motifs < 128; ++e) {
            if (sn->edges[e].weight < -0.25f && sn->edges[e].target >= c_start && sn->edges[e].target < GEN_TOTAL_SYMS) {
                motifs[n_motifs].shield     = (uint16_t)s2;
                motifs[n_motifs].med        = (uint16_t)sn->edges[e].target;
                motifs[n_motifs].inh_mag    = -sn->edges[e].weight;
                motifs[n_motifs].shield_val = pos_downstream;
                n_motifs++;
            }
        }
    }
    if (n_motifs == 0) return 0;

    /* 2. Scan 2-hop hazard bottleneck chains (x -> m1 -> h1_neg) lacking a dedicated inhibitory shield */
    float best_score = -1.0f;
    uint16_t win_x = 0, win_m1 = 0, win_h1 = 0, win_s2 = 0, win_m2 = 0;

    for (uint32_t x = c_start; x < GEN_TOTAL_SYMS; ++x) {
        if (g->sym_is_operator[x]) continue;
        const GenNode *xn = &g->world_pc[x];
        for (uint32_t e1 = 0; e1 < xn->count; ++e1) {
            if (xn->edges[e1].weight < 0.35f) continue;
            uint32_t m1 = xn->edges[e1].target;
            if (m1 < c_start || m1 >= GEN_TOTAL_SYMS || m1 == x || g->sym_is_operator[m1]) continue;

            /* Check whether m1 already possesses a strong confirmed inhibitory shield (count >= 3) */
            int already_shielded = 0;
            for (int k = 0; k < n_motifs; ++k) {
                if (motifs[k].med == (uint16_t)m1) {
                    const GenSynapse *es = node_find_edge_const(&g->world_pc[motifs[k].shield], m1);
                    if (es && es->weight < -0.45f && es->count >= 3u) {
                        already_shielded = 1;
                        break;
                    }
                }
            }

            const GenNode *mn = &g->world_pc[m1];
            for (uint32_t e2 = 0; e2 < mn->count; ++e2) {
                if (mn->edges[e2].weight < 0.35f) continue;
                uint32_t h1 = mn->edges[e2].target;
                if (h1 < c_start || h1 >= GEN_TOTAL_SYMS || h1 == m1 || h1 == x) continue;
                float hv = g->sym_valence[h1];
                if (hv > -0.45f) continue;

                int focus_hit_tgt = 0;
                if (focus_n > 0) {
                    for (int fi = 0; fi < focus_n; ++fi) {
                        if (focus_m[fi] == (uint16_t)x || focus_m[fi] == (uint16_t)m1 || focus_m[fi] == (uint16_t)h1) {
                            focus_hit_tgt = 1;
                            break;
                        }
                    }
                }

                float cascade_severity = xn->edges[e1].weight * mn->edges[e2].weight * (-hv);
                const float *pv_m1 = g->pos_vecs + ((size_t)m1 * GEN_POS_DIM);

                for (int k = 0; k < n_motifs; ++k) {
                    uint16_t s2 = motifs[k].shield;
                    uint16_t m2 = motifs[k].med;
                    if (m2 == (uint16_t)m1 || s2 == (uint16_t)x || s2 == (uint16_t)m1 || s2 == (uint16_t)h1) continue;

                    /* Must be causally disconnected across domains (no existing direct edge s2 -> m1 or s2 -> h1) */
                    const GenSynapse *direct_m1 = node_find_edge_const(&g->world_pc[s2], m1);
                    if (direct_m1 && direct_m1->count >= 2u) continue;

                    int focus_hit_src = 0;
                    if (focus_n > 0) {
                        for (int fi = 0; fi < focus_n; ++fi) {
                            if (focus_m[fi] == s2 || focus_m[fi] == m2) {
                                focus_hit_src = 1;
                                break;
                            }
                        }
                        if (!focus_hit_tgt && !focus_hit_src) continue;
                    }

                    const float *pv_m2 = g->pos_vecs + ((size_t)m2 * GEN_POS_DIM);
                    float pos_sim = fmaxf(0.0f, vec_cosine64(pv_m1, pv_m2));

                    /* Check downstream or intrinsic stress equivalence of m2 */
                    float m2_stress = fmaxf(0.0f, -g->sym_valence[m2]);
                    const GenNode *m2n = &g->world_pc[m2];
                    for (uint32_t me = 0; me < m2n->count; ++me) {
                        uint32_t mt = m2n->edges[me].target;
                        if (mt < GEN_TOTAL_SYMS && m2n->edges[me].weight > 0.25f && g->sym_valence[mt] < 0.0f) {
                            m2_stress = fmaxf(m2_stress, m2n->edges[me].weight * (-g->sym_valence[mt]));
                        }
                    }

                    /* Structural analogy requires physical/distributional axis alignment (pos_sim) across disconnected subgraphs! */
                    float unshielded_bonus = already_shielded ? 0.35f : 1.40f;
                    float topo_fit = (0.06f + 1.45f * pos_sim) * (0.55f + 0.45f * fminf(1.0f, m2_stress + 0.35f));
                    float shield_gain = motifs[k].inh_mag * (0.55f + 0.45f * motifs[k].shield_val);
                    float score = cascade_severity * topo_fit * shield_gain * unshielded_bonus;
                    if (focus_hit_tgt) score *= 2.4f;
                    if (focus_hit_src) score *= 2.1f;

                    if (score > best_score) {
                        best_score = score;
                        win_x  = (uint16_t)x;
                        win_m1 = (uint16_t)m1;
                        win_h1 = (uint16_t)h1;
                        win_s2 = s2;
                        win_m2 = m2;
                    }
                }
            }
        }
    }

    if (best_score <= 0.0f || win_x == 0 || win_s2 == 0) return 0;

    if (commit_hypothesis) {
        /* Graft tentative low-count Dream Hypothesis Inhibitory Synapse (count=1 -> defeasible under real-world trial!) */
        GenSynapse *dh = node_upsert_edge(&g->world_pc[win_s2], win_m1, -0.58f);
        if (dh) {
            dh->weight = -0.58f;
            dh->count  = 1u;
        }
    }

    if (out_bisociation_score) {
        *out_bisociation_score = fminf(0.99f, best_score / (best_score + 0.45f));
    }

    uint16_t tuple_m[9] = {
        win_x, GEN_SEP, win_m1, GEN_SEP, win_h1, GEN_SEP, win_s2, GEN_SEP, win_m2
    };
    return soma_genesis_expand(g, tuple_m, 9, out_hypothesis_raw, max_out);
}

int32_t soma_genesis_compile_skill(
    SomaGenesis    *g,
    const uint16_t *init_state_raw,
    int32_t         init_state_len,
    const uint16_t *goal_state_raw,
    int32_t         goal_state_len
) {
    if (!g || !goal_state_raw || goal_state_len <= 0) return -1;
    uint16_t plan_raw[256];
    float val = 0.0f;
    int32_t rn = soma_genesis_plan_chain(
        g, init_state_raw, init_state_len, goal_state_raw, goal_state_len, 6, plan_raw, 256, &val
    );
    if (rn <= 0) return -1;

    /* Parse expanded plan_raw separated by GEN_SEP back into macro symbols */
    uint16_t steps_m[GEN_MAX_SKILL_STEPS + 2];
    int n_parts = 0;
    int pos = 0;
    while (pos < rn && n_parts < GEN_MAX_SKILL_STEPS + 2) {
        int end = pos;
        while (end < rn && plan_raw[end] != GEN_SEP) ++end;
        if (end > pos) {
            uint16_t sm[4];
            int sn = soma_genesis_segment(g, plan_raw + pos, end - pos, sm, 4);
            if (sn > 0) steps_m[n_parts++] = sm[0];
        }
        pos = end + 1;
    }
    if (n_parts < 3) return -1; /* Need >= 2 primitive steps + 1 terminal goal */

    uint16_t post_goal = steps_m[n_parts - 1];
    int step_cnt = n_parts - 1;
    if (step_cnt > GEN_MAX_SKILL_STEPS) step_cnt = GEN_MAX_SKILL_STEPS;

    /* Deduplicate if an active skill already compiles the exact same post_goal & step sequence */
    for (uint32_t si = 0; si < g->skill_count; ++si) {
        GenProceduralSkill *ex = &g->skills[si];
        if (ex->active && ex->post_goal == post_goal && ex->step_count == (uint8_t)step_cnt) {
            int same = 1;
            for (int k = 0; k < step_cnt; ++k) {
                if (ex->steps[k] != steps_m[k]) { same = 0; break; }
            }
            if (same) return (int32_t)si;
        }
    }
    if (g->skill_count >= GEN_MAX_SKILLS) return -1;

    /* STRIPS Precondition Regression: collect NMDA literal preconditions not produced internally by steps_m */
    uint16_t produced[24];
    int n_prod = 0;
    for (int k = 0; k < step_cnt && n_prod < 22; ++k) {
        uint16_t sa = steps_m[k];
        produced[n_prod++] = sa;
        const GenNode *wn = &g->world_pc[sa];
        for (uint32_t e = 0; e < wn->count && n_prod < 24; ++e) {
            if (wn->edges[e].weight >= 0.20f) produced[n_prod++] = (uint16_t)wn->edges[e].target;
        }
        for (uint32_t ci = 0; ci < g->conjunct_count && n_prod < 24; ++ci) {
            const GenConjunct *cj = &g->conjuncts[ci];
            if (!cj->active || cj->weight < 0.20f) continue;
            for (uint8_t m = 0; m < cj->arity; ++m) {
                if (cj->syms[m] == sa) { produced[n_prod++] = cj->target; break; }
            }
        }
    }

    uint16_t ext_pre[4];
    uint8_t n_pre = 0;
    for (int k = 0; k < step_cnt; ++k) {
        uint16_t sa = steps_m[k];
        for (uint32_t ci = 0; ci < g->conjunct_count; ++ci) {
            const GenConjunct *cj = &g->conjuncts[ci];
            if (!cj->active || cj->weight < 0.20f) continue;
            int uses_sa = 0;
            for (uint8_t m = 0; m < cj->arity; ++m) if (cj->syms[m] == sa) uses_sa = 1;
            if (!uses_sa) continue;
            for (uint8_t m = 0; m < cj->arity && n_pre < 4; ++m) {
                uint16_t req = cj->syms[m];
                int is_int = 0;
                for (int p = 0; p < n_prod; ++p) if (produced[p] == req) { is_int = 1; break; }
                for (uint8_t p = 0; p < n_pre && !is_int; ++p) if (ext_pre[p] == req) { is_int = 1; break; }
                if (!is_int) ext_pre[n_pre++] = req;
            }
        }
    }

    uint32_t slot = g->skill_count++;
    GenProceduralSkill *sk = &g->skills[slot];
    memset(sk, 0, sizeof(GenProceduralSkill));
    sk->active       = 1;
    sk->step_count   = (uint8_t)step_cnt;
    sk->pre_count    = n_pre;
    memcpy(sk->pre_syms, ext_pre, (size_t)n_pre * sizeof(uint16_t));
    memcpy(sk->steps, steps_m, (size_t)step_cnt * sizeof(uint16_t));
    sk->post_goal    = post_goal;
    sk->cached_value = val;
    sk->invocations  = 0;
    return (int32_t)slot;
}

uint32_t soma_genesis_get_skill_count(const SomaGenesis *g) {
    return g ? g->skill_count : 0u;
}

int32_t soma_genesis_get_skill_info(
    const SomaGenesis *g,
    int32_t            skill_idx,
    uint16_t          *out_skill_raw,
    int32_t            max_out,
    uint32_t          *out_step_count,
    uint32_t          *out_invocations,
    float             *out_cached_value
) {
    if (!g || skill_idx < 0 || (uint32_t)skill_idx >= g->skill_count) return 0;
    const GenProceduralSkill *sk = &g->skills[skill_idx];
    if (!sk->active) return 0;
    if (out_step_count)   *out_step_count   = sk->step_count;
    if (out_invocations)  *out_invocations  = sk->invocations;
    if (out_cached_value) *out_cached_value = sk->cached_value;
    if (!out_skill_raw || max_out <= 0) return 0;

    uint16_t macs[20];
    int mn = 0;
    for (uint8_t k = 0; k < sk->step_count && mn < 17; ++k) {
        if (mn > 0) macs[mn++] = GEN_SEP;
        macs[mn++] = sk->steps[k];
    }
    macs[mn++] = GEN_SEP;
    macs[mn++] = sk->post_goal;
    return soma_genesis_expand(g, macs, mn, out_skill_raw, max_out);
}

static int write_node_bank(FILE *fp, const GenNode *arr, uint32_t cap) {
    uint32_t active_nodes = 0;
    for (uint32_t i = 0; i < cap; ++i) {
        if (arr[i].count > 0 || arr[i].total_obs > 0) active_nodes++;
    }
    if (fwrite(&active_nodes, sizeof(uint32_t), 1, fp) != 1) return -1;
    for (uint32_t i = 0; i < cap; ++i) {
        if (arr[i].count == 0 && arr[i].total_obs == 0) continue;
        if (fwrite(&i, sizeof(uint32_t), 1, fp) != 1) return -1;
        if (fwrite(&arr[i].count, sizeof(uint32_t), 1, fp) != 1) return -1;
        if (fwrite(&arr[i].total_obs, sizeof(uint32_t), 1, fp) != 1) return -1;
        if (arr[i].count > 0) {
            if (fwrite(arr[i].edges, sizeof(GenSynapse), arr[i].count, fp) != arr[i].count) return -1;
        }
    }
    return 0;
}

static int read_node_bank(FILE *fp, GenNode *arr, uint32_t cap) {
    free_node_array(arr, cap);
    memset(arr, 0, (size_t)cap * sizeof(GenNode));
    uint32_t active_nodes = 0;
    if (fread(&active_nodes, sizeof(uint32_t), 1, fp) != 1) return -1;
    if (active_nodes > cap) return -1;
    for (uint32_t k = 0; k < active_nodes; ++k) {
        uint32_t idx = 0, cnt = 0, obs = 0;
        if (fread(&idx, sizeof(uint32_t), 1, fp) != 1) return -1;
        if (fread(&cnt, sizeof(uint32_t), 1, fp) != 1) return -1;
        if (fread(&obs, sizeof(uint32_t), 1, fp) != 1) return -1;
        if (idx >= cap || cnt > 16384u) return -1;
        arr[idx].total_obs = obs;
        arr[idx].count     = cnt;
        arr[idx].capacity  = cnt;
        if (cnt > 0) {
            arr[idx].edges = (GenSynapse *)malloc((size_t)cnt * sizeof(GenSynapse));
            if (!arr[idx].edges) return -1;
            if (fread(arr[idx].edges, sizeof(GenSynapse), cnt, fp) != cnt) return -1;
        }
    }
    return 0;
}

int32_t soma_genesis_save(const SomaGenesis *g, const char *filepath) {
    if (!g || !filepath) return -1;
    FILE *fp = fopen(filepath, "wb");
    if (!fp) return -1;

    const uint32_t magic = 0x53474542u; /* "SGEB" */
    if (fwrite(&magic, sizeof(uint32_t), 1, fp) != 1) { fclose(fp); return -1; }

    fwrite(&g->total_raw_tokens, sizeof(uint64_t), 1, fp);
    fwrite(&g->raw_vocab_seen, sizeof(uint32_t), 1, fp);
    fwrite(&g->rolling_free_energy, sizeof(float), 1, fp);
    fwrite(&g->initial_free_energy, sizeof(float), 1, fp);
    fwrite(&g->fe_samples, sizeof(uint32_t), 1, fp);
    fwrite(g->raw_freq, sizeof(uint32_t), GEN_RAW_MAX, fp);

    /* Sparse n-gram table write */
    uint32_t used_ng = 0;
    for (uint32_t i = 0; i < GEN_NGRAM_SLOTS; ++i) {
        if (g->ngrams[i].count > 0) used_ng++;
    }
    fwrite(&used_ng, sizeof(uint32_t), 1, fp);
    for (uint32_t i = 0; i < GEN_NGRAM_SLOTS; ++i) {
        if (g->ngrams[i].count == 0) continue;
        fwrite(&i, sizeof(uint32_t), 1, fp);
        fwrite(&g->ngrams[i], sizeof(GenNgramSlot), 1, fp);
    }

    fwrite(&g->chunk_count, sizeof(uint32_t), 1, fp);
    if (g->chunk_count > 0) fwrite(g->chunks, sizeof(GenChunk), g->chunk_count, fp);

    fwrite(g->sym_freq, sizeof(uint32_t), GEN_TOTAL_SYMS, fp);
    fwrite(g->sym_left_mask, sizeof(uint64_t), GEN_TOTAL_SYMS, fp);
    fwrite(g->sym_right_mask, sizeof(uint64_t), GEN_TOTAL_SYMS, fp);
    fwrite(g->sym_is_operator, sizeof(uint8_t), GEN_TOTAL_SYMS, fp);
    fwrite(g->sym_grounded, sizeof(uint8_t), GEN_TOTAL_SYMS, fp);
    fwrite(g->sym_role, sizeof(int16_t), GEN_TOTAL_SYMS, fp);
    fwrite(g->sym_valence, sizeof(float), GEN_TOTAL_SYMS, fp);
    fwrite(g->pos_vecs, sizeof(float), (size_t)GEN_TOTAL_SYMS * GEN_POS_DIM, fp);

    fwrite(&g->role_count, sizeof(uint32_t), 1, fp);
    if (g->role_count > 0) fwrite(g->roles, sizeof(GenRole), g->role_count, fp);
    fwrite(&g->skeleton_count, sizeof(uint32_t), 1, fp);
    if (g->skeleton_count > 0) fwrite(g->skeletons, sizeof(GenSkeleton), g->skeleton_count, fp);

    fwrite(&g->episode_count, sizeof(uint32_t), 1, fp);
    fwrite(&g->episode_write_cursor, sizeof(uint32_t), 1, fp);
    fwrite(&g->sleep_cycles, sizeof(uint32_t), 1, fp);
    if (g->episode_count > 0) fwrite(g->episodes, sizeof(GenStoredEp), g->episode_count, fp);

    fwrite(g->proto_obs, sizeof(uint16_t), 256, fp);
    fwrite(&g->total_experiences, sizeof(uint32_t), 1, fp);

    if (write_node_bank(fp, g->l1_nodes, GEN_RAW_MAX) != 0 ||
        write_node_bank(fp, g->l2_seq, GEN_TOTAL_SYMS) != 0 ||
        write_node_bank(fp, g->world_pc, GEN_TOTAL_SYMS) != 0 ||
        write_node_bank(fp, g->world_heb, GEN_TOTAL_SYMS) != 0 ||
        write_node_bank(fp, g->role_world, GEN_MAX_ROLES) != 0) {
        fclose(fp);
        return -1;
    }

    fwrite(g->sym_solo_obs, sizeof(uint16_t), GEN_TOTAL_SYMS, fp);
    fwrite(g->subset_obs, sizeof(uint16_t), GEN_SUBSET_OBS_SLOTS, fp);
    fwrite(&g->conjunct_count, sizeof(uint32_t), 1, fp);
    if (g->conjunct_count > 0) {
        fwrite(g->conjuncts, sizeof(GenConjunct), g->conjunct_count, fp);
    }
    fwrite(&g->skill_count, sizeof(uint32_t), 1, fp);
    if (g->skill_count > 0) {
        fwrite(g->skills, sizeof(GenProceduralSkill), g->skill_count, fp);
    }

    fclose(fp);
    return 0;
}

int32_t soma_genesis_load(SomaGenesis *g, const char *filepath) {
    if (!g || !filepath) return -1;
    FILE *fp = fopen(filepath, "rb");
    if (!fp) return -1;

#define GEN_FREAD(ptr, sz, cnt) \
    do { \
        if (fread((ptr), (sz), (size_t)(cnt), fp) != (size_t)(cnt)) { \
            fclose(fp); \
            return -1; \
        } \
    } while (0)

    uint32_t magic = 0;
    GEN_FREAD(&magic, sizeof(uint32_t), 1);
    if (magic != 0x53474538u && magic != 0x53474539u && magic != 0x53474541u && magic != 0x53474542u) { fclose(fp); return -1; }

    GEN_FREAD(&g->total_raw_tokens, sizeof(uint64_t), 1);
    GEN_FREAD(&g->raw_vocab_seen, sizeof(uint32_t), 1);
    GEN_FREAD(&g->rolling_free_energy, sizeof(float), 1);
    GEN_FREAD(&g->initial_free_energy, sizeof(float), 1);
    GEN_FREAD(&g->fe_samples, sizeof(uint32_t), 1);
    GEN_FREAD(g->raw_freq, sizeof(uint32_t), GEN_RAW_MAX);

    memset(g->ngrams, 0, (size_t)GEN_NGRAM_SLOTS * sizeof(GenNgramSlot));
    uint32_t used_ng = 0;
    GEN_FREAD(&used_ng, sizeof(uint32_t), 1);
    if (used_ng > GEN_NGRAM_SLOTS) { fclose(fp); return -1; }
    for (uint32_t k = 0; k < used_ng; ++k) {
        uint32_t slot = 0;
        GEN_FREAD(&slot, sizeof(uint32_t), 1);
        if (slot >= GEN_NGRAM_SLOTS) { fclose(fp); return -1; }
        GEN_FREAD(&g->ngrams[slot], sizeof(GenNgramSlot), 1);
    }

    memset(g->chunks, 0, (size_t)GEN_MAX_CHUNKS * sizeof(GenChunk));
    GEN_FREAD(&g->chunk_count, sizeof(uint32_t), 1);
    if (g->chunk_count > GEN_MAX_CHUNKS) { fclose(fp); return -1; }
    if (g->chunk_count > 0) GEN_FREAD(g->chunks, sizeof(GenChunk), g->chunk_count);

    GEN_FREAD(g->sym_freq, sizeof(uint32_t), GEN_TOTAL_SYMS);
    GEN_FREAD(g->sym_left_mask, sizeof(uint64_t), GEN_TOTAL_SYMS);
    GEN_FREAD(g->sym_right_mask, sizeof(uint64_t), GEN_TOTAL_SYMS);
    GEN_FREAD(g->sym_is_operator, sizeof(uint8_t), GEN_TOTAL_SYMS);
    GEN_FREAD(g->sym_grounded, sizeof(uint8_t), GEN_TOTAL_SYMS);
    GEN_FREAD(g->sym_role, sizeof(int16_t), GEN_TOTAL_SYMS);
    GEN_FREAD(g->sym_valence, sizeof(float), GEN_TOTAL_SYMS);
    GEN_FREAD(g->pos_vecs, sizeof(float), (size_t)GEN_TOTAL_SYMS * GEN_POS_DIM);

    memset(g->roles, 0, sizeof(g->roles));
    GEN_FREAD(&g->role_count, sizeof(uint32_t), 1);
    if (g->role_count > GEN_MAX_ROLES) { fclose(fp); return -1; }
    if (g->role_count > 0) GEN_FREAD(g->roles, sizeof(GenRole), g->role_count);

    memset(g->skeletons, 0, sizeof(g->skeletons));
    GEN_FREAD(&g->skeleton_count, sizeof(uint32_t), 1);
    if (g->skeleton_count > GEN_MAX_SKELETONS) { fclose(fp); return -1; }
    if (g->skeleton_count > 0) GEN_FREAD(g->skeletons, sizeof(GenSkeleton), g->skeleton_count);

    memset(g->episodes, 0, (size_t)GEN_MAX_STORED_EPS * sizeof(GenStoredEp));
    GEN_FREAD(&g->episode_count, sizeof(uint32_t), 1);
    GEN_FREAD(&g->episode_write_cursor, sizeof(uint32_t), 1);
    GEN_FREAD(&g->sleep_cycles, sizeof(uint32_t), 1);
    if (g->episode_count > GEN_MAX_STORED_EPS) { fclose(fp); return -1; }
    if (g->episode_count > 0) GEN_FREAD(g->episodes, sizeof(GenStoredEp), g->episode_count);

    GEN_FREAD(g->proto_obs, sizeof(uint16_t), 256);
    GEN_FREAD(&g->total_experiences, sizeof(uint32_t), 1);

    if (read_node_bank(fp, g->l1_nodes, GEN_RAW_MAX) != 0 ||
        read_node_bank(fp, g->l2_seq, GEN_TOTAL_SYMS) != 0 ||
        read_node_bank(fp, g->world_pc, GEN_TOTAL_SYMS) != 0 ||
        read_node_bank(fp, g->world_heb, GEN_TOTAL_SYMS) != 0 ||
        read_node_bank(fp, g->role_world, GEN_MAX_ROLES) != 0) {
        fclose(fp);
        return -1;
    }

    memset(g->sym_solo_obs, 0, (size_t)GEN_TOTAL_SYMS * sizeof(uint16_t));
    memset(g->subset_obs, 0, sizeof(g->subset_obs));
    memset(g->conjuncts, 0, sizeof(g->conjuncts));
    memset(g->skills, 0, sizeof(g->skills));
    g->conjunct_count = 0;
    g->skill_count    = 0;
    g->wm_count = 0;
    if (magic == 0x53474541u || magic == 0x53474542u) {
        GEN_FREAD(g->sym_solo_obs, sizeof(uint16_t), GEN_TOTAL_SYMS);
        GEN_FREAD(g->subset_obs, sizeof(uint16_t), GEN_SUBSET_OBS_SLOTS);
        GEN_FREAD(&g->conjunct_count, sizeof(uint32_t), 1);
        if (g->conjunct_count > GEN_MAX_CONJUNCTS) { fclose(fp); return -1; }
        if (g->conjunct_count > 0) {
            GEN_FREAD(g->conjuncts, sizeof(GenConjunct), g->conjunct_count);
        }
        if (magic == 0x53474542u) {
            GEN_FREAD(&g->skill_count, sizeof(uint32_t), 1);
            if (g->skill_count > GEN_MAX_SKILLS) { fclose(fp); return -1; }
            if (g->skill_count > 0) {
                GEN_FREAD(g->skills, sizeof(GenProceduralSkill), g->skill_count);
            }
        }
    } else if (magic == 0x53474539u) {
        typedef struct {
            uint8_t  active;
            uint16_t sym_a;
            uint16_t sym_b;
            uint16_t target;
            float    weight;
            uint32_t count;
        } LegacyConj9;
        GEN_FREAD(g->sym_solo_obs, sizeof(uint16_t), GEN_TOTAL_SYMS);
        GEN_FREAD(&g->conjunct_count, sizeof(uint32_t), 1);
        if (g->conjunct_count > GEN_MAX_CONJUNCTS) { fclose(fp); return -1; }
        for (uint32_t i = 0; i < g->conjunct_count; ++i) {
            LegacyConj9 lc;
            GEN_FREAD(&lc, sizeof(LegacyConj9), 1);
            g->conjuncts[i].active  = lc.active;
            g->conjuncts[i].arity   = 2;
            g->conjuncts[i].syms[0] = lc.sym_a;
            g->conjuncts[i].syms[1] = lc.sym_b;
            g->conjuncts[i].target  = lc.target;
            g->conjuncts[i].weight  = lc.weight;
            g->conjuncts[i].count   = lc.count;
        }
    }

#undef GEN_FREAD
    fclose(fp);
    return 0;
}
