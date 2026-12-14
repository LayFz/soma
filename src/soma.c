#include "soma.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define LAMBDA_FAST  0.18f
#define LAMBDA_MED   0.70f
#define LAMBDA_SLOW  0.90f

#define GAIN_DIRECT  1.00f
#define GAIN_FAST    0.52f
#define GAIN_MED     0.24f
#define GAIN_SLOW    0.12f

#define MAX_WEIGHT   4.0f
#define EOS_TOKEN_ID 2

static inline uint32_t make_neuron_id(uint16_t col, uint32_t cell) {
    return ((uint32_t)col * SOMA_CELLS_PER_COL) + cell;
}

static inline uint16_t neuron_col(uint32_t nid) {
    return (uint16_t)(nid / SOMA_CELLS_PER_COL);
}

static int tokens_equal(const uint16_t *a, int len_a, const uint16_t *b, int len_b) {
    if (len_a != len_b) return 0;
    for (int i = 0; i < len_a; ++i) {
        if (a[i] != b[i]) return 0;
    }
    return 1;
}

static int span_contains_col(const uint16_t *toks, int len, uint16_t col) {
    if (col == 0) return 0;
    for (int i = 0; i < len; ++i) {
        if (toks[i] == col) return 1;
    }
    return 0;
}

SomaBrain* soma_create(void) {
    SomaBrain *b = (SomaBrain *)calloc(1, sizeof(SomaBrain));
    if (!b) return NULL;

    b->neurons         = (SomaNeuron *)calloc(SOMA_TOTAL_NEURONS, sizeof(SomaNeuron));
    b->pred_pot        = (float *)calloc(SOMA_TOTAL_NEURONS, sizeof(float));
    b->touched_neurons = (uint32_t *)malloc(SOMA_TOTAL_NEURONS * sizeof(uint32_t));
    b->col_scores      = (float *)calloc(SOMA_MAX_COLS, sizeof(float));
    b->touched_cols    = (uint16_t *)malloc(SOMA_MAX_COLS * sizeof(uint16_t));
    b->col_doc_freq    = (uint32_t *)calloc(SOMA_MAX_COLS, sizeof(uint32_t));

    b->episodes        = (SomaEpisode *)calloc(SOMA_MAX_EPISODES, sizeof(SomaEpisode));
    b->concepts        = (SomaConcept *)calloc(SOMA_MAX_CONCEPTS, sizeof(SomaConcept));
    b->schemas         = (SomaSchema *)calloc(SOMA_MAX_SCHEMAS, sizeof(SomaSchema));

    b->ri_word_vecs    = (float *)calloc((size_t)SOMA_MAX_COLS * SOMA_RI_DIM, sizeof(float));
    b->sdr_word_vecs   = (float *)calloc((size_t)SOMA_MAX_COLS * SOMA_RI_DIM, sizeof(float));
    b->col_sdr         = (uint64_t *)calloc(SOMA_MAX_COLS, sizeof(uint64_t));
    b->l3_feat_keys    = (uint32_t *)calloc(SOMA_L3_FEATS, sizeof(uint32_t));
    b->l3_feat_df      = (uint32_t *)calloc(SOMA_L3_FEATS, sizeof(uint32_t));
    b->l3_postings     = (SomaPostingList *)calloc(SOMA_L3_FEATS, sizeof(SomaPostingList));
    b->l3_pairs        = (SomaL3Pair *)calloc(SOMA_L3_MAX_PAIRS, sizeof(SomaL3Pair));
    b->l3_token_pool   = (uint16_t *)malloc(SOMA_L3_POOL_CAP * sizeof(uint16_t));
    b->l3_cand_lex     = (float *)calloc(SOMA_L3_MAX_PAIRS, sizeof(float));
    b->l3_cand_peak_w  = (float *)calloc(SOMA_L3_MAX_PAIRS, sizeof(float));
    b->l3_cand_salient = (uint8_t *)calloc(SOMA_L3_MAX_PAIRS, sizeof(uint8_t));
    b->l3_touched_pids = (uint32_t *)malloc(SOMA_L3_MAX_PAIRS * sizeof(uint32_t));
    b->max_col_used    = 4;

    if (!b->neurons || !b->pred_pot || !b->touched_neurons || !b->col_scores ||
        !b->touched_cols || !b->col_doc_freq || !b->episodes || !b->concepts || !b->schemas ||
        !b->ri_word_vecs || !b->sdr_word_vecs || !b->col_sdr || !b->l3_feat_keys || !b->l3_feat_df || !b->l3_postings ||
        !b->l3_pairs || !b->l3_token_pool || !b->l3_cand_lex || !b->l3_cand_peak_w ||
        !b->l3_cand_salient || !b->l3_touched_pids) {
        soma_destroy(b);
        return NULL;
    }

    b->lr_potentiate      = 0.85f;
    b->lr_depress         = 0.14f;
    b->lr_armor           = 0.22f;
    b->match_threshold    = 0.42f;
    b->prune_threshold    = 0.08f;
    b->tau0_hours         = 8.0f;
    b->beta_armor         = 5.2f;
    b->last_predicted_col  = -1;
    b->last_gen_mode       = SOMA_GEN_NONE;
    b->last_l2_unit_id     = -1;
    b->last_spiked_ep         = -1;
    b->awaiting_owner_turn    = 0;
    b->awaiting_curiosity_idx = -1;
    b->circadian_hour         = -1;
    b->last_causal_hops       = 0;
    for (int i = 0; i < 4; ++i) b->last_l3_pids[i] = -1;

    /* Initial Autonomous Self-Personality Baseline */
    b->persona.owner_directness   = 0.35f;
    b->persona.self_backbone      = 0.88f; /* Strong anti-sycophancy spine */
    b->persona.curiosity_dopamine = 0.62f;
    b->persona.bond_trust         = 0.50f;
    return b;
}

void soma_destroy(SomaBrain *b) {
    if (!b) return;
    if (b->neurons) {
        for (uint32_t i = 0; i < SOMA_TOTAL_NEURONS; ++i) {
            free(b->neurons[i].synapses);
        }
        free(b->neurons);
    }
    if (b->l3_postings) {
        for (uint32_t i = 0; i < SOMA_L3_FEATS; ++i) {
            free(b->l3_postings[i].pair_ids);
        }
        free(b->l3_postings);
    }
    free(b->ri_word_vecs);
    free(b->sdr_word_vecs);
    free(b->col_sdr);
    free(b->l3_feat_keys);
    free(b->l3_feat_df);
    free(b->l3_pairs);
    free(b->l3_token_pool);
    free(b->l3_cand_lex);
    free(b->l3_cand_peak_w);
    free(b->l3_cand_salient);
    free(b->l3_touched_pids);
    free(b->pred_pot);
    free(b->touched_neurons);
    free(b->col_scores);
    free(b->touched_cols);
    free(b->col_doc_freq);
    free(b->episodes);
    free(b->concepts);
    free(b->schemas);
    free(b);
}

void soma_set_arrow_col(SomaBrain *b, uint16_t arrow_col) {
    if (b) b->arrow_col = arrow_col;
}

void soma_notify_owner_active(SomaBrain *b) {
    if (b) b->awaiting_owner_turn = 0;
}

static float clamp01(float x) {
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

int32_t soma_add_owner_principle(
    SomaBrain      *b,
    const uint16_t *taboo_cols,
    int32_t         taboo_len,
    float           armor
) {
    if (!b || !taboo_cols || taboo_len < 1) return -1;
    if (taboo_len > SOMA_MAX_SPAN_LEN) taboo_len = SOMA_MAX_SPAN_LEN;

    for (uint32_t i = 0; i < b->principle_count; ++i) {
        if (b->principles[i].active &&
            tokens_equal(b->principles[i].taboo_span, b->principles[i].span_len, taboo_cols, taboo_len)) {
            b->principles[i].armor = fminf(0.99f, fmaxf(b->principles[i].armor, armor));
            return (int32_t)i;
        }
    }
    if (b->principle_count >= SOMA_MAX_PRINCIPLES) return -1;
    uint32_t idx = b->principle_count++;
    SomaPrinciple *p = &b->principles[idx];
    memset(p, 0, sizeof(SomaPrinciple));
    p->active   = 1;
    p->span_len = (uint8_t)taboo_len;
    p->armor    = clamp01(armor);
    memcpy(p->taboo_span, taboo_cols, (size_t)taboo_len * sizeof(uint16_t));
    return (int32_t)idx;
}

static int find_concept_containing(const SomaBrain *b, const uint16_t *toks, int len);

int32_t soma_check_principle_conflict(
    SomaBrain      *b,
    const uint16_t *prompt_cols,
    int32_t         prompt_len,
    uint16_t       *out_taboo_cols,
    int32_t         max_out,
    int32_t        *out_is_sibling,
    uint16_t       *out_parent_taboo_cols,
    int32_t        *out_parent_len
) {
    if (!b || !prompt_cols || prompt_len < 2) return 0;
    if (out_is_sibling) *out_is_sibling = 0;
    if (out_parent_len) *out_parent_len = 0;

    /* Pass 1: Direct exact match on sworn taboo span */
    for (uint32_t i = 0; i < b->principle_count; ++i) {
        SomaPrinciple *p = &b->principles[i];
        if (!p->active || p->span_len == 0 || p->span_len > prompt_len) continue;

        for (int pos = 0; pos <= prompt_len - p->span_len; ++pos) {
            if (tokens_equal(prompt_cols + pos, p->span_len, p->taboo_span, p->span_len)) {
                int copy_n = (p->span_len < max_out) ? p->span_len : max_out;
                memcpy(out_taboo_cols, p->taboo_span, (size_t)copy_n * sizeof(uint16_t));
                p->intercept_count++;
                return copy_n;
            }
        }
    }

    /* Pass 2: Emergent Layer-2A Concept-Sibling Conflict Detection!
     * (e.g. Owner swore off '冰美式', then sneakily asks for '热拿铁' which belongs to the same L2A cluster!)
     */
    for (uint32_t i = 0; i < b->principle_count; ++i) {
        SomaPrinciple *p = &b->principles[i];
        if (!p->active || p->span_len == 0) continue;

        int cid = find_concept_containing(b, p->taboo_span, p->span_len);
        if (cid < 0) continue;
        const SomaConcept *concept = &b->concepts[cid];
        if (!concept->active) continue;

        for (uint8_t m = 0; m < concept->member_count; ++m) {
            const SomaSpan *sib = &concept->members[m];
            if (sib->len < 2 || sib->len > prompt_len) continue;
            if (tokens_equal(sib->tokens, sib->len, p->taboo_span, p->span_len)) continue;

            for (int pos = 0; pos <= prompt_len - sib->len; ++pos) {
                if (tokens_equal(prompt_cols + pos, sib->len, sib->tokens, sib->len)) {
                    int copy_n = (sib->len < max_out) ? sib->len : max_out;
                    memcpy(out_taboo_cols, sib->tokens, (size_t)copy_n * sizeof(uint16_t));
                    if (out_is_sibling) *out_is_sibling = 1;
                    if (out_parent_taboo_cols && out_parent_len) {
                        int pn = (p->span_len < max_out) ? p->span_len : max_out;
                        memcpy(out_parent_taboo_cols, p->taboo_span, (size_t)pn * sizeof(uint16_t));
                        *out_parent_len = pn;
                    }
                    p->intercept_count++;
                    return copy_n;
                }
            }
        }
    }
    return 0;
}

void soma_modulate_persona(
    SomaBrain *b,
    float      delta_directness,
    float      delta_curiosity,
    float      delta_bond
) {
    if (!b) return;
    b->persona.owner_directness   = clamp01(b->persona.owner_directness + delta_directness);
    b->persona.curiosity_dopamine = clamp01(b->persona.curiosity_dopamine + delta_curiosity);
    b->persona.bond_trust         = clamp01(b->persona.bond_trust + delta_bond);
}

void soma_get_persona_state(
    const SomaBrain *b,
    float           *out_directness,
    float           *out_backbone,
    float           *out_curiosity,
    float           *out_bond
) {
    if (!b) return;
    if (out_directness) *out_directness = b->persona.owner_directness;
    if (out_backbone)   *out_backbone   = b->persona.self_backbone;
    if (out_curiosity)  *out_curiosity  = b->persona.curiosity_dopamine;
    if (out_bond)       *out_bond       = b->persona.bond_trust;
}

uint32_t soma_get_principle_count(const SomaBrain *b) {
    return b ? b->principle_count : 0;
}

uint32_t soma_get_principle_item(
    const SomaBrain *b,
    uint32_t         idx,
    uint16_t        *out_cols,
    uint32_t        *out_intercepts
) {
    if (!b || idx >= b->principle_count || !b->principles[idx].active) return 0;
    uint8_t n = b->principles[idx].span_len;
    memcpy(out_cols, b->principles[idx].taboo_span, n * sizeof(uint16_t));
    if (out_intercepts) *out_intercepts = b->principles[idx].intercept_count;
    return n;
}

/* =========================================================================
 * HIPPOCAMPAL AUTOBIOGRAPHICAL FACT ENGRAMS (Declarative <-> Interrogative)
 * ========================================================================= */

int32_t soma_store_autofact(
    SomaBrain      *b,
    uint8_t         category,
    uint8_t         is_singleton,
    const uint16_t *pred_cols,
    int32_t         pred_len,
    const uint16_t *val_cols,
    int32_t         val_len,
    float           armor
) {
    if (!b || !pred_cols || !val_cols || pred_len < 1 || val_len < 1) return -1;
    if (pred_len > 20) pred_len = 20;
    if (val_len > 40)  val_len  = 40;

    /* Update existing fact if identical (pred, val), OR if singleton slot (residence, superlative '最爱', name, job) */
    for (uint32_t i = 0; i < b->autofact_count; ++i) {
        SomaAutoFact *af = &b->autofacts[i];
        if (!af->active) continue;
        int same_pred = tokens_equal(af->pred_cols, af->pred_len, pred_cols, pred_len);
        int same_val  = tokens_equal(af->val_cols, af->val_len, val_cols, val_len);
        int replace_slot = (same_pred && same_val) ||
                           (category == 2 && af->category == 2) ||
                           (is_singleton && same_pred) ||
                           (is_singleton && category == 1 && af->category == 1);
        if (replace_slot) {
            memcpy(af->pred_cols, pred_cols, (size_t)pred_len * sizeof(uint16_t));
            af->pred_len = (uint8_t)pred_len;
            memcpy(af->val_cols, val_cols, (size_t)val_len * sizeof(uint16_t));
            af->val_len  = (uint8_t)val_len;
            af->category = category;
            if (armor > af->armor) af->armor = clamp01(armor);
            return (int32_t)i;
        }
    }
    if (b->autofact_count >= SOMA_MAX_AUTOFACTS) return -1;

    uint32_t idx = b->autofact_count++;
    SomaAutoFact *af = &b->autofacts[idx];
    af->active   = 1;
    af->category = category;
    af->pred_len = (uint8_t)pred_len;
    af->val_len  = (uint8_t)val_len;
    af->armor    = clamp01(armor);
    memcpy(af->pred_cols, pred_cols, (size_t)pred_len * sizeof(uint16_t));
    memcpy(af->val_cols, val_cols, (size_t)val_len * sizeof(uint16_t));
    return (int32_t)idx;
}

int32_t soma_remove_autofact(
    SomaBrain      *b,
    uint8_t         category,
    const uint16_t *cue_cols,
    int32_t         cue_len
) {
    if (!b) return 0;
    int32_t removed = 0;
    for (uint32_t i = 0; i < b->autofact_count; ++i) {
        SomaAutoFact *af = &b->autofacts[i];
        if (!af->active) continue;
        if (category > 0 && af->category != category) continue;
        int hit = (cue_len <= 0);
        if (!hit && cue_len > 0) {
            for (int a_i = 0; a_i <= (int)af->val_len - cue_len; ++a_i) {
                if (tokens_equal(af->val_cols + a_i, cue_len, cue_cols, cue_len)) { hit = 1; break; }
            }
            for (int c_i = 0; !hit && c_i <= cue_len - (int)af->val_len; ++c_i) {
                if (tokens_equal(cue_cols + c_i, af->val_len, af->val_cols, af->val_len)) { hit = 1; break; }
            }
        }
        if (hit) {
            if (af->category == 5) {
                for (uint32_t p = 0; p < b->principle_count; ++p) {
                    if (b->principles[p].active &&
                        tokens_equal(b->principles[p].taboo_span, b->principles[p].span_len, af->val_cols, af->val_len)) {
                        b->principles[p].active = 0;
                    }
                }
            }
            af->active = 0;
            removed++;
        }
    }
    return removed;
}

static int span_has_bigram(const uint16_t *toks, int len, uint16_t c1, uint16_t c2) {
    for (int i = 0; i + 1 < len; ++i) {
        if (toks[i] == c1 && toks[i + 1] == c2) return 1;
    }
    return 0;
}

int32_t soma_query_autofacts(
    const SomaBrain *b,
    const uint16_t  *q_cols,
    int32_t          q_len,
    uint8_t          category_filter,
    uint32_t        *out_indices,
    int32_t          max_out
) {
    if (!b || !out_indices || max_out <= 0 || b->autofact_count == 0) return 0;

    /* Category-only scan (e.g. retrieving owner's favorite foods when suggesting dinner!) */
    if ((!q_cols || q_len == 0) && category_filter > 0) {
        int32_t found = 0;
        for (int32_t i = (int32_t)b->autofact_count - 1; i >= 0 && found < max_out; --i) {
            if (b->autofacts[i].active && b->autofacts[i].category == category_filter) {
                out_indices[found++] = (uint32_t)i;
            }
        }
        return found;
    }
    if (!q_cols || q_len < 2) return 0;

    float scores[SOMA_MAX_AUTOFACTS];
    uint32_t ids[SOMA_MAX_AUTOFACTS];
    int32_t found = 0;

    for (uint32_t i = 0; i < b->autofact_count; ++i) {
        const SomaAutoFact *af = &b->autofacts[i];
        if (!af->active) continue;
        if (category_filter > 0 && af->category != category_filter) continue;

        int pred_bg_hits = 0;
        for (int p = 0; p + 1 < af->pred_len; ++p) {
            if (span_has_bigram(q_cols, q_len, af->pred_cols[p], af->pred_cols[p + 1])) {
                pred_bg_hits++;
            }
        }
        int pred_tok_hits = 0;
        for (int p = 0; p < af->pred_len; ++p) {
            if (af->pred_cols[p] > 3 && span_contains_col(q_cols, q_len, af->pred_cols[p])) {
                pred_tok_hits++;
            }
        }

        /* Also check entity reverse-lookup inside val_cols (e.g. '还记得煤球吗？' matching '煤球'!) */
        int val_bg_hits = 0;
        for (int q = 0; q + 1 < q_len; ++q) {
            if (q_cols[q] <= 3 || q_cols[q + 1] <= 3) continue;
            /* Ignore high-frequency functional bigrams during value reverse-match */
            if (b->l3_pair_count > 100 &&
                b->l3_feat_df[q_cols[q]] > (b->l3_pair_count / 12) &&
                b->l3_feat_df[q_cols[q + 1]] > (b->l3_pair_count / 12)) {
                continue;
            }
            if (span_has_bigram(af->val_cols, af->val_len, q_cols[q], q_cols[q + 1])) {
                val_bg_hits++;
            }
        }

        float pred_cov = (af->pred_len > 0) ? ((float)pred_tok_hits / (float)af->pred_len) : 0.0f;
        int matched = (pred_bg_hits >= 1 && pred_cov >= 0.45f) ||
                      (af->pred_len == 1 && pred_tok_hits == 1) ||
                      (val_bg_hits >= 1);
        if (!matched) continue;

        float sc = (float)pred_bg_hits * 2.5f + pred_cov * 2.0f + (float)val_bg_hits * 2.2f;
        int32_t pos = found;
        if (found < max_out) found++;
        else if (sc <= scores[max_out - 1]) continue;
        else pos = max_out - 1;

        while (pos > 0 && sc > scores[pos - 1]) {
            scores[pos] = scores[pos - 1];
            ids[pos]    = ids[pos - 1];
            pos--;
        }
        scores[pos] = sc;
        ids[pos]    = i;
    }

    for (int32_t k = 0; k < found; ++k) {
        out_indices[k] = ids[k];
    }
    return found;
}

uint32_t soma_get_autofact_count(const SomaBrain *b) {
    return b ? b->autofact_count : 0;
}

int32_t soma_get_autofact_item(
    const SomaBrain *b,
    uint32_t         idx,
    uint8_t         *out_category,
    uint16_t        *out_pred,
    uint8_t         *out_pred_len,
    uint16_t        *out_val,
    uint8_t         *out_val_len
) {
    if (!b || idx >= b->autofact_count || !b->autofacts[idx].active) return 0;
    const SomaAutoFact *af = &b->autofacts[idx];
    if (out_category) *out_category = af->category;
    if (out_pred && out_pred_len) {
        memcpy(out_pred, af->pred_cols, af->pred_len * sizeof(uint16_t));
        *out_pred_len = af->pred_len;
    }
    if (out_val && out_val_len) {
        memcpy(out_val, af->val_cols, af->val_len * sizeof(uint16_t));
        *out_val_len = af->val_len;
    }
    return 1;
}

static void clear_scratchpad(SomaBrain *b) {
    for (uint32_t i = 0; i < b->touched_count; ++i) {
        b->pred_pot[b->touched_neurons[i]] = 0.0f;
    }
    b->touched_count = 0;

    for (uint32_t i = 0; i < b->touched_cols_count; ++i) {
        b->col_scores[b->touched_cols[i]] = 0.0f;
    }
    b->touched_cols_count = 0;
}

void soma_reset_context(SomaBrain *b) {
    if (!b) return;
    b->trace_count  = 0;
    b->active_count = 0;
    b->last_predicted_col = -1;
    clear_scratchpad(b);
}

static inline void accumulate_potential(SomaBrain *b, uint32_t target, float current) {
    if (current <= 0.0f) return;
    if (b->pred_pot[target] == 0.0f) {
        b->touched_neurons[b->touched_count++] = target;
    }
    float nv = b->pred_pot[target] + current;
    b->pred_pot[target] = nv;

    uint16_t col = neuron_col(target);
    if (b->col_scores[col] == 0.0f) {
        b->touched_cols[b->touched_cols_count++] = col;
    }
    if (nv > b->col_scores[col]) {
        b->col_scores[col] = nv;
    }
}

/* Biological sensory habituation gain g(c): rare content words fire sharply; frequent filler words habituate */
static inline float column_specificity(const SomaBrain *b, uint16_t col) {
    if (col <= 3 || col >= SOMA_MAX_COLS) return 0.0f;
    uint32_t df = b->col_doc_freq[col];
    return 1.0f / sqrtf(1.0f + (float)df * 0.65f);
}

/* =========================================================================
 * LAYER 1: Cortical Minicolumn Dendritic Prediction & Local Plasticity
 * ========================================================================= */

static int32_t compute_dendritic_predictions(SomaBrain *b) {
    clear_scratchpad(b);

    for (uint32_t i = 0; i < b->active_count; ++i) {
        uint32_t src = b->active_neurons[i];
        const SomaNeuron *n = &b->neurons[src];
        /* If multiple cells of the same onset column burst together, each tests its distinct
         * trajectory hypothesis at full conductance (using max rather than sum if two hit same target).
         */
        int is_onset_burst = (b->active_count > 1);
        for (uint32_t s = 0; s < n->count; ++s) {
            uint32_t tgt = n->synapses[s].target;
            float cur = GAIN_DIRECT * n->synapses[s].weight;
            if (is_onset_burst) {
                if (b->pred_pot[tgt] == 0.0f) {
                    b->touched_neurons[b->touched_count++] = tgt;
                }
                if (cur > b->pred_pot[tgt]) {
                    b->pred_pot[tgt] = cur;
                    uint16_t col = neuron_col(tgt);
                    if (b->col_scores[col] == 0.0f) {
                        b->touched_cols[b->touched_cols_count++] = col;
                    }
                    if (cur > b->col_scores[col]) {
                        b->col_scores[col] = cur;
                    }
                }
            } else {
                accumulate_potential(b, tgt, cur);
            }
        }
    }

    for (uint32_t t = 0; t < b->trace_count; ++t) {
        uint32_t src = b->traces[t].neuron_id;
        float drive = GAIN_FAST * b->traces[t].fast
                    + GAIN_MED  * b->traces[t].med
                    + GAIN_SLOW * b->traces[t].slow;
        if (drive < 0.015f) continue;
        const SomaNeuron *n = &b->neurons[src];
        for (uint32_t s = 0; s < n->count; ++s) {
            accumulate_potential(b, n->synapses[s].target, drive * n->synapses[s].weight);
        }
    }

    for (uint32_t i = 0; i < b->active_count; ++i) {
        uint32_t just_fired = b->active_neurons[i];
        if (b->pred_pot[just_fired] > 0.0f) {
            b->pred_pot[just_fired] = 0.0f;
            uint16_t col = neuron_col(just_fired);
            uint32_t base = make_neuron_id(col, 0);
            float max_c = 0.0f;
            for (uint32_t c = 0; c < SOMA_CELLS_PER_COL; ++c) {
                if (b->pred_pot[base + c] > max_c) max_c = b->pred_pot[base + c];
            }
            b->col_scores[col] = max_c;
        }
    }

    int32_t best_col = -1;
    float best_score = 0.05f;
    for (uint32_t i = 0; i < b->touched_cols_count; ++i) {
        uint16_t c = b->touched_cols[i];
        if (b->col_scores[c] > best_score) {
            best_score = b->col_scores[c];
            best_col = (int32_t)c;
        }
    }
    return best_col;
}

static void upsert_or_potentiate_synapse(
    SomaBrain *b,
    uint32_t   src_id,
    uint32_t   dst_id,
    float      eligibility,
    float      dopamine,
    int        was_predicted
) {
    if (src_id == dst_id || eligibility < 0.02f) return;
    SomaNeuron *src = &b->neurons[src_id];

    for (uint32_t i = 0; i < src->count; ++i) {
        if (src->synapses[i].target == dst_id) {
            float armor = src->synapses[i].armor;
            float plasticity = 1.0f - (armor * 0.75f);
            float lr = was_predicted ? (b->lr_potentiate * 0.35f) : b->lr_potentiate;
            float dw = lr * dopamine * eligibility * plasticity;
            float nw = src->synapses[i].weight + dw;
            if (nw > MAX_WEIGHT) nw = MAX_WEIGHT;
            src->synapses[i].weight = nw;

            float ds = b->lr_armor * dopamine * eligibility * (0.98f - armor);
            if (ds > 0.0f) {
                src->synapses[i].armor += ds;
                b->neurons[dst_id].in_armor_sum += ds;
            }
            return;
        }
    }

    if (src->count == src->capacity) {
        uint32_t new_cap = (src->capacity == 0) ? 8 : (src->capacity * 2);
        SomaSynapse *grown = (SomaSynapse *)realloc(src->synapses, new_cap * sizeof(SomaSynapse));
        if (!grown) return;
        src->synapses = grown;
        src->capacity = new_cap;
    }

    float init_w = b->lr_potentiate * dopamine * eligibility;
    if (init_w > MAX_WEIGHT) init_w = MAX_WEIGHT;
    if (init_w < b->prune_threshold * 1.15f) return;

    float init_armor = fminf(0.85f, 0.10f * dopamine * eligibility);
    src->synapses[src->count++] = (SomaSynapse){
        .target = dst_id,
        .weight = init_w,
        .armor  = init_armor,
    };
    b->neurons[dst_id].in_armor_sum += init_armor;
    b->total_synapses++;
    b->synapses_born++;
}

static void depress_false_predictions(SomaBrain *b, uint16_t actual_col) {
    for (uint32_t i = 0; i < b->active_count; ++i) {
        uint32_t src_id = b->active_neurons[i];
        SomaNeuron *src = &b->neurons[src_id];
        for (uint32_t s = 0; s < src->count; ) {
            uint32_t tgt = src->synapses[s].target;
            if (neuron_col(tgt) != actual_col && b->pred_pot[tgt] > b->match_threshold * 1.25f) {
                float armor = src->synapses[s].armor;
                float dw = b->lr_depress * (1.0f - armor) * (1.0f - armor);
                src->synapses[s].weight -= dw;
                if (src->synapses[s].weight < b->prune_threshold) {
                    b->neurons[tgt].in_armor_sum = fmaxf(0.0f, b->neurons[tgt].in_armor_sum - armor);
                    src->synapses[s] = src->synapses[--src->count];
                    b->total_synapses--;
                    b->synapses_pruned++;
                    continue;
                }
            }
            ++s;
        }
    }
}

static void push_active_into_traces(SomaBrain *b) {
    uint32_t write_idx = 0;
    for (uint32_t i = 0; i < b->trace_count; ++i) {
        SomaTrace tr = b->traces[i];
        tr.fast *= LAMBDA_FAST;
        tr.med  *= LAMBDA_MED;
        tr.slow *= LAMBDA_SLOW;
        if (tr.slow >= 0.03f || tr.med >= 0.03f) {
            b->traces[write_idx++] = tr;
        }
    }
    b->trace_count = write_idx;

    float inject_scale = (b->active_count <= 2) ? 1.0f : (1.2f / (float)b->active_count);
    for (uint32_t a = 0; a < b->active_count; ++a) {
        uint32_t nid = b->active_neurons[a];
        int found = 0;
        for (uint32_t i = 0; i < b->trace_count; ++i) {
            if (b->traces[i].neuron_id == nid) {
                b->traces[i].fast = fminf(1.5f, b->traces[i].fast + inject_scale);
                b->traces[i].med  = fminf(1.5f, b->traces[i].med  + inject_scale);
                b->traces[i].slow = fminf(1.5f, b->traces[i].slow + inject_scale);
                found = 1;
                break;
            }
        }
        if (!found) {
            if (b->trace_count < SOMA_MAX_TRACES) {
                b->traces[b->trace_count++] = (SomaTrace){
                    .neuron_id = nid,
                    .fast      = inject_scale,
                    .med       = inject_scale,
                    .slow      = inject_scale,
                };
            } else {
                uint32_t weakest = 0;
                float min_v = b->traces[0].slow;
                for (uint32_t i = 1; i < SOMA_MAX_TRACES; ++i) {
                    if (b->traces[i].slow < min_v) {
                        min_v = b->traces[i].slow;
                        weakest = i;
                    }
                }
                b->traces[weakest] = (SomaTrace){
                    .neuron_id = nid,
                    .fast      = inject_scale,
                    .med       = inject_scale,
                    .slow      = inject_scale,
                };
            }
        }
    }
}

int32_t soma_observe_token(SomaBrain *b, uint16_t col_id, int learn, float dopamine) {
    if (!b || col_id >= SOMA_MAX_COLS) return -1;
    if (col_id > b->max_col_used) b->max_col_used = col_id;
    if (dopamine <= 0.0f) dopamine = 1.0f;

    int32_t predicted_col = compute_dendritic_predictions(b);
    b->last_predicted_col = predicted_col;

    uint32_t col_base = make_neuron_id(col_id, 0);
    int32_t best_cell = -1;
    float best_pot = 0.0f;

    for (uint32_t c = 0; c < SOMA_CELLS_PER_COL; ++c) {
        float p = b->pred_pot[col_base + c];
        if (p > best_pot) {
            best_pot = p;
            best_cell = (int32_t)c;
        }
    }

    uint32_t next_active[SOMA_CELLS_PER_COL];
    uint32_t next_active_count = 0;
    int was_predicted = 0;

    if (best_cell >= 0 && best_pot >= b->match_threshold) {
        next_active[next_active_count++] = col_base + (uint32_t)best_cell;
        was_predicted = (predicted_col == (int32_t)col_id) ? 1 : 0;
        b->last_surprise = was_predicted ? 0.0f : 0.35f;
    } else {
        b->last_surprise = 1.0f;
        if (learn) {
            uint32_t chosen_c = 0;
            uint32_t ctx_seed = (b->active_count > 0) ? (b->active_neurons[0] * 2654435761u) : 0u;
            float min_load = 1e30f;
            for (uint32_t offset = 0; offset < SOMA_CELLS_PER_COL; ++offset) {
                uint32_t c = (offset + (ctx_seed % SOMA_CELLS_PER_COL)) % SOMA_CELLS_PER_COL;
                const SomaNeuron *cand = &b->neurons[col_base + c];
                float load = cand->in_armor_sum * 10.0f
                           + (float)cand->count * 0.25f
                           + (float)cand->fire_count * 0.05f;
                if (load < min_load) {
                    min_load = load;
                    chosen_c = c;
                }
            }
            next_active[next_active_count++] = col_base + chosen_c;
        } else if (b->active_count == 0 && b->trace_count == 0) {
            for (uint32_t c = 0; c < SOMA_CELLS_PER_COL; ++c) {
                const SomaNeuron *cand = &b->neurons[col_base + c];
                if (cand->count > 0 || cand->fire_count > 0) {
                    next_active[next_active_count++] = col_base + c;
                }
            }
            if (next_active_count == 0) {
                next_active[next_active_count++] = col_base;
            }
        } else {
            if (best_cell >= 0 && best_pot >= b->match_threshold * 0.62f) {
                next_active[next_active_count++] = col_base + (uint32_t)best_cell;
            } else {
                next_active_count = 0;
            }
        }
    }

    if (learn && (b->active_count > 0 || b->trace_count > 0)) {
        if (!was_predicted && predicted_col >= 0 && predicted_col != (int32_t)col_id) {
            depress_false_predictions(b, col_id);
        }

        uint32_t winner_nid = next_active[0];
        float direct_elig = (b->active_count <= 2) ? 1.0f : (1.4f / (float)b->active_count);
        for (uint32_t i = 0; i < b->active_count; ++i) {
            upsert_or_potentiate_synapse(
                b, b->active_neurons[i], winner_nid, direct_elig, dopamine, was_predicted
            );
        }

        for (uint32_t t = 0; t < b->trace_count; ++t) {
            uint32_t src_id = b->traces[t].neuron_id;
            float trace_elig = 0.42f * b->traces[t].fast
                             + 0.22f * b->traces[t].med
                             + 0.11f * b->traces[t].slow;
            if (trace_elig >= 0.045f) {
                upsert_or_potentiate_synapse(
                    b, src_id, winner_nid, trace_elig, dopamine, was_predicted
                );
            }
        }
    }

    /* Post-Burst Lateral Hypothesis Pruning:
     * If t-1 was a multi-cell onset burst (`active_count > 1`) and step t locked onto a specific
     * winning cell, extinguish falsified onset cells that did NOT project to the winner!
     */
    if (!learn && b->active_count > 1 && next_active_count == 1) {
        uint32_t confirmed_target = next_active[0];
        uint32_t kept = 0;
        for (uint32_t i = 0; i < b->active_count; ++i) {
            uint32_t cand_src = b->active_neurons[i];
            const SomaNeuron *sn = &b->neurons[cand_src];
            for (uint32_t s = 0; s < sn->count; ++s) {
                if (sn->synapses[s].target == confirmed_target) {
                    b->active_neurons[kept++] = cand_src;
                    break;
                }
            }
        }
        if (kept > 0) {
            b->active_count = kept;
        }
    }

    push_active_into_traces(b);

    b->active_count = next_active_count;
    for (uint32_t i = 0; i < next_active_count; ++i) {
        b->active_neurons[i] = next_active[i];
        if (learn) {
            b->neurons[next_active[i]].fire_count++;
        }
    }
    b->total_steps++;
    return predicted_col;
}

/* =========================================================================
 * LAYER 2A, 2B & 2C: Concept Cortex, Prefrontal Schemas & Sparse Resonance
 * ========================================================================= */

static int detect_echo_decomposition(
    const uint16_t *toks,
    int             len,
    uint16_t        arrow_col,
    uint8_t        *out_a,
    uint8_t        *out_phi,
    uint8_t        *out_b
) {
    for (int phi_len = SOMA_MAX_SPAN_LEN; phi_len >= 1; --phi_len) {
        if (2 + phi_len + 2 + phi_len > len) continue;
        for (int a_len = 2; a_len <= len - (2 * phi_len) - 2; ++a_len) {
            if (a_len > 24) break;
            const uint16_t *phi1 = toks + a_len;
            if (span_contains_col(phi1, phi_len, arrow_col)) continue;

            for (int b_len = 2; a_len + phi_len + b_len + phi_len <= len; ++b_len) {
                if (b_len > 32) break;
                int c_len = len - (a_len + phi_len + b_len + phi_len);
                if (c_len > 24) continue;
                const uint16_t *phi2 = toks + a_len + phi_len + b_len;
                if (tokens_equal(phi1, phi_len, phi2, phi_len)) {
                    if (arrow_col != 0 && span_contains_col(toks, len, arrow_col)) {
                        const uint16_t *bridge = toks + a_len + phi_len;
                        if (!span_contains_col(bridge, b_len, arrow_col)) continue;
                    }
                    *out_a   = (uint8_t)a_len;
                    *out_phi = (uint8_t)phi_len;
                    *out_b   = (uint8_t)b_len;
                    return 1;
                }
            }
        }
    }
    return 0;
}

static int find_concept_containing(const SomaBrain *b, const uint16_t *toks, int len) {
    for (uint32_t c = 0; c < b->concept_count; ++c) {
        if (!b->concepts[c].active) continue;
        for (uint8_t m = 0; m < b->concepts[c].member_count; ++m) {
            if (tokens_equal(b->concepts[c].members[m].tokens, b->concepts[c].members[m].len, toks, len)) {
                return (int)c;
            }
        }
    }
    return -1;
}

static void add_span_to_concept(SomaConcept *concept, const uint16_t *toks, int len) {
    for (uint8_t m = 0; m < concept->member_count; ++m) {
        if (tokens_equal(concept->members[m].tokens, concept->members[m].len, toks, len)) {
            return;
        }
    }
    if (concept->member_count < SOMA_MAX_CONCEPT_MEMS && len <= SOMA_MAX_SPAN_LEN) {
        memcpy(concept->members[concept->member_count].tokens, toks, (size_t)len * sizeof(uint16_t));
        concept->members[concept->member_count].len = (uint8_t)len;
        concept->member_count++;
    }
}

static void bind_into_l2_concept(
    SomaBrain      *b,
    const uint16_t *span1,
    int             len1,
    const uint16_t *span2,
    int             len2,
    float           dopamine
) {
    if (tokens_equal(span1, len1, span2, len2)) return;
    int c1 = find_concept_containing(b, span1, len1);
    int c2 = find_concept_containing(b, span2, len2);

    if (c1 >= 0 && c2 >= 0) {
        if (c1 == c2) {
            b->concepts[c1].weight = fminf(MAX_WEIGHT, b->concepts[c1].weight + 0.35f * dopamine);
            b->concepts[c1].armor  = fminf(0.98f, b->concepts[c1].armor + 0.12f * dopamine);
            return;
        }
        for (uint8_t m = 0; m < b->concepts[c2].member_count; ++m) {
            add_span_to_concept(
                &b->concepts[c1],
                b->concepts[c2].members[m].tokens,
                b->concepts[c2].members[m].len
            );
        }
        b->concepts[c1].weight = fmaxf(b->concepts[c1].weight, b->concepts[c2].weight) + 0.3f;
        b->concepts[c1].armor  = fminf(0.98f, fmaxf(b->concepts[c1].armor, b->concepts[c2].armor) + 0.1f);
        b->concepts[c2].active = 0;
        b->concepts[c2].member_count = 0;
        return;
    }

    int target_c = (c1 >= 0) ? c1 : c2;
    if (target_c >= 0) {
        add_span_to_concept(&b->concepts[target_c], span1, len1);
        add_span_to_concept(&b->concepts[target_c], span2, len2);
        b->concepts[target_c].weight = fminf(MAX_WEIGHT, b->concepts[target_c].weight + 0.4f * dopamine);
        b->concepts[target_c].armor  = fminf(0.98f, b->concepts[target_c].armor + 0.15f * dopamine);
        return;
    }

    int slot = -1;
    for (uint32_t i = 0; i < b->concept_count; ++i) {
        if (!b->concepts[i].active) { slot = (int)i; break; }
    }
    if (slot < 0 && b->concept_count < SOMA_MAX_CONCEPTS) {
        slot = (int)(b->concept_count++);
    }
    if (slot < 0) return;

    SomaConcept *nc = &b->concepts[slot];
    memset(nc, 0, sizeof(SomaConcept));
    nc->active = 1;
    nc->weight = fminf(MAX_WEIGHT, 1.0f * dopamine);
    nc->armor  = fminf(0.95f, 0.25f * dopamine);
    add_span_to_concept(nc, span1, len1);
    add_span_to_concept(nc, span2, len2);
}

static void upsert_l2_schema(
    SomaBrain      *b,
    const uint16_t *prefix, uint8_t prefix_len,
    const uint16_t *bridge, uint8_t bridge_len,
    const uint16_t *suffix, uint8_t suffix_len,
    float           dopamine
) {
    for (uint32_t s = 0; s < b->schema_count; ++s) {
        SomaSchema *sc = &b->schemas[s];
        if (!sc->active) continue;
        if (tokens_equal(sc->prefix, sc->prefix_len, prefix, prefix_len) &&
            tokens_equal(sc->bridge, sc->bridge_len, bridge, bridge_len) &&
            tokens_equal(sc->suffix, sc->suffix_len, suffix, suffix_len)) {
            sc->weight = fminf(MAX_WEIGHT, sc->weight + 0.6f * dopamine);
            sc->armor  = fminf(0.98f, sc->armor + 0.20f * dopamine);
            return;
        }
    }

    int slot = -1;
    for (uint32_t s = 0; s < b->schema_count; ++s) {
        if (!b->schemas[s].active) { slot = (int)s; break; }
    }
    if (slot < 0 && b->schema_count < SOMA_MAX_SCHEMAS) {
        slot = (int)(b->schema_count++);
    }
    if (slot < 0) return;

    SomaSchema *sc = &b->schemas[slot];
    memset(sc, 0, sizeof(SomaSchema));
    sc->active = 1;
    memcpy(sc->prefix, prefix, prefix_len * sizeof(uint16_t));
    sc->prefix_len = prefix_len;
    memcpy(sc->bridge, bridge, bridge_len * sizeof(uint16_t));
    sc->bridge_len = bridge_len;
    if (suffix_len > 0) {
        memcpy(sc->suffix, suffix, suffix_len * sizeof(uint16_t));
    }
    sc->suffix_len = suffix_len;
    sc->weight = fminf(MAX_WEIGHT, 1.4f * dopamine);
    sc->armor  = fminf(0.96f, 0.35f * dopamine);
}

static void induce_layer2_cortex(SomaBrain *b, uint32_t new_ep_idx, float dopamine) {
    const SomaEpisode *ep1 = &b->episodes[new_ep_idx];

    for (uint32_t j = 0; j < b->episode_count; ++j) {
        if (j == new_ep_idx) continue;
        const SomaEpisode *ep2 = &b->episodes[j];
        if (ep2->len == 0 || ep2->armor < 0.18f) continue;

        /* 1. Layer 2B Schema Induction */
        if (ep1->has_echo && ep2->has_echo &&
            ep1->echo_a_len == ep2->echo_a_len &&
            ep1->echo_b_len == ep2->echo_b_len) {
            int c1_len = ep1->len - (ep1->echo_a_len + 2 * ep1->echo_phi_len + ep1->echo_b_len);
            int c2_len = ep2->len - (ep2->echo_a_len + 2 * ep2->echo_phi_len + ep2->echo_b_len);
            if (c1_len == c2_len && c1_len >= 0 && c1_len <= 24) {
                const uint16_t *a1 = ep1->tokens;
                const uint16_t *a2 = ep2->tokens;
                const uint16_t *p1 = ep1->tokens + ep1->echo_a_len;
                const uint16_t *p2 = ep2->tokens + ep2->echo_a_len;
                const uint16_t *b1 = p1 + ep1->echo_phi_len;
                const uint16_t *b2 = p2 + ep2->echo_phi_len;
                const uint16_t *s1 = b1 + ep1->echo_b_len + ep1->echo_phi_len;
                const uint16_t *s2 = b2 + ep2->echo_b_len + ep2->echo_phi_len;

                if (tokens_equal(a1, ep1->echo_a_len, a2, ep2->echo_a_len) &&
                    tokens_equal(b1, ep1->echo_b_len, b2, ep2->echo_b_len) &&
                    tokens_equal(s1, c1_len, s2, c2_len) &&
                    !tokens_equal(p1, ep1->echo_phi_len, p2, ep2->echo_phi_len)) {
                    upsert_l2_schema(
                        b,
                        a1, ep1->echo_a_len,
                        b1, ep1->echo_b_len,
                        s1, (uint8_t)c1_len,
                        dopamine
                    );
                }
            }
        }

        /* 2. Layer 2A Concept Induction (only across non-dialogue statements so full Q&A sentences don't merge) */
        if (b->arrow_col != 0 &&
            (span_contains_col(ep1->tokens, ep1->len, b->arrow_col) ||
             span_contains_col(ep2->tokens, ep2->len, b->arrow_col))) {
            continue;
        }

        int min_l = (ep1->len < ep2->len) ? ep1->len : ep2->len;
        int lcp = 0;
        while (lcp < min_l && ep1->tokens[lcp] == ep2->tokens[lcp]) lcp++;
        int lcs = 0;
        while (lcs < (min_l - lcp) &&
               ep1->tokens[ep1->len - 1 - lcs] == ep2->tokens[ep2->len - 1 - lcs]) {
            lcs++;
        }

        int span1_len = (int)ep1->len - lcp - lcs;
        int span2_len = (int)ep2->len - lcp - lcs;
        if (span1_len >= 1 && span1_len <= 6 && span2_len >= 1 && span2_len <= 6) {
            const uint16_t *sp1 = ep1->tokens + lcp;
            const uint16_t *sp2 = ep2->tokens + lcp;
            if ((lcp >= 2 && lcs >= 1) || (lcp >= 3 && lcs == 0) || (lcp == 0 && lcs >= 3)) {
                bind_into_l2_concept(b, sp1, span1_len, sp2, span2_len, dopamine);
            }
        }
    }
}

static void record_cortical_episode(
    SomaBrain      *b,
    const uint16_t *cols,
    int32_t         len,
    float           dopamine,
    float           tension,
    float           pacemaker_rate
) {
    int clean_len = (int)len;
    while (clean_len > 0 && cols[clean_len - 1] == EOS_TOKEN_ID) {
        clean_len--;
    }
    if (clean_len < 2 || clean_len > SOMA_MAX_SEQ_TOKENS) return;

    for (uint32_t i = 0; i < b->episode_count; ++i) {
        if (tokens_equal(b->episodes[i].tokens, b->episodes[i].len, cols, clean_len)) {
            b->episodes[i].weight  = fminf(MAX_WEIGHT, b->episodes[i].weight + 0.5f * dopamine);
            b->episodes[i].armor   = fminf(0.98f, b->episodes[i].armor + 0.18f * dopamine * (0.98f - b->episodes[i].armor));
            if (tension > b->episodes[i].tension) {
                b->episodes[i].tension = fminf(1.2f, tension);
            }
            if (pacemaker_rate > b->episodes[i].pacemaker_rate) {
                b->episodes[i].pacemaker_rate = pacemaker_rate;
            }
            return;
        }
    }

    /* Update column document frequency (sensory habituation counter) on new episode */
    for (int i = 0; i < clean_len; ++i) {
        uint16_t c = cols[i];
        int dup = 0;
        for (int k = 0; k < i; ++k) {
            if (cols[k] == c) { dup = 1; break; }
        }
        if (!dup && c < SOMA_MAX_COLS) {
            b->col_doc_freq[c]++;
        }
    }

    uint32_t slot = 0;
    if (b->episode_count < SOMA_MAX_EPISODES) {
        slot = b->episode_count++;
    } else {
        float min_score = 1e30f;
        for (uint32_t i = 0; i < SOMA_MAX_EPISODES; ++i) {
            float sc = b->episodes[i].weight * (1.0f + 4.0f * b->episodes[i].armor);
            if (sc < min_score) {
                min_score = sc;
                slot = i;
            }
        }
    }

    SomaEpisode *ep = &b->episodes[slot];
    memset(ep, 0, sizeof(SomaEpisode));
    memcpy(ep->tokens, cols, (size_t)clean_len * sizeof(uint16_t));
    ep->len            = (uint8_t)clean_len;
    ep->weight         = fminf(MAX_WEIGHT, (pacemaker_rate > 0.0f) ? 2.2f : (0.9f * dopamine));
    ep->armor          = fminf(0.95f, (pacemaker_rate > 0.0f) ? 0.88f : (0.14f * dopamine));
    ep->tension        = fmaxf(0.0f, fminf(1.2f, tension));
    ep->pacemaker_rate = fmaxf(0.0f, pacemaker_rate);
    ep->has_echo       = (uint8_t)detect_echo_decomposition(
        ep->tokens, clean_len, b->arrow_col,
        &ep->echo_a_len, &ep->echo_phi_len, &ep->echo_b_len
    );

    /* Only induce permanent Layer-2 concept clusters & prefrontal schemas from meaningful high-dopamine experiences! */
    if (dopamine >= 1.15f) {
        induce_layer2_cortex(b, slot, dopamine);
    }
}

float soma_learn_sequence_ex(
    SomaBrain      *b,
    const uint16_t *cols,
    int32_t         len,
    float           dopamine,
    float           subconscious_tension,
    float           pacemaker_rate
) {
    if (!b || !cols || len <= 0) return 0.0f;
    if (dopamine <= 0.0f) dopamine = 1.0f;
    soma_reset_context(b);

    uint16_t c0 = cols[0];
    uint32_t base0 = make_neuron_id(c0, 0);

    /* Deterministic Sequence-Identity Onset Cell Assignment:
     * - Identical sequences (across passes or re-exposures) hash to the EXACT same onset cell -> builds high armor!
     * - Distinct sequences sharing a common 3-token prefix (e.g. '提醒我喝水' vs '提醒我站起来拉伸')
     *   separate cleanly onto distinct parallel minicolumn trajectories -> zero 25-char bridge collision!
     */
    int clean_len = (int)len;
    while (clean_len > 0 && cols[clean_len - 1] == EOS_TOKEN_ID) clean_len--;
    uint32_t seq_hash = 2166136261u;
    for (int i = 0; i < clean_len; ++i) {
        seq_hash ^= (uint32_t)cols[i];
        seq_hash *= 16777619u;
    }
    uint32_t preferred_cell = seq_hash % SOMA_CELLS_PER_COL;
    /* If preferred_cell is heavily armored by another sequence, probe least-loaded neighbor unless already wired to cols[1] */
    uint32_t chosen_cell = preferred_cell;
    if (clean_len >= 2) {
        const SomaNeuron *np = &b->neurons[base0 + preferred_cell];
        int matches_c1 = 0;
        for (uint32_t s = 0; s < np->count; ++s) {
            if (neuron_col(np->synapses[s].target) == cols[1]) { matches_c1 = 1; break; }
        }
        if (!matches_c1 && np->count > 0) {
            float min_load = 1e30f;
            for (uint32_t off = 0; off < SOMA_CELLS_PER_COL; ++off) {
                uint32_t c = (preferred_cell + off) % SOMA_CELLS_PER_COL;
                const SomaNeuron *cand = &b->neurons[base0 + c];
                float load = cand->in_armor_sum * 10.0f + (float)cand->count * 0.3f;
                if (load < min_load) { min_load = load; chosen_cell = c; }
                if (cand->count == 0) { chosen_cell = c; break; }
            }
        }
    }

    float surprise_sum = 0.0f;
    uint32_t onset_nid = base0 + chosen_cell;
    if (b->neurons[onset_nid].count == 0) {
        surprise_sum += 1.0f;
    }
    b->active_neurons[0] = onset_nid;
    b->active_count = 1;
    b->neurons[onset_nid].fire_count++;
    b->total_steps++;

    for (int32_t i = 1; i < len; ++i) {
        soma_observe_token(b, cols[i], 1, dopamine);
        surprise_sum += b->last_surprise;
    }

    record_cortical_episode(b, cols, len, dopamine, subconscious_tension, pacemaker_rate);
    return surprise_sum / (float)len;
}

float soma_learn_sequence(
    SomaBrain      *b,
    const uint16_t *cols,
    int32_t         len,
    float           dopamine
) {
    return soma_learn_sequence_ex(b, cols, len, dopamine, 0.0f, 0.0f);
}

static int32_t try_l2_schema_generate(
    SomaBrain      *b,
    const uint16_t *prompt,
    int32_t         prompt_len,
    uint16_t       *out_cols,
    int32_t         max_len,
    int32_t        *out_schema_id
) {
    int has_trailing_arrow = (b->arrow_col != 0 && prompt[prompt_len - 1] == b->arrow_col);
    int q_len = has_trailing_arrow ? (prompt_len - 1) : prompt_len;

    int best_sc = -1;
    int best_specificity = 0;
    int best_q_suffix_len = 0;
    int best_arrow_pos = -1;

    for (uint32_t s = 0; s < b->schema_count; ++s) {
        const SomaSchema *sc = &b->schemas[s];
        if (!sc->active || sc->prefix_len >= q_len) continue;
        if (!tokens_equal(prompt, sc->prefix_len, sc->prefix, sc->prefix_len)) continue;

        /* Check if `sc->bridge` contains `arrow_col` (e.g. `靠不靠谱➔评估「` has pre-arrow suffix `靠不靠谱`!) */
        int arrow_pos = -1;
        if (b->arrow_col != 0) {
            for (int k = 0; k < sc->bridge_len; ++k) {
                if (sc->bridge[k] == b->arrow_col) { arrow_pos = k; break; }
            }
        }

        int q_suffix_len = (arrow_pos > 0) ? arrow_pos : 0;
        if (sc->prefix_len + q_suffix_len >= q_len) continue;
        if (q_suffix_len > 0 &&
            !tokens_equal(prompt + (q_len - q_suffix_len), q_suffix_len, sc->bridge, q_suffix_len)) {
            continue;
        }

        int spec = (int)sc->prefix_len + q_suffix_len;
        if (spec > best_specificity) {
            best_specificity  = spec;
            best_sc           = (int)s;
            best_q_suffix_len = q_suffix_len;
            best_arrow_pos    = arrow_pos;
        }
    }
    if (best_sc < 0) return 0;

    SomaSchema *sc = &b->schemas[best_sc];
    int phi_len = q_len - (int)sc->prefix_len - best_q_suffix_len;
    if (phi_len < 1 || phi_len > SOMA_MAX_SPAN_LEN + 10) return 0;
    const uint16_t *phi_ptr = prompt + sc->prefix_len;

    int32_t out_idx = 0;
    int bridge_start = 0;
    if (best_arrow_pos >= 0) {
        /* If caller passed trailing `➔`, emit strictly after `➔` in bridge; otherwise include `➔` */
        bridge_start = has_trailing_arrow ? (best_arrow_pos + 1) : best_arrow_pos;
    }

    for (int i = bridge_start; i < sc->bridge_len && out_idx < max_len; ++i) {
        out_cols[out_idx++] = sc->bridge[i];
    }
    for (int i = 0; i < phi_len && out_idx < max_len; ++i) {
        out_cols[out_idx++] = phi_ptr[i];
    }
    for (int i = 0; i < sc->suffix_len && out_idx < max_len; ++i) {
        out_cols[out_idx++] = sc->suffix[i];
    }

    sc->hit_count++;
    *out_schema_id = best_sc;
    return out_idx;
}

static int32_t try_l2_concept_generate(
    SomaBrain      *b,
    const uint16_t *prompt,
    int32_t         prompt_len,
    uint16_t       *out_cols,
    int32_t         max_len,
    int32_t        *out_concept_id
) {
    for (uint32_t c = 0; c < b->concept_count; ++c) {
        const SomaConcept *concept = &b->concepts[c];
        if (!concept->active || concept->member_count < 2) continue;

        for (uint8_t mq = 0; mq < concept->member_count; ++mq) {
            const SomaSpan *q_span = &concept->members[mq];
            if (q_span->len == 0 || q_span->len > prompt_len) continue;

            for (int pos = 0; pos <= prompt_len - q_span->len; ++pos) {
                if (!tokens_equal(prompt + pos, q_span->len, q_span->tokens, q_span->len)) {
                    continue;
                }
                int after_q_len = prompt_len - (pos + q_span->len);
                if (pos == 0 && after_q_len == 0) continue;

                const uint16_t *prefix_ctx = prompt;
                const uint16_t *after_ctx  = prompt + pos + q_span->len;

                int best_ep = -1;
                int best_sib_idx = -1;
                float best_ep_score = 0.0f;

                for (uint32_t e = 0; e < b->episode_count; ++e) {
                    const SomaEpisode *ep = &b->episodes[e];
                    if (ep->len <= pos + after_q_len) continue;
                    if (pos > 0 && !tokens_equal(ep->tokens, pos, prefix_ctx, pos)) continue;

                    for (uint8_t ms = 0; ms < concept->member_count; ++ms) {
                        if (ms == mq) continue;
                        const SomaSpan *s_span = &concept->members[ms];
                        int needed_prefix = pos + s_span->len + after_q_len;
                        if (ep->len <= needed_prefix) continue;

                        if (tokens_equal(ep->tokens + pos, s_span->len, s_span->tokens, s_span->len) &&
                            tokens_equal(ep->tokens + pos + s_span->len, after_q_len, after_ctx, after_q_len)) {
                            float sc = ep->weight * (1.0f + 2.0f * ep->armor);
                            if (sc > best_ep_score) {
                                best_ep_score = sc;
                                best_ep = (int)e;
                                best_sib_idx = (int)ms;
                            }
                        }
                    }
                }

                if (best_ep >= 0 && best_sib_idx >= 0) {
                    const SomaEpisode *ep = &b->episodes[best_ep];
                    const SomaSpan *s_span = &concept->members[best_sib_idx];
                    int cont_start = pos + s_span->len + after_q_len;
                    int32_t out_idx = 0;

                    for (int k = cont_start; k < ep->len && out_idx < max_len; ) {
                        if (k + s_span->len <= ep->len &&
                            tokens_equal(ep->tokens + k, s_span->len, s_span->tokens, s_span->len)) {
                            for (int qk = 0; qk < q_span->len && out_idx < max_len; ++qk) {
                                out_cols[out_idx++] = q_span->tokens[qk];
                            }
                            k += s_span->len;
                        } else {
                            out_cols[out_idx++] = ep->tokens[k++];
                        }
                    }
                    if (out_idx > 0) {
                        *out_concept_id = (int32_t)c;
                        return out_idx;
                    }
                }
            }
        }
    }
    return 0;
}

/* Layer 2C: Habituation-Weighted Sparse Associative Cortical Resonance (handles natural conversational phrasing!)
 * Strictly requires >= 68% query specificity coverage so non-category queries like '石头怎么保鲜' STILL stay 100% silent!
 */
static int32_t try_l2_associative_resonance(
    const SomaBrain *b,
    const uint16_t  *prompt,
    int32_t          prompt_len,
    uint16_t        *out_cols,
    int32_t          max_len,
    int32_t         *out_ep_id
) {
    if (b->arrow_col == 0 || prompt_len < 2) return 0;
    int q_len = prompt_len;
    if (prompt[q_len - 1] == b->arrow_col) q_len--;
    if (q_len < 2) return 0;

    float q_energy = 0.0f;
    for (int i = 0; i < q_len; ++i) {
        float g = column_specificity(b, prompt[i]);
        q_energy += g * g;
    }
    if (q_energy <= 0.01f) return 0;

    int best_ep = -1;
    int best_ans_start = 0;
    float best_sim = 0.0f;

    for (uint32_t e = 0; e < b->episode_count; ++e) {
        const SomaEpisode *ep = &b->episodes[e];
        if (ep->len < 4) continue;

        /* Locate arrow separator in episode */
        int arrow_pos = -1;
        for (int k = 0; k < ep->len; ++k) {
            if (ep->tokens[k] == b->arrow_col) { arrow_pos = k; break; }
        }
        if (arrow_pos < 2 || arrow_pos + 1 >= ep->len) continue;

        float ep_energy = 0.0f;
        float shared_energy = 0.0f;
        int matched_tokens = 0;

        for (int k = 0; k < arrow_pos; ++k) {
            float gk = column_specificity(b, ep->tokens[k]);
            ep_energy += gk * gk;
        }
        if (ep_energy <= 0.01f) continue;

        for (int i = 0; i < q_len; ++i) {
            uint16_t qc = prompt[i];
            if (span_contains_col(ep->tokens, arrow_pos, qc)) {
                float gq = column_specificity(b, qc);
                shared_energy += gq * gq;
                matched_tokens++;
            }
        }

        float q_coverage  = shared_energy / q_energy;
        float ep_coverage = shared_energy / ep_energy;
        float cosine      = shared_energy / sqrtf(q_energy * ep_energy);
        int strong_match  = (matched_tokens >= 2 && q_coverage >= 0.68f && ep_coverage >= 0.72f && cosine >= 0.66f)
                         || (matched_tokens >= 3 && ep_coverage >= 0.92f && cosine >= 0.60f);
        if (strong_match) {
            if (cosine > best_sim) {
                best_sim = cosine;
                best_ep = (int)e;
                best_ans_start = arrow_pos + 1;
            }
        }
    }

    if (best_ep < 0) return 0;
    const SomaEpisode *win = &b->episodes[best_ep];
    int32_t out_idx = 0;
    if (prompt[prompt_len - 1] != b->arrow_col && out_idx < max_len) {
        out_cols[out_idx++] = b->arrow_col;
    }
    for (int k = best_ans_start; k < win->len && out_idx < max_len; ++k) {
        out_cols[out_idx++] = win->tokens[k];
    }
    *out_ep_id = best_ep;
    return out_idx;
}

int32_t soma_predict_next(
    SomaBrain *b,
    uint16_t  *out_cols,
    float     *out_scores,
    int32_t    top_k
) {
    if (!b || top_k <= 0) return 0;
    compute_dendritic_predictions(b);

    int32_t found = 0;
    for (uint32_t i = 0; i < b->touched_cols_count; ++i) {
        uint16_t col = b->touched_cols[i];
        float sc = b->col_scores[col];
        if (sc <= 0.01f) continue;

        int32_t pos = found;
        if (found < top_k) {
            found++;
        } else if (sc <= out_scores[top_k - 1]) {
            continue;
        } else {
            pos = top_k - 1;
        }
        while (pos > 0 && sc > out_scores[pos - 1]) {
            out_scores[pos] = out_scores[pos - 1];
            out_cols[pos]   = out_cols[pos - 1];
            pos--;
        }
        out_scores[pos] = sc;
        out_cols[pos]   = col;
    }
    return found;
}

int32_t soma_generate(
    SomaBrain      *b,
    const uint16_t *prompt_cols,
    int32_t         prompt_len,
    uint16_t       *out_cols,
    int32_t         max_len,
    uint16_t        stop_col
) {
    if (!b || max_len <= 0 || prompt_len <= 0) return 0;
    b->last_gen_mode   = SOMA_GEN_NONE;
    b->last_l2_unit_id = -1;

    /* 1. Layer 1 Fast Sensory-Motor Minicolumn Trajectory */
    soma_reset_context(b);
    int l1_broken = 0;
    int l1_had_surprise_jump = 0;
    for (int32_t i = 0; i < prompt_len; ++i) {
        soma_observe_token(b, prompt_cols[i], 0, 1.0f);
        if (i > 0 && b->active_count == 0) {
            l1_broken = 1;
        }
        if (i > 0 && b->last_surprise >= 0.99f) {
            l1_had_surprise_jump = 1;
        }
    }

    int prompt_has_arrow = span_contains_col(prompt_cols, prompt_len, b->arrow_col);
    int32_t generated = 0;
    uint16_t l1_buf[SOMA_MAX_SEQ_TOKENS];
    int32_t l1_cap = (max_len < SOMA_MAX_SEQ_TOKENS) ? max_len : SOMA_MAX_SEQ_TOKENS;
    if (!l1_broken && b->active_count > 0) {
        for (int32_t step = 0; step < l1_cap; ++step) {
            uint16_t next_col = 0;
            float next_score = 0.0f;
            int32_t n = soma_predict_next(b, &next_col, &next_score, 1);
            if (n <= 0 || next_score < 0.16f) break;
            /* Never allow an answer generation after `➔` to jump across a second `➔` into another QA! */
            if (prompt_has_arrow && b->arrow_col != 0 && next_col == b->arrow_col) {
                generated = 0;
                break;
            }
            l1_buf[generated++] = next_col;
            if (next_col == stop_col) break;
            soma_observe_token(b, next_col, 0, 1.0f);
        }
    }

    /* Tier 1: Unbroken exact Layer-1 dendritic lock-on reached EOS */
    if (!l1_had_surprise_jump && generated > 0 && l1_buf[generated - 1] == stop_col) {
        memcpy(out_cols, l1_buf, (size_t)generated * sizeof(uint16_t));
        b->last_gen_mode = SOMA_GEN_L1_EPISODIC;
        return generated;
    }

    /* Tier 2A: Layer 2B Prefrontal Role-Filler Variable-Binding Schema */
    int32_t schema_id = -1;
    int32_t l2_schema_len = try_l2_schema_generate(
        b, prompt_cols, prompt_len, out_cols, max_len, &schema_id
    );
    if (l2_schema_len > 0) {
        b->last_gen_mode   = SOMA_GEN_L2_SCHEMA;
        b->last_l2_unit_id = schema_id;
        return l2_schema_len;
    }

    /* Tier 2B: Layer 2A Concept Analogical Transfer */
    int32_t concept_id = -1;
    int32_t l2_concept_len = try_l2_concept_generate(
        b, prompt_cols, prompt_len, out_cols, max_len, &concept_id
    );
    if (l2_concept_len > 0) {
        b->last_gen_mode   = SOMA_GEN_L2_CONCEPT;
        b->last_l2_unit_id = concept_id;
        return l2_concept_len;
    }

    /* Tier 3: Layer 1 Multi-Timescale Skip-Trace Recovery (e.g. omitted words '贾维斯在芯片上') */
    if (generated > 0 && l1_buf[generated - 1] == stop_col) {
        memcpy(out_cols, l1_buf, (size_t)generated * sizeof(uint16_t));
        b->last_gen_mode = SOMA_GEN_L1_EPISODIC;
        return generated;
    }

    /* Tier 4: Layer 2C Sparse Habituation-Weighted Associative Resonance (natural conversational phrasing) */
    if (b->arrow_col != 0 && prompt_cols[prompt_len - 1] == b->arrow_col) {
        int32_t ep_id = -1;
        int32_t l2_res_len = try_l2_associative_resonance(
            b, prompt_cols, prompt_len, out_cols, max_len, &ep_id
        );
        if (l2_res_len > 0) {
            b->last_gen_mode   = SOMA_GEN_L2_RESONANCE;
            b->last_l2_unit_id = ep_id;
            return l2_res_len;
        }
    }

    if (generated > 0) {
        memcpy(out_cols, l1_buf, (size_t)generated * sizeof(uint16_t));
        b->last_gen_mode = SOMA_GEN_L1_EPISODIC;
    }
    return generated;
}

int32_t soma_get_last_gen_mode(const SomaBrain *b) { return b ? b->last_gen_mode : SOMA_GEN_NONE; }
int32_t soma_get_last_l2_id(const SomaBrain *b)    { return b ? b->last_l2_unit_id : -1; }

/* =========================================================================
 * PURE-C SUBCONSCIOUS ASSOCIATIVE SPIKING & INHIBITORY GATE
 * ========================================================================= */

int32_t soma_subconscious_pulse(
    SomaBrain      *b,
    const uint16_t *stimulus_cols,
    int32_t         stimulus_len,
    float           inhibitory_current,
    uint16_t       *out_cols,
    int32_t         max_out,
    int32_t        *out_len,
    float          *out_voltage
) {
    if (!b || !out_cols || !out_len) return SOMA_PULSE_SILENT;
    *out_len = 0;
    if (out_voltage) *out_voltage = 0.0f;

    /* Social Turn Lock: never spam a second proactive ping while previous proactive ping is unanswered! */
    if (b->awaiting_owner_turn) {
        return SOMA_PULSE_SILENT;
    }

    int best_ep = -1;
    float best_v = 0.0f;

    for (uint32_t e = 0; e < b->episode_count; ++e) {
        SomaEpisode *ep = &b->episodes[e];
        if (ep->cooldown_sec > 0.0f) continue;
        if (ep->tension <= 0.05f || ep->len == 0) continue;

        /* Associative resonance current I_ext from external world cue / internal thought */
        float i_ext = 0.0f;
        int matched = 0;
        for (int s = 0; s < stimulus_len; ++s) {
            uint16_t sc = stimulus_cols[s];
            if (sc > 3 && span_contains_col(ep->tokens, ep->len, sc)) {
                float g = column_specificity(b, sc);
                i_ext += 0.32f * (0.4f + g);
                matched++;
            }
        }
        if (stimulus_len > 0 && matched == 0 && !ep->pending_mouth) {
            continue;
        }

        float base_v = fminf(0.82f, ep->weight * 0.32f) * ep->tension;
        float v_total = base_v + fminf(0.75f, i_ext) + (ep->pending_mouth ? 0.25f : 0.0f);
        if (v_total > best_v) {
            best_v = v_total;
            best_ep = (int)e;
        }
    }

    const float spike_theta = 0.85f;
    if (best_ep < 0 || best_v < spike_theta) {
        return SOMA_PULSE_SILENT;
    }

    SomaEpisode *win = &b->episodes[best_ep];
    if (out_voltage) *out_voltage = best_v;

    /* Check Physical Pulse Inhibitory Gate (e.g. owner hammering keyboard in deep flow!) */
    if (best_v < spike_theta + inhibitory_current) {
        win->pending_mouth = 1; /* Hold on the tip of the tongue! */
        int copy_n = (win->len < max_out) ? win->len : max_out;
        memcpy(out_cols, win->tokens, (size_t)copy_n * sizeof(uint16_t));
        *out_len = copy_n;
        return SOMA_PULSE_INHIBITED;
    }

    /* Pierced threshold while owner is in a breathing window -> FIRE SPIKE & discharge tension! */
    int copy_n = (win->len < max_out) ? win->len : max_out;
    memcpy(out_cols, win->tokens, (size_t)copy_n * sizeof(uint16_t));
    *out_len = copy_n;
    win->pending_mouth = 0;
    win->tension = (win->pacemaker_rate > 0.0f) ? 0.05f : 0.0f;
    b->last_spiked_ep = best_ep;
    b->awaiting_owner_turn = 1; /* Lock proactive channel until owner responds! */
    return SOMA_PULSE_SPIKED;
}

int32_t soma_quench_tension(
    SomaBrain      *b,
    const uint16_t *cue_cols,
    int32_t         cue_len,
    int             cancel_forever,
    float           cooldown_sec,
    uint16_t       *out_cols,
    int32_t         max_out,
    int32_t        *out_len
) {
    if (!b || !out_cols || !out_len) return 0;
    *out_len = 0;
    b->awaiting_owner_turn = 0;

    int target_ep = -1;
    float best_match = 0.0f;

    for (uint32_t e = 0; e < b->episode_count; ++e) {
        const SomaEpisode *ep = &b->episodes[e];
        if (ep->len == 0 || (ep->tension <= 0.01f && ep->pacemaker_rate <= 0.0f)) continue;
        float score = 0.0f;
        for (int i = 0; i < cue_len; ++i) {
            if (cue_cols[i] > 3 && span_contains_col(ep->tokens, ep->len, cue_cols[i])) {
                score += 1.0f + column_specificity(b, cue_cols[i]);
            }
        }
        if (score > best_match) {
            best_match = score;
            target_ep = (int)e;
        }
    }

    /* If owner simply said '好的，已经弄完了' without repeating the noun, quench the most recently reminded episode! */
    if (target_ep < 0 && b->last_spiked_ep >= 0 && (uint32_t)b->last_spiked_ep < b->episode_count) {
        SomaEpisode *cand = &b->episodes[b->last_spiked_ep];
        if (cand->len > 0 && (cand->tension > 0.0f || cand->pacemaker_rate > 0.0f)) {
            target_ep = b->last_spiked_ep;
        }
    }
    /* Or fallback to single active pacemaker/tension if only 1 exists */
    if (target_ep < 0) {
        for (uint32_t e = 0; e < b->episode_count; ++e) {
            if (b->episodes[e].pacemaker_rate > 0.0f || b->episodes[e].tension > 0.2f) {
                target_ep = (int)e;
                break;
            }
        }
    }
    if (target_ep < 0) return 0;

    SomaEpisode *ep = &b->episodes[target_ep];
    int copy_n = (ep->len < max_out) ? ep->len : max_out;
    memcpy(out_cols, ep->tokens, (size_t)copy_n * sizeof(uint16_t));
    *out_len = copy_n;

    ep->tension = 0.0f;
    ep->pending_mouth = 0;
    if (cancel_forever) {
        ep->pacemaker_rate = 0.0f;
        ep->cooldown_sec = 0.0f;
    } else if (ep->pacemaker_rate > 0.0f) {
        ep->cooldown_sec = (cooldown_sec > 0.0f) ? cooldown_sec : 2700.0f; /* Default 45 min satiation! */
    }
    if (b->last_spiked_ep == target_ep) {
        b->last_spiked_ep = -1;
    }
    return 1;
}

int32_t soma_pacemaker_tick(
    SomaBrain *b,
    float      dt_sec,
    float      inhibitory_current,
    uint16_t  *out_cols,
    int32_t    max_out,
    int32_t   *out_len,
    float     *out_voltage
) {
    if (!b || !out_cols || !out_len || dt_sec <= 0.0f) return SOMA_PULSE_SILENT;
    *out_len = 0;
    if (out_voltage) *out_voltage = 0.0f;

    uint32_t h = (uint32_t)(b->total_steps * 2654435761u + (uint32_t)(dt_sec * 1000.0f));
    b->total_steps++;
    float jitter = ((float)(h & 0xFF) / 255.0f - 0.45f) * 0.008f;

    int best_ep = -1;
    float best_v = 0.0f;

    for (uint32_t e = 0; e < b->episode_count; ++e) {
        SomaEpisode *ep = &b->episodes[e];
        if (ep->len == 0) continue;

        /* Count down physiological satiation refractory period first! */
        if (ep->cooldown_sec > 0.0f) {
            if (dt_sec >= ep->cooldown_sec) {
                float rem = dt_sec - ep->cooldown_sec;
                ep->cooldown_sec = 0.0f;
                if (ep->pacemaker_rate > 0.0f && rem > 0.0f) {
                    ep->tension = fminf(1.45f, ep->tension + ep->pacemaker_rate * rem);
                }
            } else {
                ep->cooldown_sec -= dt_sec;
                continue;
            }
        } else if (ep->pacemaker_rate > 0.0f) {
            float dv = ep->pacemaker_rate * dt_sec + jitter;
            if (dv > 0.0f) {
                ep->tension = fminf(1.45f, ep->tension + dv);
            }
        }

        if (ep->tension <= 0.10f && !ep->pending_mouth) continue;
        float v_total = ep->tension + (ep->pending_mouth ? 0.22f : 0.0f);
        if (v_total > best_v) {
            best_v = v_total;
            best_ep = (int)e;
        }
    }

    /* Social Turn Lock: charge silently in background, NEVER double-ping chat while awaiting owner reply! */
    if (b->awaiting_owner_turn) {
        return SOMA_PULSE_SILENT;
    }

    const float spike_theta = 0.95f;
    if (best_ep < 0 || best_v < spike_theta) {
        return SOMA_PULSE_SILENT;
    }

    SomaEpisode *win = &b->episodes[best_ep];
    if (out_voltage) *out_voltage = best_v;

    if (best_v < spike_theta + inhibitory_current) {
        win->pending_mouth = 1;
        int copy_n = (win->len < max_out) ? win->len : max_out;
        memcpy(out_cols, win->tokens, (size_t)copy_n * sizeof(uint16_t));
        *out_len = copy_n;
        return SOMA_PULSE_INHIBITED;
    }

    int copy_n = (win->len < max_out) ? win->len : max_out;
    memcpy(out_cols, win->tokens, (size_t)copy_n * sizeof(uint16_t));
    *out_len = copy_n;
    win->pending_mouth = 0;
    win->tension = (win->pacemaker_rate > 0.0f) ? 0.05f : 0.0f;
    b->last_spiked_ep = best_ep;
    b->awaiting_owner_turn = 1; /* Lock proactive channel until owner speaks next! */
    return SOMA_PULSE_SPIKED;
}

uint32_t soma_get_tension_episodes(
    const SomaBrain *b,
    uint32_t        *out_ep_indices,
    float           *out_voltages,
    float           *out_armors,
    uint8_t         *out_pending_mouth,
    uint32_t         max_items
) {
    if (!b || max_items == 0) return 0;
    uint32_t cnt = 0;
    for (uint32_t e = 0; e < b->episode_count && cnt < max_items; ++e) {
        const SomaEpisode *ep = &b->episodes[e];
        if (ep->tension <= 0.06f && ep->pacemaker_rate <= 0.0f) continue;
        if (ep->len == 0) continue;
        float v = (ep->pacemaker_rate > 0.0f)
                ? ((ep->cooldown_sec > 0.0f) ? -ep->cooldown_sec : (ep->tension + (ep->pending_mouth ? 0.22f : 0.0f)))
                : (fminf(0.82f, ep->weight * 0.32f) * ep->tension + (ep->pending_mouth ? 0.25f : 0.0f));
        out_ep_indices[cnt]    = e;
        out_voltages[cnt]      = v;
        out_armors[cnt]        = ep->armor;
        out_pending_mouth[cnt] = ep->pending_mouth;
        cnt++;
    }
    return cnt;
}

uint32_t soma_get_episode_tokens(
    const SomaBrain *b,
    uint32_t         ep_idx,
    uint16_t        *out_tokens,
    uint32_t         max_tokens
) {
    if (!b || ep_idx >= b->episode_count) return 0;
    uint32_t n = b->episodes[ep_idx].len;
    if (n > max_tokens) n = max_tokens;
    memcpy(out_tokens, b->episodes[ep_idx].tokens, n * sizeof(uint16_t));
    return n;
}

/* =========================================================================
 * LAYER 3: Kanerva Random-Indexing Semantic & Inverted Conversational Cortex
 * ========================================================================= */

/* Exact collision-free open-addressed bigram slot lookup [SOMA_MAX_COLS .. SOMA_L3_FEATS) */
static inline int32_t lookup_bigram_feat(SomaBrain *b, uint16_t a, uint16_t b_col, int create) {
    uint32_t key = (((uint32_t)a) << 16) | (uint32_t)b_col;
    uint32_t cap = SOMA_L3_FEATS - SOMA_MAX_COLS;
    uint32_t h = (((uint32_t)a * 2654435761u) ^ ((uint32_t)b_col * 2246822519u)) % cap;
    for (uint32_t step = 0; step < 64; ++step) {
        uint32_t slot = SOMA_MAX_COLS + ((h + step) % cap);
        uint32_t cur = b->l3_feat_keys[slot];
        if (cur == key) return (int32_t)slot;
        if (cur == 0) {
            if (!create) return -1;
            b->l3_feat_keys[slot] = key;
            return (int32_t)slot;
        }
    }
    return -1;
}

/* Deterministic sparse ternary projection R_f: 6 non-zero (+1 / -1) dimensions in R^128 */
static inline void ri_add_ternary_signature(float *dst_vec, uint32_t feat_id, float scale) {
    uint32_t seed = feat_id * 2654435761u + 1013904223u;
    for (int k = 0; k < 6; ++k) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        uint32_t dim = seed % SOMA_RI_DIM;
        float sign = (seed & 0x100u) ? scale : -scale;
        dst_vec[dim] += sign;
    }
}

typedef struct {
    uint32_t feat;
    uint16_t c1;
    uint16_t c2;
} SomaL3FeatItem;

static uint32_t extract_l3_feat_items(
    SomaBrain      *b,
    const uint16_t *cols,
    int32_t         len,
    int             create_bigrams,
    SomaL3FeatItem *out_items,
    uint32_t        max_feats
) {
    uint32_t n = 0;
    /* 1. Unigram features [4 .. SOMA_MAX_COLS) */
    for (int32_t i = 0; i < len && n < max_feats; ++i) {
        uint16_t c = cols[i];
        if (c <= 3 || c >= SOMA_MAX_COLS) continue;
        uint32_t f = (uint32_t)c;
        int dup = 0;
        for (uint32_t j = 0; j < n; ++j) {
            if (out_items[j].feat == f) { dup = 1; break; }
        }
        if (!dup) {
            out_items[n].feat = f;
            out_items[n].c1   = c;
            out_items[n].c2   = 0;
            n++;
        }
    }
    /* 2. Exact collision-free Bigram cortical assemblies [SOMA_MAX_COLS .. SOMA_L3_FEATS) */
    for (int32_t i = 0; i + 1 < len && n < max_feats; ++i) {
        if (cols[i] <= 3 || cols[i + 1] <= 3) continue;
        if (cols[i] >= SOMA_MAX_COLS || cols[i + 1] >= SOMA_MAX_COLS) continue;
        int32_t slot = lookup_bigram_feat(b, cols[i], cols[i + 1], create_bigrams);
        uint32_t bf = (slot >= 0) ? (uint32_t)slot : 0u;
        int dup = 0;
        for (uint32_t j = 0; j < n; ++j) {
            if (bf != 0u && out_items[j].feat == bf) { dup = 1; break; }
            if (bf == 0u && out_items[j].feat == 0u && out_items[j].c1 == cols[i] && out_items[j].c2 == cols[i + 1]) {
                dup = 1; break;
            }
        }
        if (!dup) {
            out_items[n].feat = bf;
            out_items[n].c1   = cols[i];
            out_items[n].c2   = cols[i + 1];
            n++;
        }
    }
    return n;
}

/* Hebbian Co-activation (PMI) + Cortical Habituation (IDF) weight:
 * Genuine 2-char Chinese words ('火锅','失眠','焦虑','大雨') have high PMI = log(N*df(ab)/(df(a)*df(b))),
 * whereas accidental cross-word boundaries ('的火','最舒') have PMI <= 0 and are automatically suppressed!
 * Unseen OOV bigrams (feat == 0) retain moderate IDF weight in query norm so unknown questions ('石头怎么保鲜') don't hallucinate!
 */
static inline float l3_item_weight(const SomaBrain *b, const SomaL3FeatItem *it) {
    uint32_t feat = it->feat;
    float total = (float)(b->l3_pair_count > 10 ? b->l3_pair_count : 100);
    if (feat == 0u) {
        /* Unseen OOV bigram: check if either char is a grammatical stop-char */
        uint32_t d1 = b->l3_feat_df[it->c1];
        uint32_t d2 = b->l3_feat_df[it->c2];
        if (d1 > (b->l3_pair_count / 18 + 8) || d2 > (b->l3_pair_count / 18 + 8)) {
            return 2.0f; /* Cross-stopword boundary like '的石' */
        }
        return logf(1.0f + total) * 4.5f; /* True unseen OOV content concept like '保鲜' */
    }
    uint32_t df = b->l3_feat_df[feat];
    float raw_idf = logf(1.0f + total / (1.0f + (float)df));
    if (feat < SOMA_MAX_COLS) {
        if (df > (b->l3_pair_count / 18 + 8)) {
            return raw_idf * 0.06f;
        }
        if (df > (b->l3_pair_count / 45 + 8)) {
            return raw_idf * 0.75f;
        }
        /* Specific content characters ('饿','眠','辣','雨','冷','困','锅') assist 2-char bigrams without overpowering them */
        return raw_idf * 1.15f;
    }
    if (df > (b->l3_pair_count / 55 + 12)) {
        return raw_idf * 0.40f;
    }
    float cap_df = fmaxf(100.0f, total / 14.0f);
    float df1 = fminf(cap_df, (float)(b->l3_feat_df[it->c1] + 1u));
    float df2 = fminf(cap_df, (float)(b->l3_feat_df[it->c2] + 1u));
    float pmi = logf((total * ((float)df + 0.5f)) / (df1 * df2));
    float pmi_gain = fminf(4.6f, fmaxf(0.15f, pmi));
    return raw_idf * (0.85f + 0.75f * pmi_gain);
}

static inline float l3_unigram_idf(const SomaBrain *b, uint16_t col) {
    uint32_t df = b->l3_feat_df[col];
    float total = (float)(b->l3_pair_count > 10 ? b->l3_pair_count : 100);
    float raw_idf = logf(1.0f + total / (1.0f + (float)df));
    if (df > (b->l3_pair_count / 18 + 8)) {
        return raw_idf * 0.08f;
    }
    return raw_idf * 0.85f;
}

static void append_posting(SomaPostingList *pl, uint32_t pair_id) {
    if (pl->count == pl->capacity) {
        uint32_t ncap = (pl->capacity == 0) ? 8 : (pl->capacity * 2);
        uint32_t * mem = (uint32_t *)realloc(pl->pair_ids, ncap * sizeof(uint32_t));
        if (!mem) return;
        pl->pair_ids = mem;
        pl->capacity = ncap;
    }
    pl->pair_ids[pl->count++] = pair_id;
}

int32_t soma_l3_ingest_pair(
    SomaBrain      *b,
    const uint16_t *q_cols,
    int32_t         q_len,
    const uint16_t *a_cols,
    int32_t         a_len
) {
    if (!b || !q_cols || !a_cols || q_len < 2 || a_len < 2) return -1;
    if (q_len > 80) q_len = 80;
    if (a_len > 90) a_len = 90;
    if (b->l3_pair_count >= SOMA_L3_MAX_PAIRS) return -1;
    if (b->l3_pool_used + (uint32_t)(q_len + a_len) >= SOMA_L3_POOL_CAP) return -1;

    uint32_t pid = b->l3_pair_count++;
    SomaL3Pair *pair = &b->l3_pairs[pid];
    memset(pair, 0, sizeof(SomaL3Pair));

    pair->q_offset = b->l3_pool_used;
    pair->q_len    = (uint8_t)q_len;
    memcpy(b->l3_token_pool + b->l3_pool_used, q_cols, (size_t)q_len * sizeof(uint16_t));
    b->l3_pool_used += (uint32_t)q_len;

    pair->a_offset = b->l3_pool_used;
    pair->a_len    = (uint8_t)a_len;
    memcpy(b->l3_token_pool + b->l3_pool_used, a_cols, (size_t)a_len * sizeof(uint16_t));
    b->l3_pool_used += (uint32_t)a_len;

    for (int32_t i = 0; i < q_len; ++i) {
        if (q_cols[i] < SOMA_MAX_COLS && q_cols[i] > b->max_col_used) b->max_col_used = q_cols[i];
    }
    for (int32_t i = 0; i < a_len; ++i) {
        if (a_cols[i] < SOMA_MAX_COLS && a_cols[i] > b->max_col_used) b->max_col_used = a_cols[i];
    }

    /* 1. Extract cortical unigram + exact bigram features & update L3 document frequencies */
    SomaL3FeatItem feats[160];
    uint32_t nf = extract_l3_feat_items(b, q_cols, q_len, 1, feats, 160);
    for (uint32_t i = 0; i < nf; ++i) {
        if (feats[i].feat == 0u) continue;
        b->l3_feat_df[feats[i].feat]++;
        append_posting(&b->l3_postings[feats[i].feat], pid);
    }

    b->l3_distilled = 0;
    return (int32_t)pid;
}

uint64_t soma_l3_sleep_distill(SomaBrain *b) {
    if (!b || b->l3_pair_count == 0) return 0;

    /* 1. Two-Pass Reflective Random Indexing (RRI, 0% Backprop):
     * Pass 1A: Project each dialogue episode d=(Q_d, A_d) into a 128-dim elemental hypervector
     *          using content unigrams + bigrams weighted by IDF, stored temporarily in p->sem_vec.
     * Pass 1B: Consolidate reflective word vectors V_w = norm(sum_{d ni w} D_d), capturing 2nd-order
     *          semantic manifolds ('雨'<->'伞/淋/湿', '饿'<->'饭/吃/宵/胃', '眠'<->'睡/熬/夜/困')!
     */
    memset(b->ri_word_vecs, 0, (size_t)SOMA_MAX_COLS * SOMA_RI_DIM * sizeof(float));
    uint32_t stop_char_cutoff = (b->l3_pair_count / 14) + 16;
    SomaL3FeatItem feats[160];

    for (uint32_t pid = 0; pid < b->l3_pair_count; ++pid) {
        SomaL3Pair *p = &b->l3_pairs[pid];
        const uint16_t *q_cols = b->l3_token_pool + p->q_offset;
        const uint16_t *a_cols = b->l3_token_pool + p->a_offset;
        memset(p->sem_vec, 0, sizeof(p->sem_vec));

        uint32_t nfq = extract_l3_feat_items(b, q_cols, p->q_len, 0, feats, 160);
        for (uint32_t i = 0; i < nfq; ++i) {
            uint32_t f = feats[i].feat;
            if (f == 0u || (f < SOMA_MAX_COLS && b->l3_feat_df[f] > stop_char_cutoff)) continue;
            float w = l3_item_weight(b, &feats[i]);
            ri_add_ternary_signature(p->sem_vec, f, w);
        }
        uint32_t nfa = extract_l3_feat_items(b, a_cols, p->a_len, 1, feats, 160);
        for (uint32_t i = 0; i < nfa; ++i) {
            uint32_t f = feats[i].feat;
            if (f == 0u || (f < SOMA_MAX_COLS && b->l3_feat_df[f] > stop_char_cutoff)) continue;
            float w = (f < SOMA_MAX_COLS) ? l3_unigram_idf(b, (uint16_t)f) : 4.0f;
            ri_add_ternary_signature(p->sem_vec, f, 0.75f * w);
        }

        float dn2 = 0.0f;
        for (int d = 0; d < SOMA_RI_DIM; ++d) dn2 += p->sem_vec[d] * p->sem_vec[d];
        if (dn2 > 1e-6f) {
            float inv = 1.0f / sqrtf(dn2);
            for (int d = 0; d < SOMA_RI_DIM; ++d) p->sem_vec[d] *= inv;
        }

        /* Accumulate episode hypervector into each unique content token in Q and A */
        uint16_t seen_w[180];
        uint32_t seen_n = 0;
        for (int32_t i = 0; i < p->q_len && seen_n < 180; ++i) {
            uint16_t w = q_cols[i];
            if (w <= 3 || w >= SOMA_MAX_COLS || b->l3_feat_df[w] > stop_char_cutoff) continue;
            int dup = 0;
            for (uint32_t k = 0; k < seen_n; ++k) if (seen_w[k] == w) { dup = 1; break; }
            if (!dup) seen_w[seen_n++] = w;
        }
        for (int32_t i = 0; i < p->a_len && seen_n < 180; ++i) {
            uint16_t w = a_cols[i];
            if (w <= 3 || w >= SOMA_MAX_COLS || b->l3_feat_df[w] > stop_char_cutoff) continue;
            int dup = 0;
            for (uint32_t k = 0; k < seen_n; ++k) if (seen_w[k] == w) { dup = 1; break; }
            if (!dup) seen_w[seen_n++] = w;
        }
        for (uint32_t k = 0; k < seen_n; ++k) {
            float *wv = b->ri_word_vecs + ((size_t)seen_w[k] * SOMA_RI_DIM);
            for (int d = 0; d < SOMA_RI_DIM; ++d) {
                wv[d] += p->sem_vec[d];
            }
        }
    }

    for (uint32_t c = 4; c < SOMA_MAX_COLS; ++c) {
        float *vec = b->ri_word_vecs + ((size_t)c * SOMA_RI_DIM);
        float norm2 = 0.0f;
        for (int d = 0; d < SOMA_RI_DIM; ++d) norm2 += vec[d] * vec[d];
        if (norm2 > 1e-6f) {
            float inv = 1.0f / sqrtf(norm2);
            for (int d = 0; d < SOMA_RI_DIM; ++d) vec[d] *= inv;
        }
    }

    /* 2. Sleep Synaptic Pruning on Ultra-Common Stop-Features (`df > N / 12`):
     * Freeing grammatical filler postings slashes memory & prevents filler single-chars from polluting search!
     */
    uint32_t stop_df_cutoff = (b->l3_pair_count / 12) + 20;
    uint64_t freed_postings = 0;
    for (uint32_t f = 0; f < SOMA_L3_FEATS; ++f) {
        if (b->l3_postings[f].count > stop_df_cutoff) {
            freed_postings += b->l3_postings[f].count;
            free(b->l3_postings[f].pair_ids);
            b->l3_postings[f].pair_ids = NULL;
            b->l3_postings[f].count    = 0;
            b->l3_postings[f].capacity = 0;
        }
    }
    b->l3_postings_pruned += freed_postings;

    /* 3. Precompute each distilled dialogue memory's PMI-IDF lexical norm, Q-A Semantic Coherence, & 128-dim RRI Vector */
    for (uint32_t pid = 0; pid < b->l3_pair_count; ++pid) {
        SomaL3Pair *p = &b->l3_pairs[pid];
        const uint16_t *q_ptr = b->l3_token_pool + p->q_offset;
        const uint16_t *a_ptr = b->l3_token_pool + p->a_offset;
        uint32_t nf = extract_l3_feat_items(b, q_ptr, p->q_len, 0, feats, 160);

        float lex_e = 0.0f;
        for (uint32_t i = 0; i < nf; ++i) {
            float w = l3_item_weight(b, &feats[i]);
            lex_e += w * w;
        }
        p->lex_norm = sqrtf(fmaxf(1e-5f, lex_e));

        float q_only[SOMA_RI_DIM];
        float a_only[SOMA_RI_DIM];
        memset(q_only, 0, sizeof(q_only));
        memset(a_only, 0, sizeof(a_only));

        for (uint8_t i = 0; i < p->q_len; ++i) {
            uint16_t col = q_ptr[i];
            if (col <= 3 || col >= SOMA_MAX_COLS) continue;
            float w = l3_unigram_idf(b, col);
            const float *wv = b->ri_word_vecs + ((size_t)col * SOMA_RI_DIM);
            for (int d = 0; d < SOMA_RI_DIM; ++d) q_only[d] += w * wv[d];
        }
        for (uint8_t i = 0; i < p->a_len; ++i) {
            uint16_t col = a_ptr[i];
            if (col <= 3 || col >= SOMA_MAX_COLS) continue;
            float w = l3_unigram_idf(b, col);
            const float *wv = b->ri_word_vecs + ((size_t)col * SOMA_RI_DIM);
            for (int d = 0; d < SOMA_RI_DIM; ++d) a_only[d] += w * wv[d];
        }

        float qn2 = 0.0f, an2 = 0.0f;
        for (int d = 0; d < SOMA_RI_DIM; ++d) {
            qn2 += q_only[d] * q_only[d];
            an2 += a_only[d] * a_only[d];
        }
        if (qn2 > 1e-6f) {
            float inv = 1.0f / sqrtf(qn2);
            for (int d = 0; d < SOMA_RI_DIM; ++d) q_only[d] *= inv;
        }
        if (an2 > 1e-6f) {
            float inv = 1.0f / sqrtf(an2);
            for (int d = 0; d < SOMA_RI_DIM; ++d) a_only[d] *= inv;
        }

        /* Compute Q<->A cross-turn semantic coherence: suppresses non-sequitur internet replies! */
        float coh = 0.0f;
        if (qn2 > 1e-6f && an2 > 1e-6f) {
            for (int d = 0; d < SOMA_RI_DIM; ++d) coh += q_only[d] * a_only[d];
        }
        p->qa_coherence = coh;

        for (int d = 0; d < SOMA_RI_DIM; ++d) {
            p->sem_vec[d] = q_only[d] + 0.35f * a_only[d];
        }
        float sn2 = 0.0f;
        for (int d = 0; d < SOMA_RI_DIM; ++d) sn2 += p->sem_vec[d] * p->sem_vec[d];
        if (sn2 > 1e-6f) {
            float inv = 1.0f / sqrtf(sn2);
            for (int d = 0; d < SOMA_RI_DIM; ++d) p->sem_vec[d] *= inv;
        }
    }

    b->l3_distilled = 1;
    soma_rebuild_sdr_signatures(b);
    return freed_postings;
}

static inline float token_distributed_resonance(const SomaBrain *b, uint16_t u, uint16_t v);

int32_t soma_l3_respond(
    SomaBrain      *b,
    const uint16_t *q_cols,
    int32_t         q_len,
    uint16_t       *out_cols,
    int32_t         max_out,
    float          *out_score
) {
    if (!b || b->l3_pair_count == 0 || !q_cols || q_len < 2 || !out_cols) return 0;
    if (!b->l3_distilled) {
        soma_l3_sleep_distill(b);
    }
    if (out_score) *out_score = 0.0f;

    SomaL3FeatItem q_feats[160];
    uint32_t nf = extract_l3_feat_items(b, q_cols, q_len, 0, q_feats, 160);
    if (nf == 0) return 0;

    float q_feat_w[160];
    float q_lex_e = 0.0f;
    float max_qw = 0.0f;
    uint32_t q_salient_cnt = 0;
    uint32_t q_oov_cnt = 0;
    for (uint32_t i = 0; i < nf; ++i) {
        q_feat_w[i] = l3_item_weight(b, &q_feats[i]);
        q_lex_e += q_feat_w[i] * q_feat_w[i];
        if (q_feat_w[i] > max_qw) max_qw = q_feat_w[i];
        if (q_feats[i].feat >= SOMA_MAX_COLS && q_feat_w[i] >= 14.0f) {
            q_salient_cnt++;
        } else if (q_feats[i].feat == 0u && q_feat_w[i] >= 25.0f) {
            q_salient_cnt++;
            q_oov_cnt++;
        }
    }
    uint32_t own_salient_cnt = q_salient_cnt;

    /* Prefrontal Working-Memory Residual Trace:
     * Trigger ONLY on genuine elliptical follow-ups (0 own salient bigrams, or ultra-short <=8 char follow-up with <=1 salient bigram),
     * NEVER contaminating self-contained 9+ char sentences like '今天熬夜加班好困啊' that carry >=2 salient concepts! */
    int use_wm = (b->wm_len >= 2 && (own_salient_cnt == 0 || (q_len <= 8 && own_salient_cnt <= 1)));
    if (use_wm) {
        q_lex_e = 0.0f;
        max_qw  = 0.0f;
        for (uint32_t i = 0; i < nf; ++i) {
            q_feat_w[i] *= 0.42f;
            q_lex_e += q_feat_w[i] * q_feat_w[i];
            if (q_feat_w[i] > max_qw) max_qw = q_feat_w[i];
        }
        SomaL3FeatItem wm_feats[96];
        uint32_t wnf = extract_l3_feat_items(b, b->wm_cols, b->wm_len, 0, wm_feats, 96);
        for (uint32_t w = 0; w < wnf && nf < 160; ++w) {
            uint32_t wf = wm_feats[w].feat;
            if (wf < SOMA_MAX_COLS) continue;
            int dup = 0;
            for (uint32_t j = 0; j < nf; ++j) {
                if (q_feats[j].feat == wf) { dup = 1; break; }
            }
            if (dup) continue;
            float base_w = l3_item_weight(b, &wm_feats[w]);
            if (base_w < 14.0f) continue;
            float ww = 0.95f * base_w;
            q_feats[nf]  = wm_feats[w];
            q_feat_w[nf] = ww;
            q_lex_e += ww * ww;
            if (ww > max_qw) max_qw = ww;
            q_salient_cnt++;
            nf++;
        }
    }
    float q_lex_norm = sqrtf(fmaxf(1.0f, q_lex_e));

    /* Compute query's 128-dim Reflective Random-Indexing semantic vector (+ working-memory trace if elliptical) */
    float q_sem[SOMA_RI_DIM];
    memset(q_sem, 0, sizeof(q_sem));
    for (int32_t i = 0; i < q_len; ++i) {
        uint16_t c = q_cols[i];
        if (c <= 3 || c >= SOMA_MAX_COLS || b->l3_feat_df[c] == 0) continue;
        float w = l3_unigram_idf(b, c);
        const float *wv = b->ri_word_vecs + ((size_t)c * SOMA_RI_DIM);
        for (int d = 0; d < SOMA_RI_DIM; ++d) q_sem[d] += w * wv[d];
    }
    if (use_wm) {
        for (int32_t i = 0; i < b->wm_len; ++i) {
            uint16_t c = b->wm_cols[i];
            if (c <= 3 || c >= SOMA_MAX_COLS || b->l3_feat_df[c] == 0) continue;
            float w = 0.42f * l3_unigram_idf(b, c);
            const float *wv = b->ri_word_vecs + ((size_t)c * SOMA_RI_DIM);
            for (int d = 0; d < SOMA_RI_DIM; ++d) q_sem[d] += w * wv[d];
        }
    }
    float q_sn2 = 0.0f;
    for (int d = 0; d < SOMA_RI_DIM; ++d) q_sn2 += q_sem[d] * q_sem[d];
    int has_q_sem = (q_sn2 > 1e-6f);
    if (has_q_sem) {
        float inv = 1.0f / sqrtf(q_sn2);
        for (int d = 0; d < SOMA_RI_DIM; ++d) q_sem[d] *= inv;
    }

    /* Zero-syscall persistent sparse candidate accumulators + WAND/MaxScore exact branch-and-bound! */
    float    *cand_lex     = b->l3_cand_lex;
    float    *cand_peak_w  = b->l3_cand_peak_w;
    uint8_t  *cand_salient = b->l3_cand_salient;
    uint32_t *touched_pids = b->l3_touched_pids;
    uint32_t  touched_n    = 0;

    for (uint32_t i = 0; i < nf; ++i) {
        uint32_t f = q_feats[i].feat;
        if (f == 0u || q_feat_w[i] <= 0.0f) continue;
        const SomaPostingList *pl = &b->l3_postings[f];
        if (pl->count == 0) continue;
        /* When >=2 high-PMI bigrams anchor the query, skip high-df unigram lists (>750 postings) that cannot pass Salient Anchor Gate */
        if (f < SOMA_MAX_COLS && q_salient_cnt >= 2 && pl->count > 750) continue;
        float fw = q_feat_w[i];
        float w2 = fw * fw;
        int is_sal = (f >= SOMA_MAX_COLS && fw >= 12.0f) ? 1 : 0;
        for (uint32_t k = 0; k < pl->count; ++k) {
            uint32_t pid = pl->pair_ids[k];
            if (cand_lex[pid] == 0.0f) {
                touched_pids[touched_n++] = pid;
            }
            cand_lex[pid] += w2;
            if (fw > cand_peak_w[pid]) cand_peak_w[pid] = fw;
            if (is_sal && cand_salient[pid] < 250) cand_salient[pid]++;
        }
    }

    int32_t best_pid = -1;
    float best_total = 0.0f;
    float inv_q_lex  = 1.0f / q_lex_norm;

    for (uint32_t t = 0; t < touched_n; ++t) {
        uint32_t pid = touched_pids[t];
        const SomaL3Pair *p = &b->l3_pairs[pid];
        int is_online_knowledge = (p->qa_coherence > 1.15f);
        /* Cortical Refractory Period: never repeat the exact same casual chit-chat L3 reply fired in the last 4 turns
         * (exempt explicitly internalized factual knowledge pairs so repeated/paraphrased factual queries stay truthful!) */
        if (!is_online_knowledge &&
            ((int32_t)pid == b->last_l3_pids[0] || (int32_t)pid == b->last_l3_pids[1] ||
             (int32_t)pid == b->last_l3_pids[2] || (int32_t)pid == b->last_l3_pids[3])) {
            continue;
        }
        float reg_p_norm = fmaxf(p->lex_norm, 40.0f) + 8.0f;
        float lex_cos = (cand_lex[pid] * inv_q_lex) / reg_p_norm;

        int online_sdr_anchored = 0;
        if (is_online_knowledge && cand_salient[pid] >= 1) {
            const uint16_t *pq = b->l3_token_pool + p->q_offset;
            int content_hits = 0;
            float sdr_acc = 0.0f;
            for (int32_t qi = 0; qi < q_len; ++qi) {
                uint16_t qc = q_cols[qi];
                if (qc <= 3 || qc >= SOMA_MAX_COLS) continue;
                float q_idf = l3_unigram_idf(b, qc);
                if (q_idf < 2.15f) continue; /* skip grammatical stop-chars ('的','了','吗','能'...) */
                float best_tok_sim = 0.0f;
                for (uint8_t pi = 0; pi < p->q_len; ++pi) {
                    uint16_t pc = pq[pi];
                    if (qc == pc) { best_tok_sim = 1.0f; break; }
                    float rsim = token_distributed_resonance(b, qc, pc);
                    if (rsim > best_tok_sim) best_tok_sim = rsim;
                }
                if (best_tok_sim >= 0.62f) {
                    content_hits++;
                    sdr_acc += best_tok_sim;
                }
            }
            if (content_hits >= 3) {
                online_sdr_anchored = 1;
                lex_cos = fmaxf(lex_cos, 0.42f + 0.16f * fminf(5.0f, sdr_acc));
            }
        }

        /* Salient Anchor Gate + Multi-Concept Synergy */
        if (!online_sdr_anchored) {
            if (max_qw > 1.0f && cand_peak_w[pid] < 0.52f * max_qw) {
                lex_cos *= 0.25f;
            }
            if (q_oov_cnt > 0 && cand_salient[pid] <= 1) {
                lex_cos *= 0.55f;
            }
        }
        if (cand_salient[pid] >= 2) {
            lex_cos *= (1.0f + 0.24f * (float)(cand_salient[pid] - 1));
        } else if (!online_sdr_anchored && q_salient_cnt >= 2 && cand_salient[pid] == 0) {
            lex_cos *= 0.35f;
        }

        float coh_bonus = 0.16f * fmaxf(-0.15f, fminf(0.55f, p->qa_coherence));
        if (p->qa_coherence < 0.14f) {
            coh_bonus -= 0.07f;
        }
        float len_bonus = is_online_knowledge
                        ? ((p->a_len >= 9) ? 0.06f : -0.02f)
                        : ((p->a_len >= 9 && p->a_len <= 36)
                            ? 0.04f
                            : ((q_len >= 14 && p->a_len < 7) ? -0.12f : -0.02f));

        /* Exact WAND/MaxScore Upper-Bound Gate: skip 128-D float inner product when even sem_cos=1.0 cannot beat best_total! */
        float base_sc = 0.64f * lex_cos + coh_bonus + len_bonus;
        if (base_sc + 0.28f <= best_total || base_sc + 0.28f < 0.30f) {
            continue;
        }

        float sem_cos = 0.0f;
        if (has_q_sem) {
            for (int d = 0; d < SOMA_RI_DIM; ++d) {
                sem_cos += q_sem[d] * p->sem_vec[d];
            }
        }
        float total_sc = base_sc + 0.28f * fmaxf(0.0f, sem_cos);
        if (total_sc > best_total) {
            best_total = total_sc;
            best_pid = (int32_t)pid;
        }
    }

    /* Reset ONLY touched sparse entries in O(touched_n) (~1 us, zero page faults!) */
    for (uint32_t t = 0; t < touched_n; ++t) {
        uint32_t pid = touched_pids[t];
        cand_lex[pid]     = 0.0f;
        cand_peak_w[pid]  = 0.0f;
        cand_salient[pid] = 0;
    }

    /* Pure distributional RRI semantic fallback ONLY when query has 0 OOV tokens and sparse lexical hits (<12 candidates) */
    if (best_total < 0.36f && has_q_sem && q_oov_cnt == 0 && touched_n < 12) {
        for (uint32_t pid = 0; pid < b->l3_pair_count; ++pid) {
            const SomaL3Pair *p = &b->l3_pairs[pid];
            if (p->qa_coherence < 0.18f) continue;
            float sem_cos = 0.0f;
            for (int d = 0; d < SOMA_RI_DIM; ++d) sem_cos += q_sem[d] * p->sem_vec[d];
            float sc = 0.72f * sem_cos;
            if (sc > best_total && sem_cos >= 0.74f) {
                best_total = sc;
                best_pid = (int32_t)pid;
            }
        }
    }

    /* Update Prefrontal Working-Memory Trace ONLY when current turn introduces a full new topic */
    if (!use_wm && own_salient_cnt >= 1) {
        int32_t wm_n = (q_len < 32) ? q_len : 32;
        memcpy(b->wm_cols, q_cols, (size_t)wm_n * sizeof(uint16_t));
        b->wm_len = (uint8_t)wm_n;
    }

    if (best_pid < 0 || best_total < 0.30f) {
        return 0;
    }

    const SomaL3Pair *win = &b->l3_pairs[best_pid];
    int32_t copy_n = (win->a_len < max_out) ? win->a_len : max_out;
    memcpy(out_cols, b->l3_token_pool + win->a_offset, (size_t)copy_n * sizeof(uint16_t));
    if (out_score) *out_score = best_total;
    b->last_gen_mode   = SOMA_GEN_L3_CORTEX;
    b->last_l2_unit_id = best_pid;
    b->last_l3_pids[b->last_l3_cursor & 3u] = best_pid;
    b->last_l3_cursor++;
    return copy_n;
}

int32_t soma_l3_nearest_words(
    const SomaBrain *b,
    uint16_t         query_col,
    uint16_t        *out_cols,
    float           *out_sims,
    int32_t          top_k
) {
    if (!b || query_col <= 3 || query_col >= SOMA_MAX_COLS || top_k <= 0) return 0;
    const float *qv = b->ri_word_vecs + ((size_t)query_col * SOMA_RI_DIM);
    float qn = 0.0f;
    for (int d = 0; d < SOMA_RI_DIM; ++d) qn += qv[d] * qv[d];
    if (qn < 1e-6f) return 0;

    uint32_t stop_char_cutoff = (b->l3_pair_count / 12) + 20;
    int32_t found = 0;
    for (uint32_t c = 4; c < SOMA_MAX_COLS; ++c) {
        /* Require df >= 18 so rare proper-name characters ('狸','狐','漳') don't pollute pure semantic clusters */
        if (c == query_col || b->l3_feat_df[c] < 18 || b->l3_feat_df[c] > stop_char_cutoff) continue;
        const float *cv = b->ri_word_vecs + ((size_t)c * SOMA_RI_DIM);
        float dot = 0.0f;
        for (int d = 0; d < SOMA_RI_DIM; ++d) dot += qv[d] * cv[d];
        if (dot <= 0.15f) continue;

        int32_t pos = found;
        if (found < top_k) found++;
        else if (dot <= out_sims[top_k - 1]) continue;
        else pos = top_k - 1;

        while (pos > 0 && dot > out_sims[pos - 1]) {
            out_sims[pos] = out_sims[pos - 1];
            out_cols[pos] = out_cols[pos - 1];
            pos--;
        }
        out_sims[pos] = dot;
        out_cols[pos] = (uint16_t)c;
    }
    return found;
}

uint32_t soma_l3_get_pair_count(const SomaBrain *b)      { return b ? b->l3_pair_count : 0; }
uint64_t soma_l3_get_pruned_postings(const SomaBrain *b) { return b ? b->l3_postings_pruned : 0; }

/* =========================================================================
 * METABOLIC DECAY, REM CONSOLIDATION & PERSISTENCE
 * ========================================================================= */

uint64_t soma_metabolic_decay(SomaBrain *b, float hours) {
    if (!b || hours <= 0.0f) return 0;
    uint64_t pruned_now = 0;

    for (uint32_t nid = 0; nid < SOMA_TOTAL_NEURONS; ++nid) {
        SomaNeuron *n = &b->neurons[nid];
        if (n->count == 0) continue;

        for (uint32_t s = 0; s < n->count; ) {
            float armor = n->synapses[s].armor;
            float char_tau = b->tau0_hours * expf(b->beta_armor * armor);
            float decay_factor = expf(-hours / fmaxf(0.1f, char_tau));
            n->synapses[s].weight *= decay_factor;

            if (n->synapses[s].weight < b->prune_threshold) {
                uint32_t tgt = n->synapses[s].target;
                b->neurons[tgt].in_armor_sum = fmaxf(0.0f, b->neurons[tgt].in_armor_sum - armor);
                n->synapses[s] = n->synapses[--n->count];
                b->total_synapses--;
                b->synapses_pruned++;
                pruned_now++;
                continue;
            }
            ++s;
        }
        if (n->count == 0 && n->synapses != NULL) {
            free(n->synapses);
            n->synapses = NULL;
            n->capacity = 0;
            if (n->in_armor_sum < 0.01f) {
                n->fire_count = 0;
            }
        }
    }

    uint32_t ep_write = 0;
    for (uint32_t e = 0; e < b->episode_count; ++e) {
        if (b->episodes[e].pacemaker_rate > 0.0f) {
            b->episodes[e].weight = fmaxf(b->episodes[e].weight, 1.8f);
            b->episodes[e].armor  = fmaxf(b->episodes[e].armor, 0.88f);
            b->episodes[ep_write++] = b->episodes[e];
            continue;
        }
        float char_tau = b->tau0_hours * expf(b->beta_armor * b->episodes[e].armor);
        float df = expf(-hours / fmaxf(0.1f, char_tau));
        b->episodes[e].weight  *= df;
        b->episodes[e].tension *= df;
        if (b->episodes[e].tension < 0.15f) {
            b->episodes[e].pending_mouth = 0;
        }
        if (b->episodes[e].weight >= b->prune_threshold) {
            b->episodes[ep_write++] = b->episodes[e];
        }
    }
    b->episode_count = ep_write;

    /* Recompute L2 sensory column document frequency over surviving episodes (prevents multi-month habituation drift!) */
    memset(b->col_doc_freq, 0, SOMA_MAX_COLS * sizeof(uint32_t));
    for (uint32_t e = 0; e < b->episode_count; ++e) {
        const SomaEpisode *ep = &b->episodes[e];
        for (uint8_t i = 0; i < ep->len; ++i) {
            uint16_t c = ep->tokens[i];
            int dup = 0;
            for (uint8_t k = 0; k < i; ++k) {
                if (ep->tokens[k] == c) { dup = 1; break; }
            }
            if (!dup && c < SOMA_MAX_COLS) {
                b->col_doc_freq[c]++;
            }
        }
    }

    for (uint32_t c = 0; c < b->concept_count; ++c) {
        if (!b->concepts[c].active) continue;
        float char_tau = b->tau0_hours * expf(b->beta_armor * b->concepts[c].armor);
        b->concepts[c].weight *= expf(-hours / fmaxf(0.1f, char_tau));
        if (b->concepts[c].weight < b->prune_threshold) b->concepts[c].active = 0;
    }

    for (uint32_t s = 0; s < b->schema_count; ++s) {
        if (!b->schemas[s].active) continue;
        float char_tau = b->tau0_hours * expf(b->beta_armor * b->schemas[s].armor);
        b->schemas[s].weight *= expf(-hours / fmaxf(0.1f, char_tau));
        if (b->schemas[s].weight < b->prune_threshold) b->schemas[s].active = 0;
    }

    for (uint32_t ce = 0; ce < b->causal_count; ++ce) {
        if (!b->causal_edges[ce].active) continue;
        float char_tau = b->tau0_hours * expf(b->beta_armor * b->causal_edges[ce].armor);
        b->causal_edges[ce].weight *= expf(-hours / fmaxf(0.1f, char_tau));
        if (b->causal_edges[ce].weight < b->prune_threshold) b->causal_edges[ce].active = 0;
    }

    return pruned_now;
}

uint64_t soma_rem_sleep_cycle(SomaBrain *b, int32_t dream_rollouts, int32_t rollout_len) {
    if (!b || dream_rollouts <= 0 || rollout_len <= 0) return 0;

    for (uint32_t i = 0; i < b->episode_count; ++i) {
        if (b->episodes[i].armor >= 0.30f) {
            b->episodes[i].armor  = fminf(0.98f, b->episodes[i].armor + 0.12f * (0.98f - b->episodes[i].armor));
            b->episodes[i].weight = fmaxf(b->episodes[i].weight, 1.80f);
        }
    }
    /* Prune weak 2-member accidental L2A concepts (< 0.50 armor) that never consolidated across >=3 examples */
    for (uint32_t c = 0; c < b->concept_count; ++c) {
        if (b->concepts[c].active && b->concepts[c].member_count <= 2 && b->concepts[c].armor < 0.50f) {
            b->concepts[c].active = 0;
        }
    }
    for (uint32_t c = 0; c < b->concept_count; ++c) {
        if (b->concepts[c].active && b->concepts[c].armor >= 0.25f) {
            b->concepts[c].armor  = fminf(0.98f, b->concepts[c].armor + 0.15f);
            b->concepts[c].weight = fmaxf(b->concepts[c].weight, 1.85f);
        }
    }
    for (uint32_t s = 0; s < b->schema_count; ++s) {
        if (b->schemas[s].active && b->schemas[s].armor >= 0.25f) {
            b->schemas[s].armor  = fminf(0.98f, b->schemas[s].armor + 0.15f);
            b->schemas[s].weight = fmaxf(b->schemas[s].weight, 1.85f);
        }
    }
    for (uint32_t ce = 0; ce < b->causal_count; ++ce) {
        if (b->causal_edges[ce].active && b->causal_edges[ce].armor >= 0.25f) {
            b->causal_edges[ce].armor  = fminf(0.98f, b->causal_edges[ce].armor + 0.14f);
            b->causal_edges[ce].weight = fmaxf(b->causal_edges[ce].weight, 1.85f);
        }
    }

    uint32_t *anchors = (uint32_t *)malloc(SOMA_TOTAL_NEURONS * sizeof(uint32_t));
    if (!anchors) return 0;
    uint32_t anchor_count = 0;
    for (uint32_t i = 0; i < SOMA_TOTAL_NEURONS; ++i) {
        if (b->neurons[i].count > 0 && b->neurons[i].fire_count > 0) {
            anchors[anchor_count++] = i;
        }
    }
    if (anchor_count == 0) {
        free(anchors);
        return 0;
    }

    uint64_t consolidated_links = 0;

    /* Sharp-Wave Ripple Full-Episode Replay: replay entire armored episodes end-to-end
     * so 40+ token core convictions consolidate evenly along their full length without mid-sentence decay!
     */
    for (uint32_t e = 0; e < b->episode_count; ++e) {
        if (b->episodes[e].armor < 0.25f || b->episodes[e].len < 2) continue;
        uint16_t seq_with_eos[SOMA_MAX_SEQ_TOKENS + 1];
        uint8_t elen = b->episodes[e].len;
        memcpy(seq_with_eos, b->episodes[e].tokens, elen * sizeof(uint16_t));
        seq_with_eos[elen] = EOS_TOKEN_ID;
        soma_learn_sequence_ex(
            b,
            seq_with_eos,
            elen + 1,
            0.65f,
            b->episodes[e].tension,
            b->episodes[e].pacemaker_rate
        );
        consolidated_links += elen;
    }
    for (int32_t r = 0; r < dream_rollouts; ++r) {
        soma_reset_context(b);
        uint32_t seed_nid = anchors[(uint32_t)(r * 2654435761u) % anchor_count];
        b->active_neurons[0] = seed_nid;
        b->active_count = 1;

        for (int32_t step = 0; step < rollout_len; ++step) {
            int32_t next_col = compute_dendritic_predictions(b);
            if (next_col < 0) break;

            uint32_t base = make_neuron_id((uint16_t)next_col, 0);
            uint32_t win_nid = base;
            float best_p = 0.0f;
            for (uint32_t c = 0; c < SOMA_CELLS_PER_COL; ++c) {
                if (b->pred_pot[base + c] > best_p) {
                    best_p = b->pred_pot[base + c];
                    win_nid = base + c;
                }
            }
            if (best_p < b->match_threshold) break;

            uint32_t prev_nid = b->active_neurons[0];
            SomaNeuron *src = &b->neurons[prev_nid];
            for (uint32_t s = 0; s < src->count; ++s) {
                if (src->synapses[s].target == win_nid) {
                    float old_a = src->synapses[s].armor;
                    float ds = 0.08f * (0.98f - old_a);
                    src->synapses[s].armor += ds;
                    b->neurons[win_nid].in_armor_sum += ds;
                    consolidated_links++;
                    break;
                }
            }

            push_active_into_traces(b);
            b->active_neurons[0] = win_nid;
            b->active_count = 1;
        }
    }

    soma_reset_context(b);
    free(anchors);
    soma_rebuild_sdr_signatures(b);
    return consolidated_links;
}

/* =========================================================================
 * PHASE 4 & 5: AUTONOMOUS CIRCADIAN SLEEP EVOLUTION & EPISTEMIC CURIOSITY
 * ========================================================================= */

void soma_mark_episodes_distilled(SomaBrain *b) {
    if (!b) return;
    for (uint32_t e = 0; e < b->episode_count; ++e) {
        b->episodes[e].distilled_to_l3 = 1;
    }
}

int32_t soma_record_curiosity_blindspot(
    SomaBrain      *b,
    const uint16_t *topic_cols,
    int32_t         topic_len,
    float           initial_voltage
) {
    if (!b || !topic_cols || topic_len < 2) return -1;
    if (topic_len > 32) topic_len = 32;

    for (uint32_t i = 0; i < b->curiosity_count; ++i) {
        SomaCuriosityGap *g = &b->curiosity_gaps[i];
        if (!g->active) continue;
        if (g->kind == SOMA_CURIOSITY_BLINDSPOT && tokens_equal(g->topic_a, g->len_a, topic_cols, topic_len)) {
            if (!g->resolved && initial_voltage > g->voltage) {
                g->voltage = fminf(1.45f, initial_voltage);
            }
            return (int32_t)i;
        }
    }
    if (b->curiosity_count >= SOMA_MAX_CURIOSITY) return -1;

    uint32_t idx = b->curiosity_count++;
    SomaCuriosityGap *g = &b->curiosity_gaps[idx];
    memset(g, 0, sizeof(SomaCuriosityGap));
    g->active  = 1;
    g->resolved = 0;
    g->kind    = SOMA_CURIOSITY_BLINDSPOT;
    g->len_a   = (uint8_t)topic_len;
    memcpy(g->topic_a, topic_cols, (size_t)topic_len * sizeof(uint16_t));
    g->voltage = fminf(1.45f, fmaxf(0.15f, initial_voltage));
    return (int32_t)idx;
}

static int has_dream_pair(
    const SomaBrain *b,
    const uint16_t  *a, int len_a,
    const uint16_t  *b_tok, int len_b
) {
    for (uint32_t i = 0; i < b->curiosity_count; ++i) {
        const SomaCuriosityGap *g = &b->curiosity_gaps[i];
        if (!g->active || g->kind != SOMA_CURIOSITY_DREAM) continue;
        if ((tokens_equal(g->topic_a, g->len_a, a, len_a) && tokens_equal(g->topic_b, g->len_b, b_tok, len_b)) ||
            (tokens_equal(g->topic_a, g->len_a, b_tok, len_b) && tokens_equal(g->topic_b, g->len_b, a, len_a))) {
            return 1;
        }
    }
    return 0;
}

int32_t soma_circadian_sleep_evolve(
    SomaBrain *b,
    float      decay_hours,
    uint64_t  *out_pruned_synapses,
    uint64_t  *out_rem_links,
    uint32_t  *out_l3_merged,
    uint32_t  *out_curiosity_born
) {
    if (!b) return -1;

    /* 1. Stage N1/N2: Metabolic Apoptosis — physically free() low-armor daytime noise synapses */
    uint64_t pruned = (decay_hours > 0.0f) ? soma_metabolic_decay(b, decay_hours) : 0;

    /* 2. Stage N3: Hippocampal-to-Neocortical Reverse Distillation (L1/L2 daytime learnings -> L3 128d cortex!) */
    uint32_t l3_merged = 0;
    if (b->arrow_col != 0) {
        for (uint32_t e = 0; e < b->episode_count; ++e) {
            SomaEpisode *ep = &b->episodes[e];
            if (ep->distilled_to_l3 || ep->armor < 0.28f || ep->len < 5) continue;
            int arrow_pos = -1;
            for (int k = 1; k < (int)ep->len - 1; ++k) {
                if (ep->tokens[k] == b->arrow_col) {
                    arrow_pos = k;
                    break;
                }
            }
            if (arrow_pos >= 2 && ((int)ep->len - arrow_pos - 1) >= 2) {
                int32_t pid = soma_l3_ingest_pair(
                    b,
                    ep->tokens,
                    arrow_pos,
                    ep->tokens + arrow_pos + 1,
                    (int32_t)ep->len - arrow_pos - 1
                );
                if (pid >= 0) {
                    ep->distilled_to_l3 = 1;
                    l3_merged++;
                }
            }
        }
    }
    if (l3_merged > 0) {
        soma_l3_sleep_distill(b);
        b->episodes_reverse_distilled += l3_merged;
    }

    /* 3. Stage REM-A: Sharp-Wave Ripple Replay & Armor Consolidation */
    uint64_t rem_links = soma_rem_sleep_cycle(b, 48, 20);

    /* 4. Stage REM-B: Amplify Unresolved Blindspots & Synthesize Cross-Concept Dream Curiosity */
    uint32_t unresolved_cnt = 0;
    for (uint32_t i = 0; i < b->curiosity_count; ++i) {
        SomaCuriosityGap *g = &b->curiosity_gaps[i];
        if (g->active && !g->resolved) {
            g->voltage = fminf(1.42f, g->voltage + 0.42f);
            unresolved_cnt++;
        }
    }

    uint32_t born = 0;
    if (unresolved_cnt == 0 && b->curiosity_count < SOMA_MAX_CURIOSITY) {
        /* First prioritize interdisciplinary synthesis across 4+ char frontier tech concepts ('室温超导 x 类脑脉冲芯片', '脑机接口 x 具身智能') */
        const SomaSpan *picked_a = NULL;
        const SomaSpan *picked_b = NULL;
        uint32_t rot = b->circadian_cycles;

        for (uint32_t ci = 0; ci < b->concept_count && !picked_a; ++ci) {
            const SomaConcept *con = &b->concepts[ci];
            if (!con->active || con->member_count < 3) continue;
            int long_cnt = 0;
            for (uint8_t m = 0; m < con->member_count; ++m) {
                if (con->members[m].len >= 4) long_cnt++;
            }
            if (long_cnt < 3) continue;
            for (uint8_t step_a = 0; step_a < con->member_count && !picked_a; ++step_a) {
                uint8_t ma = (uint8_t)((step_a + rot) % con->member_count);
                if (con->members[ma].len < 4) continue;
                for (uint8_t step_b = 1; step_b < con->member_count; ++step_b) {
                    uint8_t mb = (uint8_t)((ma + step_b) % con->member_count);
                    if (con->members[mb].len < 4) continue;
                    const SomaSpan *sa = &con->members[ma];
                    const SomaSpan *sb = &con->members[mb];
                    if (!has_dream_pair(b, sa->tokens, sa->len, sb->tokens, sb->len)) {
                        picked_a = sa;
                        picked_b = sb;
                        break;
                    }
                }
            }
        }

        if (picked_a && picked_b) {
            SomaCuriosityGap *g = &b->curiosity_gaps[b->curiosity_count++];
            memset(g, 0, sizeof(SomaCuriosityGap));
            g->active   = 1;
            g->resolved = 0;
            g->kind     = SOMA_CURIOSITY_DREAM;
            g->len_a    = (picked_a->len <= 32) ? picked_a->len : 32;
            g->len_b    = (picked_b->len <= 24) ? picked_b->len : 24;
            memcpy(g->topic_a, picked_a->tokens, g->len_a * sizeof(uint16_t));
            memcpy(g->topic_b, picked_b->tokens, g->len_b * sizeof(uint16_t));
            g->voltage  = 1.12f;
            born = 1;
        }
    }

    b->circadian_cycles++;
    if (out_pruned_synapses) *out_pruned_synapses = pruned;
    if (out_rem_links)       *out_rem_links       = rem_links;
    if (out_l3_merged)       *out_l3_merged       = l3_merged;
    if (out_curiosity_born)  *out_curiosity_born  = born;
    return 0;
}

int32_t soma_curiosity_tick(
    SomaBrain *b,
    float      dt_sec,
    float      inhibitory_current,
    uint8_t   *out_kind,
    uint16_t  *out_a,
    int32_t   *out_len_a,
    uint16_t  *out_b,
    int32_t   *out_len_b
) {
    if (!b || !out_kind || !out_a || !out_len_a || !out_b || !out_len_b) return SOMA_PULSE_SILENT;
    *out_kind  = 0;
    *out_len_a = 0;
    *out_len_b = 0;

    if (b->awaiting_owner_turn || b->awaiting_curiosity_idx >= 0) {
        return SOMA_PULSE_SILENT;
    }

    int best_idx = -1;
    float best_v = 0.0f;
    for (uint32_t i = 0; i < b->curiosity_count; ++i) {
        SomaCuriosityGap *g = &b->curiosity_gaps[i];
        if (!g->active || g->resolved) continue;
        if (dt_sec > 0.0f && g->voltage > 0.1f) {
            g->voltage = fminf(1.45f, g->voltage + 0.0005f * dt_sec);
        }
        if (g->voltage > best_v) {
            best_v = g->voltage;
            best_idx = (int)i;
        }
    }

    const float theta = 0.92f;
    if (best_idx < 0 || best_v < theta) {
        return SOMA_PULSE_SILENT;
    }

    SomaCuriosityGap *win = &b->curiosity_gaps[best_idx];
    *out_kind  = win->kind;
    *out_len_a = win->len_a;
    *out_len_b = win->len_b;
    memcpy(out_a, win->topic_a, win->len_a * sizeof(uint16_t));
    if (win->len_b > 0) {
        memcpy(out_b, win->topic_b, win->len_b * sizeof(uint16_t));
    }

    if (best_v < theta + inhibitory_current) {
        return SOMA_PULSE_INHIBITED;
    }

    b->awaiting_curiosity_idx = best_idx;
    b->awaiting_owner_turn    = 1;
    return SOMA_PULSE_SPIKED;
}

int32_t soma_resolve_curiosity(
    SomaBrain      *b,
    const uint16_t *answer_cols,
    int32_t         answer_len,
    int             abort_only,
    uint8_t        *out_kind,
    uint16_t       *out_a,
    int32_t        *out_len_a,
    uint16_t       *out_b,
    int32_t        *out_len_b
) {
    if (!b || b->awaiting_curiosity_idx < 0 || (uint32_t)b->awaiting_curiosity_idx >= b->curiosity_count) {
        return 0;
    }
    SomaCuriosityGap *g = &b->curiosity_gaps[b->awaiting_curiosity_idx];
    if (out_kind)  *out_kind  = g->kind;
    if (out_a && out_len_a) {
        memcpy(out_a, g->topic_a, g->len_a * sizeof(uint16_t));
        *out_len_a = g->len_a;
    }
    if (out_b && out_len_b) {
        if (g->len_b > 0) memcpy(out_b, g->topic_b, g->len_b * sizeof(uint16_t));
        *out_len_b = g->len_b;
    }

    b->awaiting_curiosity_idx = -1;
    b->awaiting_owner_turn    = 0;

    if (abort_only || !answer_cols || answer_len < 2) {
        if (g->kind == SOMA_CURIOSITY_DREAM) {
            /* Human social grace: if owner ignores a random dream brainstorm, retire it permanently (never re-nag!) */
            g->resolved = 1;
            g->voltage  = 0.0f;
        } else {
            /* Objective blindspot: silence daytime nagging; night Wikipedia self-study will quietly resolve it */
            g->voltage = 0.0f;
        }
        return 0;
    }

    g->resolved = 1;
    g->voltage  = 0.0f;

    /* Bind owner's natural answer directly into L1/L2 episodic synapses AND L3 semantic cortex! */
    uint16_t q_buf[64];
    int32_t q_len = 0;
    memcpy(q_buf, g->topic_a, g->len_a * sizeof(uint16_t));
    q_len = g->len_a;
    if (g->kind == SOMA_CURIOSITY_DREAM && g->len_b > 0 && q_len + g->len_b < 60) {
        memcpy(q_buf + q_len, g->topic_b, g->len_b * sizeof(uint16_t));
        q_len += g->len_b;
    }

    if (b->arrow_col != 0 && q_len + 1 + answer_len + 1 <= SOMA_MAX_SEQ_TOKENS) {
        uint16_t full_seq[SOMA_MAX_SEQ_TOKENS + 1];
        int32_t pos = 0;
        memcpy(full_seq + pos, q_buf, (size_t)q_len * sizeof(uint16_t));
        pos += q_len;
        full_seq[pos++] = b->arrow_col;
        int32_t cap_a = (answer_len < (SOMA_MAX_SEQ_TOKENS - pos - 1)) ? answer_len : (SOMA_MAX_SEQ_TOKENS - pos - 1);
        memcpy(full_seq + pos, answer_cols, (size_t)cap_a * sizeof(uint16_t));
        pos += cap_a;
        full_seq[pos++] = EOS_TOKEN_ID;
        soma_learn_sequence_ex(b, full_seq, pos, 2.4f, 0.0f, 0.0f);
    }

    if (b->l3_pair_count > 0 && soma_l3_ingest_pair(b, q_buf, q_len, answer_cols, answer_len) >= 0) {
        soma_l3_sleep_distill(b);
        b->episodes_reverse_distilled++;
    }

    b->persona.curiosity_dopamine = clamp01(b->persona.curiosity_dopamine + 0.16f);
    b->persona.bond_trust         = clamp01(b->persona.bond_trust + 0.10f);
    return 1;
}

int32_t soma_resolve_gap_by_id(
    SomaBrain      *b,
    uint32_t        gap_idx,
    const uint16_t *answer_cols,
    int32_t         answer_len
) {
    if (!b || gap_idx >= b->curiosity_count) return 0;
    SomaCuriosityGap *g = &b->curiosity_gaps[gap_idx];
    if (!g->active || g->resolved) return 0;
    if (!answer_cols || answer_len <= 0) {
        g->resolved = 1;
        g->active   = 0;
        g->voltage  = 0.0f;
        if (b->awaiting_curiosity_idx == (int32_t)gap_idx) {
            b->awaiting_curiosity_idx = -1;
            b->awaiting_owner_turn    = 0;
        }
        return 1;
    }
    if (answer_len < 2) return 0;

    g->resolved = 1;
    g->voltage  = 0.0f;
    if (b->awaiting_curiosity_idx == (int32_t)gap_idx) {
        b->awaiting_curiosity_idx = -1;
        b->awaiting_owner_turn    = 0;
    }

    uint16_t q_buf[64];
    memcpy(q_buf, g->topic_a, g->len_a * sizeof(uint16_t));
    int32_t q_len = g->len_a;

    if (b->arrow_col != 0 && q_len + 1 + answer_len + 1 <= SOMA_MAX_SEQ_TOKENS) {
        uint16_t full_seq[SOMA_MAX_SEQ_TOKENS + 1];
        int32_t pos = 0;
        memcpy(full_seq + pos, q_buf, (size_t)q_len * sizeof(uint16_t));
        pos += q_len;
        full_seq[pos++] = b->arrow_col;
        int32_t cap_a = (answer_len < (SOMA_MAX_SEQ_TOKENS - pos - 1)) ? answer_len : (SOMA_MAX_SEQ_TOKENS - pos - 1);
        memcpy(full_seq + pos, answer_cols, (size_t)cap_a * sizeof(uint16_t));
        pos += cap_a;
        full_seq[pos++] = EOS_TOKEN_ID;
        soma_learn_sequence_ex(b, full_seq, pos, 2.3f, 0.0f, 0.0f);
    }
    if (b->l3_pair_count > 0 && soma_l3_ingest_pair(b, q_buf, q_len, answer_cols, answer_len) >= 0) {
        soma_l3_sleep_distill(b);
        b->episodes_reverse_distilled++;
    }
    b->persona.curiosity_dopamine = clamp01(b->persona.curiosity_dopamine + 0.12f);
    return 1;
}

int32_t soma_is_awaiting_curiosity(const SomaBrain *b) {
    return (b && b->awaiting_curiosity_idx >= 0) ? 1 : 0;
}

uint32_t soma_get_curiosity_count(const SomaBrain *b) {
    return b ? b->curiosity_count : 0;
}

int32_t soma_get_curiosity_item(
    const SomaBrain *b,
    uint32_t         idx,
    uint8_t         *out_resolved,
    uint8_t         *out_kind,
    float           *out_voltage,
    uint16_t        *out_a,
    uint8_t         *out_len_a,
    uint16_t        *out_b,
    uint8_t         *out_len_b
) {
    if (!b || idx >= b->curiosity_count || !b->curiosity_gaps[idx].active) return 0;
    const SomaCuriosityGap *g = &b->curiosity_gaps[idx];
    if (out_resolved) *out_resolved = g->resolved;
    if (out_kind)     *out_kind     = g->kind;
    if (out_voltage)  *out_voltage  = g->voltage;
    if (out_a && out_len_a) {
        memcpy(out_a, g->topic_a, g->len_a * sizeof(uint16_t));
        *out_len_a = g->len_a;
    }
    if (out_b && out_len_b) {
        if (g->len_b > 0) memcpy(out_b, g->topic_b, g->len_b * sizeof(uint16_t));
        *out_len_b = g->len_b;
    }
    return 1;
}

uint32_t soma_get_circadian_cycles(const SomaBrain *b) {
    return b ? b->circadian_cycles : 0;
}

uint32_t soma_get_reverse_distilled_count(const SomaBrain *b) {
    return b ? b->episodes_reverse_distilled : 0;
}

int soma_save(const SomaBrain *b, const char *filepath) {
    if (!b || !filepath) return -1;
    FILE *fp = fopen(filepath, "wb");
    if (!fp) return -1;

    const uint32_t magic = 0x534F4D3F; /* "SOM?" (v5.0 Multi-Hop Causal & Compositional Cortex) */
    fwrite(&magic, sizeof(uint32_t), 1, fp);
    fwrite(&b->total_steps, sizeof(uint64_t), 1, fp);
    fwrite(&b->synapses_born, sizeof(uint64_t), 1, fp);
    fwrite(&b->synapses_pruned, sizeof(uint64_t), 1, fp);
    fwrite(&b->arrow_col, sizeof(uint16_t), 1, fp);
    fwrite(b->col_doc_freq, sizeof(uint32_t), SOMA_MAX_COLS, fp);

    uint32_t active_n = 0;
    for (uint32_t i = 0; i < SOMA_TOTAL_NEURONS; ++i) {
        if (b->neurons[i].count > 0 || b->neurons[i].fire_count > 0) active_n++;
    }
    fwrite(&active_n, sizeof(uint32_t), 1, fp);

    for (uint32_t i = 0; i < SOMA_TOTAL_NEURONS; ++i) {
        const SomaNeuron *n = &b->neurons[i];
        if (n->count == 0 && n->fire_count == 0) continue;
        fwrite(&i, sizeof(uint32_t), 1, fp);
        fwrite(&n->fire_count, sizeof(uint32_t), 1, fp);
        fwrite(&n->in_armor_sum, sizeof(float), 1, fp);
        fwrite(&n->count, sizeof(uint32_t), 1, fp);
        if (n->count > 0) {
            fwrite(n->synapses, sizeof(SomaSynapse), n->count, fp);
        }
    }

    fwrite(&b->episode_count, sizeof(uint32_t), 1, fp);
    if (b->episode_count > 0) fwrite(b->episodes, sizeof(SomaEpisode), b->episode_count, fp);
    fwrite(&b->concept_count, sizeof(uint32_t), 1, fp);
    if (b->concept_count > 0) fwrite(b->concepts, sizeof(SomaConcept), b->concept_count, fp);
    fwrite(&b->schema_count, sizeof(uint32_t), 1, fp);
    if (b->schema_count > 0) fwrite(b->schemas, sizeof(SomaSchema), b->schema_count, fp);
    fwrite(&b->principle_count, sizeof(uint32_t), 1, fp);
    if (b->principle_count > 0) fwrite(b->principles, sizeof(SomaPrinciple), b->principle_count, fp);
    fwrite(&b->autofact_count, sizeof(uint32_t), 1, fp);
    if (b->autofact_count > 0) fwrite(b->autofacts, sizeof(SomaAutoFact), b->autofact_count, fp);
    fwrite(&b->curiosity_count, sizeof(uint32_t), 1, fp);
    if (b->curiosity_count > 0) fwrite(b->curiosity_gaps, sizeof(SomaCuriosityGap), b->curiosity_count, fp);
    fwrite(&b->awaiting_curiosity_idx, sizeof(int32_t), 1, fp);
    fwrite(&b->circadian_cycles, sizeof(uint32_t), 1, fp);
    fwrite(&b->episodes_reverse_distilled, sizeof(uint32_t), 1, fp);
    fwrite(&b->persona, sizeof(SomaPersonaState), 1, fp);

    /* Persist Layer 3 distilled conversational cortex & 64-dim RI semantic vectors */
    fwrite(&b->l3_pair_count, sizeof(uint32_t), 1, fp);
    fwrite(&b->l3_pool_used, sizeof(uint32_t), 1, fp);
    fwrite(&b->l3_postings_pruned, sizeof(uint64_t), 1, fp);
    fwrite(&b->l3_distilled, sizeof(uint8_t), 1, fp);
    if (b->l3_pair_count > 0) {
        fwrite(b->ri_word_vecs, sizeof(float), (size_t)SOMA_MAX_COLS * SOMA_RI_DIM, fp);
        fwrite(b->l3_feat_keys, sizeof(uint32_t), SOMA_L3_FEATS, fp);
        fwrite(b->l3_feat_df, sizeof(uint32_t), SOMA_L3_FEATS, fp);
        fwrite(b->l3_pairs, sizeof(SomaL3Pair), b->l3_pair_count, fp);
        fwrite(b->l3_token_pool, sizeof(uint16_t), b->l3_pool_used, fp);
    }

    /* Phase 6: Persist Cortical Multi-Hop Causal Edges */
    fwrite(&b->causal_count, sizeof(uint32_t), 1, fp);
    if (b->causal_count > 0) {
        fwrite(b->causal_edges, sizeof(SomaCausalEdge), b->causal_count, fp);
    }

    /* v12.0 Optional Trailer: Persist Theory-of-Mind (ToM) Peer Partition & Belief States */
    if (b->peer_count > 0 || b->tom_object_count > 0) {
        const uint32_t tom_magic = 0x544F4D31u; /* "TOM1" */
        fwrite(&tom_magic, sizeof(uint32_t), 1, fp);
        fwrite(&b->peer_count, sizeof(uint32_t), 1, fp);
        if (b->peer_count > 0) {
            fwrite(b->peers, sizeof(SomaPeerMind), b->peer_count, fp);
        }
        fwrite(&b->tom_object_count, sizeof(uint32_t), 1, fp);
        if (b->tom_object_count > 0) {
            fwrite(b->tom_objects, sizeof(SomaTomObject), b->tom_object_count, fp);
        }
    }

    /* v13.0 Optional Trailer: Persist Cortical Mentor Bridge & Internalization Telemetry */
    if (b->mentor_consults > 0 || b->mentor_lessons_internalized > 0 ||
        b->mentor_hallucinations_rejected > 0 || b->mentor_autonomous_hits > 0) {
        const uint32_t mnt_magic = 0x4D4E5431u; /* "MNT1" */
        fwrite(&mnt_magic, sizeof(uint32_t), 1, fp);
        fwrite(&b->mentor_consults, sizeof(uint32_t), 1, fp);
        fwrite(&b->mentor_lessons_internalized, sizeof(uint32_t), 1, fp);
        fwrite(&b->mentor_hallucinations_rejected, sizeof(uint32_t), 1, fp);
        fwrite(&b->mentor_autonomous_hits, sizeof(uint32_t), 1, fp);
    }

    /* v14.0 Optional Trailer: Persist Native Valence Field, Thalamic Router & Relational Slot Schemas */
    if (b->valence_seeded || b->thalamic_count > 0 || b->rel_schema_count > 0) {
        const uint32_t v14_magic = 0x56313453u; /* "V14S" */
        fwrite(&v14_magic, sizeof(uint32_t), 1, fp);
        fwrite(&b->valence_seeded, sizeof(uint8_t), 1, fp);
        fwrite(b->col_valence, sizeof(float), SOMA_MAX_COLS, fp);
        fwrite(b->col_is_negator, sizeof(uint8_t), SOMA_MAX_COLS, fp);
        fwrite(&b->thalamic_count, sizeof(uint32_t), 1, fp);
        if (b->thalamic_count > 0) {
            fwrite(b->thalamic_protos, sizeof(SomaThalamicProto), b->thalamic_count, fp);
        }
        fwrite(&b->rel_schema_count, sizeof(uint32_t), 1, fp);
        if (b->rel_schema_count > 0) {
            fwrite(b->rel_schemas, sizeof(SomaRelSchema), b->rel_schema_count, fp);
        }
    }

    fclose(fp);
    return 0;
}

int soma_load(SomaBrain *b, const char *filepath) {
    if (!b || !filepath) return -1;
    FILE *fp = fopen(filepath, "rb");
    if (!fp) return -1;

#define SOMA_FREAD(ptr, sz, cnt) \
    do { \
        if (fread((ptr), (sz), (size_t)(cnt), fp) != (size_t)(cnt)) { \
            fclose(fp); \
            return -1; \
        } \
    } while (0)

    uint32_t magic = 0;
    if (fread(&magic, sizeof(uint32_t), 1, fp) != 1 || (magic != 0x534F4D3E && magic != 0x534F4D3F)) {
        fclose(fp);
        return -1;
    }

    soma_reset_context(b);
    for (uint32_t i = 0; i < SOMA_TOTAL_NEURONS; ++i) {
        free(b->neurons[i].synapses);
        memset(&b->neurons[i], 0, sizeof(SomaNeuron));
    }
    b->total_synapses = 0;

    SOMA_FREAD(&b->total_steps, sizeof(uint64_t), 1);
    SOMA_FREAD(&b->synapses_born, sizeof(uint64_t), 1);
    SOMA_FREAD(&b->synapses_pruned, sizeof(uint64_t), 1);
    SOMA_FREAD(&b->arrow_col, sizeof(uint16_t), 1);
    SOMA_FREAD(b->col_doc_freq, sizeof(uint32_t), SOMA_MAX_COLS);

    uint32_t active_n = 0;
    SOMA_FREAD(&active_n, sizeof(uint32_t), 1);

    for (uint32_t k = 0; k < active_n; ++k) {
        uint32_t nid = 0, fcount = 0, scount = 0;
        float armor_sum = 0.0f;
        SOMA_FREAD(&nid, sizeof(uint32_t), 1);
        SOMA_FREAD(&fcount, sizeof(uint32_t), 1);
        SOMA_FREAD(&armor_sum, sizeof(float), 1);
        SOMA_FREAD(&scount, sizeof(uint32_t), 1);
        if (nid >= SOMA_TOTAL_NEURONS) break;

        SomaNeuron *n = &b->neurons[nid];
        n->fire_count   = fcount;
        n->in_armor_sum = armor_sum;
        n->count        = scount;
        n->capacity     = scount;
        if (scount > 0) {
            n->synapses = (SomaSynapse *)malloc(scount * sizeof(SomaSynapse));
            if (!n->synapses) { fclose(fp); return -1; }
            SOMA_FREAD(n->synapses, sizeof(SomaSynapse), scount);
            b->total_synapses += scount;
        }
    }

    SOMA_FREAD(&b->episode_count, sizeof(uint32_t), 1);
    if (b->episode_count > SOMA_MAX_EPISODES) b->episode_count = SOMA_MAX_EPISODES;
    if (b->episode_count > 0) SOMA_FREAD(b->episodes, sizeof(SomaEpisode), b->episode_count);

    SOMA_FREAD(&b->concept_count, sizeof(uint32_t), 1);
    if (b->concept_count > SOMA_MAX_CONCEPTS) b->concept_count = SOMA_MAX_CONCEPTS;
    if (b->concept_count > 0) SOMA_FREAD(b->concepts, sizeof(SomaConcept), b->concept_count);

    SOMA_FREAD(&b->schema_count, sizeof(uint32_t), 1);
    if (b->schema_count > SOMA_MAX_SCHEMAS) b->schema_count = SOMA_MAX_SCHEMAS;
    if (b->schema_count > 0) SOMA_FREAD(b->schemas, sizeof(SomaSchema), b->schema_count);

    SOMA_FREAD(&b->principle_count, sizeof(uint32_t), 1);
    if (b->principle_count > SOMA_MAX_PRINCIPLES) b->principle_count = SOMA_MAX_PRINCIPLES;
    if (b->principle_count > 0) SOMA_FREAD(b->principles, sizeof(SomaPrinciple), b->principle_count);
    SOMA_FREAD(&b->autofact_count, sizeof(uint32_t), 1);
    if (b->autofact_count > SOMA_MAX_AUTOFACTS) b->autofact_count = SOMA_MAX_AUTOFACTS;
    if (b->autofact_count > 0) SOMA_FREAD(b->autofacts, sizeof(SomaAutoFact), b->autofact_count);
    SOMA_FREAD(&b->curiosity_count, sizeof(uint32_t), 1);
    if (b->curiosity_count > SOMA_MAX_CURIOSITY) b->curiosity_count = SOMA_MAX_CURIOSITY;
    if (b->curiosity_count > 0) SOMA_FREAD(b->curiosity_gaps, sizeof(SomaCuriosityGap), b->curiosity_count);
    SOMA_FREAD(&b->awaiting_curiosity_idx, sizeof(int32_t), 1);
    if (b->awaiting_curiosity_idx >= (int32_t)b->curiosity_count) b->awaiting_curiosity_idx = -1;
    SOMA_FREAD(&b->circadian_cycles, sizeof(uint32_t), 1);
    SOMA_FREAD(&b->episodes_reverse_distilled, sizeof(uint32_t), 1);
    SOMA_FREAD(&b->persona, sizeof(SomaPersonaState), 1);

    /* Clear & reload Layer 3 */
    for (uint32_t f = 0; f < SOMA_L3_FEATS; ++f) {
        free(b->l3_postings[f].pair_ids);
        b->l3_postings[f].pair_ids = NULL;
        b->l3_postings[f].count    = 0;
        b->l3_postings[f].capacity = 0;
    }
    memset(b->l3_feat_keys, 0, SOMA_L3_FEATS * sizeof(uint32_t));
    memset(b->l3_feat_df, 0, SOMA_L3_FEATS * sizeof(uint32_t));
    SOMA_FREAD(&b->l3_pair_count, sizeof(uint32_t), 1);
    SOMA_FREAD(&b->l3_pool_used, sizeof(uint32_t), 1);
    SOMA_FREAD(&b->l3_postings_pruned, sizeof(uint64_t), 1);
    SOMA_FREAD(&b->l3_distilled, sizeof(uint8_t), 1);
    if (b->l3_pair_count > SOMA_L3_MAX_PAIRS) b->l3_pair_count = 0;
    if (b->l3_pool_used > SOMA_L3_POOL_CAP) b->l3_pool_used = 0;
    if (b->l3_pair_count > 0) {
        SOMA_FREAD(b->ri_word_vecs, sizeof(float), (size_t)SOMA_MAX_COLS * SOMA_RI_DIM);
        SOMA_FREAD(b->l3_feat_keys, sizeof(uint32_t), SOMA_L3_FEATS);
        SOMA_FREAD(b->l3_feat_df, sizeof(uint32_t), SOMA_L3_FEATS);
        SOMA_FREAD(b->l3_pairs, sizeof(SomaL3Pair), b->l3_pair_count);
        SOMA_FREAD(b->l3_token_pool, sizeof(uint16_t), b->l3_pool_used);

        /* Rebuild active non-stop inverted postings in ~15 ms */
        uint32_t stop_df_cutoff = (b->l3_pair_count / 12) + 20;
        SomaL3FeatItem feats[160];
        for (uint32_t pid = 0; pid < b->l3_pair_count; ++pid) {
            const SomaL3Pair *p = &b->l3_pairs[pid];
            uint32_t nf = extract_l3_feat_items(b, b->l3_token_pool + p->q_offset, p->q_len, 0, feats, 160);
            for (uint32_t i = 0; i < nf; ++i) {
                if (feats[i].feat != 0u && b->l3_feat_df[feats[i].feat] <= stop_df_cutoff) {
                    append_posting(&b->l3_postings[feats[i].feat], pid);
                }
            }
        }
    }

    b->causal_count = 0;
    memset(b->causal_edges, 0, sizeof(b->causal_edges));
    b->peer_count = 0;
    memset(b->peers, 0, sizeof(b->peers));
    b->tom_object_count = 0;
    memset(b->tom_objects, 0, sizeof(b->tom_objects));
    b->mentor_consults = 0;
    b->mentor_lessons_internalized = 0;
    b->mentor_hallucinations_rejected = 0;
    b->mentor_autonomous_hits = 0;
    b->valence_seeded = 0;
    memset(b->col_valence, 0, sizeof(b->col_valence));
    memset(b->col_is_negator, 0, sizeof(b->col_is_negator));
    b->thalamic_count = 0;
    memset(b->thalamic_protos, 0, sizeof(b->thalamic_protos));
    b->rel_schema_count = 0;
    memset(b->rel_schemas, 0, sizeof(b->rel_schemas));
    if (magic == 0x534F4D3F) {
        uint32_t cc = 0;
        if (fread(&cc, sizeof(uint32_t), 1, fp) == 1) {
            if (cc > SOMA_MAX_CAUSAL_EDGES) cc = SOMA_MAX_CAUSAL_EDGES;
            b->causal_count = cc;
            if (cc > 0) {
                SOMA_FREAD(b->causal_edges, sizeof(SomaCausalEdge), cc);
            }
        }
        uint32_t trl_magic = 0;
        while (fread(&trl_magic, sizeof(uint32_t), 1, fp) == 1) {
            if (trl_magic == 0x544F4D31u) { /* "TOM1" */
                uint32_t pc = 0, oc = 0;
                SOMA_FREAD(&pc, sizeof(uint32_t), 1);
                if (pc > SOMA_MAX_PEERS) pc = SOMA_MAX_PEERS;
                b->peer_count = pc;
                if (pc > 0) {
                    SOMA_FREAD(b->peers, sizeof(SomaPeerMind), pc);
                }
                SOMA_FREAD(&oc, sizeof(uint32_t), 1);
                if (oc > SOMA_MAX_TOM_OBJECTS) oc = SOMA_MAX_TOM_OBJECTS;
                b->tom_object_count = oc;
                if (oc > 0) {
                    SOMA_FREAD(b->tom_objects, sizeof(SomaTomObject), oc);
                }
            } else if (trl_magic == 0x4D4E5431u) { /* "MNT1" */
                SOMA_FREAD(&b->mentor_consults, sizeof(uint32_t), 1);
                SOMA_FREAD(&b->mentor_lessons_internalized, sizeof(uint32_t), 1);
                SOMA_FREAD(&b->mentor_hallucinations_rejected, sizeof(uint32_t), 1);
                SOMA_FREAD(&b->mentor_autonomous_hits, sizeof(uint32_t), 1);
            } else if (trl_magic == 0x56313453u) { /* "V14S" */
                uint32_t tc = 0, rc_s = 0;
                SOMA_FREAD(&b->valence_seeded, sizeof(uint8_t), 1);
                SOMA_FREAD(b->col_valence, sizeof(float), SOMA_MAX_COLS);
                SOMA_FREAD(b->col_is_negator, sizeof(uint8_t), SOMA_MAX_COLS);
                SOMA_FREAD(&tc, sizeof(uint32_t), 1);
                if (tc > SOMA_MAX_THALAMIC_PROTOS) tc = SOMA_MAX_THALAMIC_PROTOS;
                b->thalamic_count = tc;
                if (tc > 0) {
                    SOMA_FREAD(b->thalamic_protos, sizeof(SomaThalamicProto), tc);
                }
                SOMA_FREAD(&rc_s, sizeof(uint32_t), 1);
                if (rc_s > SOMA_MAX_REL_SCHEMAS) rc_s = SOMA_MAX_REL_SCHEMAS;
                b->rel_schema_count = rc_s;
                if (rc_s > 0) {
                    SOMA_FREAD(b->rel_schemas, sizeof(SomaRelSchema), rc_s);
                }
            } else {
                break;
            }
        }
    }

#undef SOMA_FREAD
    fclose(fp);
    b->max_col_used = 4;
    for (uint32_t c = 4; c < SOMA_MAX_COLS; ++c) {
        if (b->col_doc_freq[c] > 0 || b->l3_feat_df[c] > 0) b->max_col_used = (uint16_t)c;
    }
    soma_rebuild_sdr_signatures(b);
    return 0;
}

uint64_t soma_get_synapse_count(const SomaBrain *b)        { return b ? b->total_synapses : 0; }
uint64_t soma_get_born_count(const SomaBrain *b)           { return b ? b->synapses_born : 0; }
uint64_t soma_get_pruned_count(const SomaBrain *b)         { return b ? b->synapses_pruned : 0; }
float    soma_get_last_surprise(const SomaBrain *b)        { return b ? b->last_surprise : 0.0f; }
uint32_t soma_get_concept_count(const SomaBrain *b)        { return b ? b->concept_count : 0; }
uint32_t soma_get_schema_count(const SomaBrain *b)         { return b ? b->schema_count : 0; }

uint64_t soma_get_active_neuron_count(const SomaBrain *b) {
    if (!b) return 0;
    uint64_t cnt = 0;
    for (uint32_t i = 0; i < SOMA_TOTAL_NEURONS; ++i) {
        if (b->neurons[i].count > 0 || b->neurons[i].fire_count > 0) cnt++;
    }
    return cnt;
}

uint32_t soma_get_concept_member_count(const SomaBrain *b, uint32_t concept_idx) {
    if (!b || concept_idx >= b->concept_count || !b->concepts[concept_idx].active) return 0;
    return b->concepts[concept_idx].member_count;
}

uint32_t soma_get_concept_member(
    const SomaBrain *b,
    uint32_t         concept_idx,
    uint32_t         member_idx,
    uint16_t        *out_tokens,
    float           *out_armor
) {
    if (!b || concept_idx >= b->concept_count || !b->concepts[concept_idx].active) return 0;
    const SomaConcept *c = &b->concepts[concept_idx];
    if (member_idx >= c->member_count) return 0;
    uint8_t len = c->members[member_idx].len;
    memcpy(out_tokens, c->members[member_idx].tokens, len * sizeof(uint16_t));
    if (out_armor) *out_armor = c->armor;
    return len;
}

int soma_get_schema_info(
    const SomaBrain *b,
    uint32_t         schema_idx,
    uint16_t        *out_prefix,
    uint8_t         *out_prefix_len,
    uint16_t        *out_bridge,
    uint8_t         *out_bridge_len,
    uint16_t        *out_suffix,
    uint8_t         *out_suffix_len,
    float           *out_armor,
    uint32_t        *out_hits
) {
    if (!b || schema_idx >= b->schema_count || !b->schemas[schema_idx].active) return 0;
    const SomaSchema *sc = &b->schemas[schema_idx];
    memcpy(out_prefix, sc->prefix, sc->prefix_len * sizeof(uint16_t));
    *out_prefix_len = sc->prefix_len;
    memcpy(out_bridge, sc->bridge, sc->bridge_len * sizeof(uint16_t));
    *out_bridge_len = sc->bridge_len;
    if (sc->suffix_len > 0) {
        memcpy(out_suffix, sc->suffix, sc->suffix_len * sizeof(uint16_t));
    }
    *out_suffix_len = sc->suffix_len;
    *out_armor = sc->armor;
    *out_hits  = sc->hit_count;
    return 1;
}

/* =========================================================================
 * PHASE 6 & 7 (v6.0): 64-BIT CORTICAL SDRs, MULTI-HOP SYNONYM CAUSAL CORTEX,
 * SYSTEM-2 THALAMOCORTICAL DELIBERATION, COGNITIVE DISSONANCE & RPE
 * ========================================================================= */

static int span_contains_subspan(
    const uint16_t *hay, int hay_len,
    const uint16_t *needle, int needle_len
) {
    if (needle_len < 1 || hay_len < needle_len) return -1;
    for (int i = 0; i <= hay_len - needle_len; ++i) {
        if (tokens_equal(hay + i, needle_len, needle, needle_len)) return i;
    }
    return -1;
}

void soma_rebuild_sdr_signatures(SomaBrain *b) {
    if (!b || !b->col_sdr || !b->ri_word_vecs || !b->sdr_word_vecs) return;

    /* Ensure max_col_used encompasses all tokens in L2 episodes, L2A concepts, and causal world-model edges */
    for (uint32_t e = 0; e < b->episode_count; ++e) {
        const SomaEpisode *ep = &b->episodes[e];
        for (uint8_t i = 0; i < ep->len; ++i) {
            uint16_t c = ep->tokens[i];
            if (c < SOMA_MAX_COLS && c > b->max_col_used) b->max_col_used = c;
        }
    }
    for (uint32_t ci = 0; ci < b->concept_count; ++ci) {
        const SomaConcept *con = &b->concepts[ci];
        if (!con->active) continue;
        for (uint8_t m = 0; m < con->member_count; ++m) {
            for (uint8_t k = 0; k < con->members[m].len; ++k) {
                uint16_t c = con->members[m].tokens[k];
                if (c < SOMA_MAX_COLS && c > b->max_col_used) b->max_col_used = c;
            }
        }
    }
    for (uint32_t ce_i = 0; ce_i < b->causal_count; ++ce_i) {
        const SomaCausalEdge *ce = &b->causal_edges[ce_i];
        if (!ce->active) continue;
        for (uint8_t i = 0; i < ce->cause_len; ++i) {
            if (ce->cause_cols[i] < SOMA_MAX_COLS && ce->cause_cols[i] > b->max_col_used) b->max_col_used = ce->cause_cols[i];
        }
        for (uint8_t i = 0; i < ce->effect_len; ++i) {
            if (ce->effect_cols[i] < SOMA_MAX_COLS && ce->effect_cols[i] > b->max_col_used) b->max_col_used = ce->effect_cols[i];
        }
    }

    uint32_t col_bound = (b->max_col_used + 1u < SOMA_MAX_COLS) ? (uint32_t)(b->max_col_used + 1u) : SOMA_MAX_COLS;
    int is_fresh = (b->l3_pair_count == 0);

    /* Idempotent manifold initialization: copy pristine L3 mother-tongue vectors into plastic sdr_word_vecs!
     * Guarantees zero cumulative drift across arbitrary REM sleep / online plasticity cycles while keeping ri_word_vecs pure! */
    if (is_fresh) {
        memset(b->sdr_word_vecs, 0, (size_t)col_bound * SOMA_RI_DIM * sizeof(float));
    } else {
        memcpy(b->sdr_word_vecs, b->ri_word_vecs, (size_t)col_bound * SOMA_RI_DIM * sizeof(float));
    }

    if (b->episode_count > 0 || b->concept_count > 0) {
        for (uint32_t e = 0; e < b->episode_count; ++e) {
            const SomaEpisode *ep = &b->episodes[e];
            if (ep->len < 2) continue;
            if (!is_fresh && ep->armor < 0.18f) continue;
            int has_arrow = (b->arrow_col > 3) && span_contains_col(ep->tokens, ep->len, b->arrow_col);
            float ep_gain = is_fresh ? 1.0f : ((!has_arrow && ep->len <= 28) ? 0.74f : 0.28f);
            float ep_vec[SOMA_RI_DIM];
            memset(ep_vec, 0, sizeof(ep_vec));
            for (uint8_t i = 0; i < ep->len; ++i) {
                uint16_t c = ep->tokens[i];
                if (c <= 3 || c >= col_bound) continue;
                ri_add_ternary_signature(ep_vec, (uint32_t)c, column_specificity(b, c));
            }
            if (!is_fresh) {
                float en2 = 0.0f;
                for (int d = 0; d < SOMA_RI_DIM; ++d) en2 += ep_vec[d] * ep_vec[d];
                if (en2 > 1e-6f) {
                    float einv = ep_gain / sqrtf(en2);
                    for (int d = 0; d < SOMA_RI_DIM; ++d) ep_vec[d] *= einv;
                }
            }
            for (uint8_t i = 0; i < ep->len; ++i) {
                uint16_t c = ep->tokens[i];
                if (c <= 3 || c >= col_bound) continue;
                float *wv = b->sdr_word_vecs + ((size_t)c * SOMA_RI_DIM);
                for (int d = 0; d < SOMA_RI_DIM; ++d) wv[d] += ep_vec[d];
            }
        }

        /* Bind unsupervised L2A concept siblings into shared distributional subspace */
        float c_gain = is_fresh ? 2.5f : 0.56f;
        for (uint32_t ci = 0; ci < b->concept_count; ++ci) {
            const SomaConcept *con = &b->concepts[ci];
            if (!con->active || con->member_count < 2) continue;
            float c_vec[SOMA_RI_DIM];
            memset(c_vec, 0, sizeof(c_vec));
            ri_add_ternary_signature(c_vec, 900000u + ci, c_gain);
            if (!is_fresh) {
                float cn2 = 0.0f;
                for (int d = 0; d < SOMA_RI_DIM; ++d) cn2 += c_vec[d] * c_vec[d];
                if (cn2 > 1e-6f) {
                    float cinv = c_gain / sqrtf(cn2);
                    for (int d = 0; d < SOMA_RI_DIM; ++d) c_vec[d] *= cinv;
                }
            }
            for (uint8_t m = 0; m < con->member_count; ++m) {
                for (uint8_t k = 0; k < con->members[m].len; ++k) {
                    uint16_t col = con->members[m].tokens[k];
                    if (col > 3 && col < col_bound) {
                        float *wv = b->sdr_word_vecs + ((size_t)col * SOMA_RI_DIM);
                        for (int d = 0; d < SOMA_RI_DIM; ++d) wv[d] += c_vec[d];
                    }
                }
            }
        }

        for (uint32_t c = 4; c < col_bound; ++c) {
            float *wv = b->sdr_word_vecs + ((size_t)c * SOMA_RI_DIM);
            float n2 = 0.0f;
            for (int d = 0; d < SOMA_RI_DIM; ++d) n2 += wv[d] * wv[d];
            if (n2 > 1e-6f) {
                float inv = 1.0f / sqrtf(n2);
                for (int d = 0; d < SOMA_RI_DIM; ++d) wv[d] *= inv;
            }
        }
    }

    /* Compute lateral-inhibition global mean vector across active columns [4..col_bound) to remove anisotropic drift! */
    memset(b->ri_mean_vec, 0, sizeof(b->ri_mean_vec));
    uint32_t active_vocab = 0;
    for (uint32_t c = 4; c < col_bound; ++c) {
        const float *wv = b->sdr_word_vecs + ((size_t)c * SOMA_RI_DIM);
        float e16 = 0.0f;
        for (int d = 0; d < 16; ++d) e16 += fabsf(wv[d]);
        if (e16 < 1e-6f) continue;
        for (int d = 0; d < SOMA_RI_DIM; ++d) b->ri_mean_vec[d] += wv[d];
        active_vocab++;
    }
    if (active_vocab > 0) {
        float inv_v = 1.0f / (float)active_vocab;
        for (int d = 0; d < SOMA_RI_DIM; ++d) b->ri_mean_vec[d] *= inv_v;
    }

    /* Project every centered 128-D RRI vector onto 64 orthogonal 16-tap Rademacher hyperplanes -> Max-Entropy 64-bit SDR! */
    for (uint32_t c = 0; c < 4; ++c) b->col_sdr[c] = 0ULL;
    for (uint32_t c = 4; c < col_bound; ++c) {
        const float *wv = b->sdr_word_vecs + ((size_t)c * SOMA_RI_DIM);
        float energy = 0.0f;
        for (int d = 0; d < 16; ++d) energy += fabsf(wv[d]);
        if (energy < 1e-6f) { b->col_sdr[c] = 0ULL; continue; }

        uint64_t sig = 0ULL;
        uint32_t seed = 0x9E3779B9u;
        for (int bit = 0; bit < 64; ++bit) {
            float proj = 0.0f;
            for (int t = 0; t < 16; ++t) {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                /* Orthogonal block-strided tap: all 16 taps in a bit hit 16 distinct blocks of R^128 (uniform 8x full coverage!) */
                uint32_t dim = (uint32_t)((t * 8 + ((bit + (int)(seed & 7u)) & 7)) & 127);
                float centered = wv[dim] - b->ri_mean_vec[dim];
                proj += (seed & 0x100u) ? centered : -centered;
            }
            if (proj >= 0.0f) sig |= (1ULL << bit);
        }
        b->col_sdr[c] = (sig == 0ULL) ? 1ULL : sig;
    }
}

float soma_get_sdr_bit_entropy(const SomaBrain *b) {
    if (!b || !b->col_sdr) return 0.0f;
    uint32_t col_bound = (b->max_col_used + 1u < SOMA_MAX_COLS) ? (uint32_t)(b->max_col_used + 1u) : SOMA_MAX_COLS;
    uint32_t ones[64];
    memset(ones, 0, sizeof(ones));
    uint32_t n = 0;
    for (uint32_t c = 4; c < col_bound; ++c) {
        uint64_t s = b->col_sdr[c];
        if (s == 0ULL) continue;
        n++;
        for (int bit = 0; bit < 64; ++bit) {
            if (s & (1ULL << bit)) ones[bit]++;
        }
    }
    if (n == 0) return 0.0f;
    double h_sum = 0.0;
    for (int bit = 0; bit < 64; ++bit) {
        double p = (double)ones[bit] / (double)n;
        if (p > 1e-9 && p < 1.0 - 1e-9) {
            h_sum += -p * log2(p) - (1.0 - p) * log2(1.0 - p);
        }
    }
    return (float)(h_sum / 64.0);
}

/* Microsecond token-to-token distributed SDR + 128-D RRI semantic similarity */
static inline float token_distributed_resonance(const SomaBrain *b, uint16_t u, uint16_t v) {
    if (u <= 3 || v <= 3 || u >= SOMA_MAX_COLS || v >= SOMA_MAX_COLS) return 0.0f;
    if (u == v) return 1.0f;

    /* Guard against matching ultra-high-frequency grammatical stop-characters via RRI */
    if (b->l3_pair_count > 200) {
        uint32_t stop_cut = (b->l3_pair_count / 12) + 30;
        if (b->l3_feat_df[u] > stop_cut || b->l3_feat_df[v] > stop_cut) return 0.0f;
    }

    uint64_t su = b->col_sdr[u];
    uint64_t sv = b->col_sdr[v];
    if (su == 0ULL || sv == 0ULL) return 0.0f;

    /* 1-cycle hardware popcount SimHash pre-filter */
    int same_bits = __builtin_popcountll(~(su ^ sv));
    if (same_bits < 35) return 0.0f;

    const float *wu = b->sdr_word_vecs + ((size_t)u * SOMA_RI_DIM);
    const float *wv = b->sdr_word_vecs + ((size_t)v * SOMA_RI_DIM);
    float dot = 0.0f;
    for (int d = 0; d < SOMA_RI_DIM; ++d) dot += wu[d] * wv[d];
    if (dot < 0.44f) return 0.0f;
    return fminf(0.90f, 0.25f + 0.85f * dot);
}

/* Pooled 128-D RRI cosine coherence between two multi-token spans (measures cross-domain semantic plausibility!) */
static float span_pooled_rri_cosine(
    const SomaBrain *b,
    const uint16_t  *a_cols, int a_len,
    const uint16_t  *b_cols, int b_len
) {
    float va[SOMA_RI_DIM];
    float vb[SOMA_RI_DIM];
    memset(va, 0, sizeof(va));
    memset(vb, 0, sizeof(vb));
    for (int i = 0; i < a_len; ++i) {
        uint16_t c = a_cols[i];
        if (c <= 3 || c >= SOMA_MAX_COLS || b->col_sdr[c] == 0ULL) continue;
        float w = (b->l3_pair_count > 100) ? l3_unigram_idf(b, c) : column_specificity(b, c);
        const float *wv = b->sdr_word_vecs + ((size_t)c * SOMA_RI_DIM);
        for (int d = 0; d < SOMA_RI_DIM; ++d) va[d] += w * (wv[d] - b->ri_mean_vec[d]);
    }
    for (int j = 0; j < b_len; ++j) {
        uint16_t c = b_cols[j];
        if (c <= 3 || c >= SOMA_MAX_COLS || b->col_sdr[c] == 0ULL) continue;
        float w = (b->l3_pair_count > 100) ? l3_unigram_idf(b, c) : column_specificity(b, c);
        const float *wv = b->sdr_word_vecs + ((size_t)c * SOMA_RI_DIM);
        for (int d = 0; d < SOMA_RI_DIM; ++d) vb[d] += w * (wv[d] - b->ri_mean_vec[d]);
    }
    float na = 0.0f, nb = 0.0f, dot = 0.0f;
    for (int d = 0; d < SOMA_RI_DIM; ++d) {
        na  += va[d] * va[d];
        nb  += vb[d] * vb[d];
        dot += va[d] * vb[d];
    }
    if (na < 1e-6f || nb < 1e-6f) return 0.0f;
    return dot / sqrtf(na * nb);
}

/* Distributed SDR + Habituation-Weighted Causal Node Resonance (bridges synonyms like '头晕发沉' <-> '脑袋晕乎乎'!) */
static float causal_node_resonance(
    const SomaBrain *b,
    const uint16_t  *a_cols, int a_len,
    const uint16_t  *p_cols, int p_len,
    int              query_contains_node_mode
) {
    if (a_len < 1 || p_len < 1) return 0.0f;
    if (p_len >= 2 && span_contains_subspan(a_cols, a_len, p_cols, p_len) >= 0) {
        return 1.0f;
    }
    if (!query_contains_node_mode && a_len >= 2 && span_contains_subspan(p_cols, p_len, a_cols, a_len) >= 0) {
        return 0.94f;
    }

    float e_a = 0.0f, e_p = 0.0f, e_shared_p = 0.0f, e_shared_a = 0.0f;
    float soft_matched = 0.0f;
    int exact_matched = 0;

    for (int i = 0; i < a_len; ++i) {
        if (a_cols[i] <= 3) continue;
        float ga = (b->l3_pair_count > 100) ? l3_unigram_idf(b, a_cols[i]) : column_specificity(b, a_cols[i]);
        e_a += ga * ga;
        float best_a = 0.0f;
        for (int j = 0; j < p_len; ++j) {
            float sim = token_distributed_resonance(b, a_cols[i], p_cols[j]);
            if (sim > best_a) best_a = sim;
        }
        e_shared_a += (ga * ga) * (best_a * best_a);
    }

    for (int j = 0; j < p_len; ++j) {
        if (p_cols[j] <= 3) continue;
        float gp = (b->l3_pair_count > 100) ? l3_unigram_idf(b, p_cols[j]) : column_specificity(b, p_cols[j]);
        e_p += gp * gp;
        float best_p = 0.0f;
        for (int i = 0; i < a_len; ++i) {
            if (a_cols[i] == p_cols[j]) {
                best_p = 1.0f;
                exact_matched++;
                break;
            }
            float sim = token_distributed_resonance(b, p_cols[j], a_cols[i]);
            if (sim > best_p) best_p = sim;
        }
        e_shared_p += (gp * gp) * (best_p * best_p);
        if (best_p >= 0.52f) soft_matched += best_p;
    }

    if (e_p <= 0.01f || e_a <= 0.01f) return 0.0f;
    if (soft_matched < 1.55f && !(p_len == 1 && exact_matched == 1)) return 0.0f;

    /* Count shared non-stop content bigrams (e.g. '空调', '手机', '肩膀') to bridge colloquial event paraphrases */
    int shared_content_bigrams = 0;
    uint32_t bg_stop_cut = (b->l3_pair_count > 200) ? ((b->l3_pair_count / 10) + 40) : 999999u;
    for (int j = 0; j + 1 < p_len; ++j) {
        uint16_t p1 = p_cols[j], p2 = p_cols[j + 1];
        if (p1 <= 3 || p2 <= 3 || p1 >= SOMA_MAX_COLS || p2 >= SOMA_MAX_COLS) continue;
        if (b->l3_feat_df[p1] > bg_stop_cut && b->l3_feat_df[p2] > bg_stop_cut) continue;
        if (span_has_bigram(a_cols, a_len, p1, p2)) {
            shared_content_bigrams++;
        }
    }

    float cov_p = e_shared_p / e_p;
    float cov_a = e_shared_a / e_a;

    if (shared_content_bigrams >= 1 && (exact_matched >= 3 || soft_matched >= 2.25f)) {
        float bg_boost = fminf(0.32f, 0.22f * (float)shared_content_bigrams);
        cov_p = fminf(1.0f, cov_p + bg_boost);
        cov_a = fminf(1.0f, cov_a + bg_boost);
    }

    /* Blend pooled 128-D RRI manifold similarity ONLY when soft token alignment is already anchored (>= 1.55) */
    float rri_cos = span_pooled_rri_cosine(b, a_cols, a_len, p_cols, p_len);
    if (rri_cos > 0.45f && soft_matched >= 1.55f) {
        cov_p = fminf(1.0f, cov_p + 0.16f * rri_cos);
        cov_a = fminf(1.0f, cov_a + 0.16f * rri_cos);
    }

    if (query_contains_node_mode) {
        return (cov_p >= 0.60f) ? cov_p : 0.0f;
    }
    float hi = fmaxf(cov_p, cov_a);
    float lo = fminf(cov_p, cov_a);
    return (hi >= 0.60f && lo >= 0.30f) ? (0.7f * hi + 0.3f * lo) : 0.0f;
}

float soma_span_sdr_similarity(
    const SomaBrain *b,
    const uint16_t  *a_cols,
    int32_t          a_len,
    const uint16_t  *b_cols,
    int32_t          b_len
) {
    if (!b || !a_cols || !b_cols || a_len < 1 || b_len < 1) return 0.0f;
    float node_res = causal_node_resonance(b, a_cols, a_len, b_cols, b_len, 0);
    float pool_cos = fmaxf(0.0f, span_pooled_rri_cosine(b, a_cols, a_len, b_cols, b_len));
    return fmaxf(node_res, 0.82f * pool_cos);
}

int32_t soma_add_causal_edge(
    SomaBrain      *b,
    const uint16_t *cause_cols,
    int32_t         cause_len,
    const uint16_t *effect_cols,
    int32_t         effect_len,
    float           dopamine
) {
    if (!b || !cause_cols || !effect_cols || cause_len < 1 || effect_len < 1) return -1;
    if (cause_len > 28)  cause_len  = 28;
    if (effect_len > 32) effect_len = 32;
    if (tokens_equal(cause_cols, cause_len, effect_cols, effect_len)) return -1;

    int free_slot = -1;
    for (uint32_t i = 0; i < b->causal_count; ++i) {
        SomaCausalEdge *ce = &b->causal_edges[i];
        if (!ce->active) {
            if (free_slot < 0) free_slot = (int)i;
            continue;
        }
        if (tokens_equal(ce->cause_cols, ce->cause_len, cause_cols, cause_len) &&
            tokens_equal(ce->effect_cols, ce->effect_len, effect_cols, effect_len)) {
            ce->weight = fminf(MAX_WEIGHT, ce->weight + 0.45f * dopamine);
            ce->armor  = fminf(0.98f, ce->armor + 0.16f * dopamine);
            ce->fire_count++;
            return (int32_t)i;
        }
    }

    int slot = free_slot;
    if (slot < 0) {
        if (b->causal_count < SOMA_MAX_CAUSAL_EDGES) {
            slot = (int)(b->causal_count++);
        } else {
            /* Metaplastic competitive eviction: replace weakest low-armor transient edge (< 0.48) */
            float min_a = 999.0f;
            int   min_i = -1;
            for (uint32_t i = 0; i < b->causal_count; ++i) {
                if (b->causal_edges[i].armor < min_a) {
                    min_a = b->causal_edges[i].armor;
                    min_i = (int)i;
                }
            }
            float new_armor = clamp01(0.38f * dopamine);
            if (min_i >= 0 && min_a < 0.48f && new_armor >= min_a - 0.05f) {
                slot = min_i;
            } else {
                return -1;
            }
        }
    }
    SomaCausalEdge *ce = &b->causal_edges[slot];
    memset(ce, 0, sizeof(SomaCausalEdge));
    ce->active     = 1;
    ce->cause_len  = (uint8_t)cause_len;
    ce->effect_len = (uint8_t)effect_len;
    memcpy(ce->cause_cols, cause_cols, (size_t)cause_len * sizeof(uint16_t));
    memcpy(ce->effect_cols, effect_cols, (size_t)effect_len * sizeof(uint16_t));
    ce->weight     = fminf(MAX_WEIGHT, 1.35f * fmaxf(0.2f, dopamine));
    ce->armor      = clamp01(0.38f * dopamine);
    ce->fire_count = 1;
    b->last_causal_path[0] = (uint32_t)slot;
    b->last_causal_hops    = 1;
    return (int32_t)slot;
}

typedef struct {
    uint32_t path[SOMA_MAX_CAUSAL_HOPS];
    int32_t  len;
    float    score;
} CausalSearchBest;

static void dfs_causal_chain(
    const SomaBrain  *b,
    uint32_t          cur_edge,
    float             hop0_res,
    const uint16_t   *target_cols,
    int32_t           target_len,
    int32_t           max_hops,
    uint32_t         *cur_path,
    int32_t           depth,
    float             acc_score,
    CausalSearchBest *best
) {
    const SomaCausalEdge *ce = &b->causal_edges[cur_edge];
    float hop0_anchor = hop0_res * hop0_res;
    if (target_len > 0) {
        float tgt_res = causal_node_resonance(
            b, target_cols, target_len, ce->effect_cols, ce->effect_len, 0
        );
        if (tgt_res < 0.55f) {
            tgt_res = causal_node_resonance(
                b, ce->effect_cols, ce->effect_len, target_cols, target_len, 1
            );
        }
        if (tgt_res >= 0.50f) {
            float cand_sc = (0.35f * hop0_anchor + 0.65f * (acc_score / (float)depth)) * (0.30f + 0.70f * tgt_res)
                          + 0.05f * (float)depth;
            if (cand_sc > best->score) {
                best->score = cand_sc;
                best->len   = depth;
                memcpy(best->path, cur_path, (size_t)depth * sizeof(uint32_t));
            }
        }
    } else {
        /* Forward projection: anchor strongly on Hop-0 specificity so partial sub-phrase matches don't hijack exact causes! */
        float depth_bonus = (hop0_res >= 0.88f) ? (0.09f * (float)(depth - 1)) : (0.02f * (float)(depth - 1));
        float cand_sc = 0.55f * hop0_anchor + 0.45f * (acc_score / (float)depth) + depth_bonus;
        if (cand_sc > best->score) {
            best->score = cand_sc;
            best->len   = depth;
            memcpy(best->path, cur_path, (size_t)depth * sizeof(uint32_t));
        }
    }

    if (depth >= max_hops) return;

    int has_exact_next = 0;
    if (target_len == 0) {
        for (uint32_t nxt = 0; nxt < b->causal_count; ++nxt) {
            const SomaCausalEdge *ne = &b->causal_edges[nxt];
            if (ne->active && tokens_equal(ce->effect_cols, ce->effect_len, ne->cause_cols, ne->cause_len)) {
                has_exact_next = 1;
                break;
            }
        }
    }

    uint32_t top_idx[4]  = {0, 0, 0, 0};
    float    top_cond[4] = {-1.0f, -1.0f, -1.0f, -1.0f};
    int      top_n       = 0;

    for (uint32_t nxt = 0; nxt < b->causal_count; ++nxt) {
        const SomaCausalEdge *ne = &b->causal_edges[nxt];
        if (!ne->active || ne->armor < 0.25f) continue;
        int is_exact_link = tokens_equal(ce->effect_cols, ce->effect_len, ne->cause_cols, ne->cause_len);
        if (has_exact_next && !is_exact_link) continue;
        int visited = 0;
        for (int32_t k = 0; k < depth; ++k) {
            if (cur_path[k] == nxt) { visited = 1; break; }
            const SomaCausalEdge *pe = &b->causal_edges[cur_path[k]];
            if (tokens_equal(pe->cause_cols, pe->cause_len, ne->effect_cols, ne->effect_len)) {
                visited = 1;
                break;
            }
        }
        if (visited) continue;

        float link_res = is_exact_link
            ? 1.20f /* Exact transitive node handoff always beats fuzzy cross-anatomy jumps! */
            : causal_node_resonance(b, ce->effect_cols, ce->effect_len, ne->cause_cols, ne->cause_len, 0);
        if (link_res >= 0.74f) {
            float edge_cond = link_res * (0.65f + 0.35f * ne->armor);
            int pos = top_n;
            if (pos < 4) {
                top_n++;
            } else if (edge_cond <= top_cond[3]) {
                continue;
            } else {
                pos = 3;
            }
            while (pos > 0 && edge_cond > top_cond[pos - 1]) {
                top_cond[pos] = top_cond[pos - 1];
                top_idx[pos]  = top_idx[pos - 1];
                pos--;
            }
            top_cond[pos] = edge_cond;
            top_idx[pos]  = nxt;
        }
    }

    for (int b_i = 0; b_i < top_n; ++b_i) {
        cur_path[depth] = top_idx[b_i];
        dfs_causal_chain(
            b, top_idx[b_i], hop0_res, target_cols, target_len, max_hops,
            cur_path, depth + 1, acc_score + top_cond[b_i], best
        );
    }
}

int32_t soma_trace_causal_chain(
    SomaBrain      *b,
    const uint16_t *seed_cols,
    int32_t         seed_len,
    const uint16_t *target_cols,
    int32_t         target_len,
    uint32_t       *out_edge_ids,
    int32_t         max_hops,
    uint16_t       *out_bridged_query_span,
    int32_t        *out_bridged_query_len,
    uint16_t       *out_bridged_base_span,
    int32_t        *out_bridged_base_len
) {
    if (!b || !seed_cols || seed_len < 1 || !out_edge_ids || b->causal_count == 0) return 0;
    if (out_bridged_query_len) *out_bridged_query_len = 0;
    if (out_bridged_base_len)  *out_bridged_base_len  = 0;
    if (max_hops < 1) max_hops = 1;
    if (max_hops > SOMA_MAX_CAUSAL_HOPS) max_hops = SOMA_MAX_CAUSAL_HOPS;

    CausalSearchBest best;
    memset(&best, 0, sizeof(best));
    uint32_t cur_path[SOMA_MAX_CAUSAL_HOPS];

    /* 1. Direct Hop-0 Cortical Causal Ignition (Top-6 dendritic ignition seeds; ignore quarantined armor < 0.25!) */
    uint32_t h0_idx[6]  = {0, 0, 0, 0, 0, 0};
    float    h0_res[6]  = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
    float    h0_cond[6] = {-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f};
    int      h0_n       = 0;

    for (uint32_t i = 0; i < b->causal_count; ++i) {
        const SomaCausalEdge *ce = &b->causal_edges[i];
        if (!ce->active || ce->armor < 0.25f) continue;
        float r0 = tokens_equal(seed_cols, seed_len, ce->cause_cols, ce->cause_len)
            ? 1.18f /* Exact cortical cause identity always outranks partial sub-phrase overlap! */
            : causal_node_resonance(b, seed_cols, seed_len, ce->cause_cols, ce->cause_len, 1);
        if (r0 < 0.68f) {
            r0 = causal_node_resonance(b, seed_cols, seed_len, ce->cause_cols, ce->cause_len, 0);
        }
        if (r0 >= 0.68f) {
            float cond0 = r0 * (0.65f + 0.35f * ce->armor);
            int pos = h0_n;
            if (pos < 6) {
                h0_n++;
            } else if (cond0 <= h0_cond[5]) {
                continue;
            } else {
                pos = 5;
            }
            while (pos > 0 && cond0 > h0_cond[pos - 1]) {
                h0_cond[pos] = h0_cond[pos - 1];
                h0_res[pos]  = h0_res[pos - 1];
                h0_idx[pos]  = h0_idx[pos - 1];
                pos--;
            }
            h0_cond[pos] = cond0;
            h0_res[pos]  = r0;
            h0_idx[pos]  = i;
        }
    }
    for (int s_i = 0; s_i < h0_n; ++s_i) {
        cur_path[0] = h0_idx[s_i];
        dfs_causal_chain(b, h0_idx[s_i], h0_res[s_i], target_cols, target_len, max_hops, cur_path, 1, h0_cond[s_i], &best);
    }

    /* 2. Zero-Shot Layer-2A Concept Sibling Bridging + Multi-Hop Causal Chaining!
     * Runs either when direct Hop-0 didn't fire OR when seed_cols contains a distinct L2A sibling
     * of the Hop-0 cause (e.g., query '手冲耶加' resonating with '喝冰美式' via distributed SDRs)! */
    {
        const SomaSpan *win_q_span = NULL;
        const SomaSpan *win_b_span = NULL;
        for (uint32_t c = 0; c < b->concept_count; ++c) {
            const SomaConcept *con = &b->concepts[c];
            if (!con->active || con->member_count < 2) continue;
            for (uint8_t mq = 0; mq < con->member_count; ++mq) {
                const SomaSpan *qs = &con->members[mq];
                if (qs->len < 2 || span_contains_subspan(seed_cols, seed_len, qs->tokens, qs->len) < 0) {
                    continue;
                }
                for (uint8_t ms = 0; ms < con->member_count; ++ms) {
                    if (ms == mq) continue;
                    const SomaSpan *bs = &con->members[ms];
                    if (bs->len < 2) continue;
                    if (span_contains_subspan(seed_cols, seed_len, bs->tokens, bs->len) >= 0) continue;
                    for (uint32_t ei = 0; ei < b->causal_count; ++ei) {
                        const SomaCausalEdge *ce = &b->causal_edges[ei];
                        if (!ce->active || ce->armor < 0.25f) continue;
                        if (span_contains_subspan(ce->cause_cols, ce->cause_len, bs->tokens, bs->len) >= 0) {
                            CausalSearchBest cand;
                            memset(&cand, 0, sizeof(cand));
                            cur_path[0] = ei;
                            float cond0 = 0.94f * (0.65f + 0.35f * ce->armor);
                            dfs_causal_chain(
                                b, ei, 0.94f, target_cols, target_len, max_hops, cur_path, 1, cond0, &cand
                            );
                            if (cand.len > 0 && cand.score >= best.score - 0.08f) {
                                best = cand;
                                win_q_span = qs;
                                win_b_span = bs;
                            }
                        }
                    }
                }
            }
        }
        if (best.len > 0 && win_q_span && win_b_span) {
            if (out_bridged_query_span && out_bridged_query_len) {
                memcpy(out_bridged_query_span, win_q_span->tokens, win_q_span->len * sizeof(uint16_t));
                *out_bridged_query_len = win_q_span->len;
            }
            if (out_bridged_base_span && out_bridged_base_len) {
                memcpy(out_bridged_base_span, win_b_span->tokens, win_b_span->len * sizeof(uint16_t));
                *out_bridged_base_len = win_b_span->len;
            }
        }
    }

    if (best.len <= 0) return 0;

    b->last_causal_hops = best.len;
    for (int32_t h = 0; h < best.len; ++h) {
        out_edge_ids[h] = best.path[h];
        b->last_causal_path[h] = best.path[h];
        SomaCausalEdge *ce = &b->causal_edges[best.path[h]];
        ce->fire_count++;
        if (ce->armor >= 0.35f) {
            ce->armor = fminf(0.98f, ce->armor + 0.03f);
        }
    }
    return best.len;
}

uint32_t soma_get_causal_count(const SomaBrain *b) {
    if (!b) return 0;
    uint32_t active = 0;
    for (uint32_t i = 0; i < b->causal_count; ++i) {
        if (b->causal_edges[i].active) active++;
    }
    return active;
}

uint32_t soma_get_causal_used_slots(const SomaBrain *b) {
    return b ? b->causal_count : 0;
}

int32_t soma_get_causal_edge(
    const SomaBrain *b,
    uint32_t         idx,
    uint16_t        *out_cause,
    uint8_t         *out_cause_len,
    uint16_t        *out_effect,
    uint8_t         *out_effect_len,
    float           *out_armor,
    uint32_t        *out_fires
) {
    if (!b || idx >= b->causal_count || !b->causal_edges[idx].active) return 0;
    const SomaCausalEdge *ce = &b->causal_edges[idx];
    if (out_cause && out_cause_len) {
        memcpy(out_cause, ce->cause_cols, ce->cause_len * sizeof(uint16_t));
        *out_cause_len = ce->cause_len;
    }
    if (out_effect && out_effect_len) {
        memcpy(out_effect, ce->effect_cols, ce->effect_len * sizeof(uint16_t));
        *out_effect_len = ce->effect_len;
    }
    if (out_armor) *out_armor = ce->armor;
    if (out_fires) *out_fires = ce->fire_count;
    return 1;
}

/* =========================================================================
 * PHASE 7 (SOMA v6.0): CIRCADIAN CHRONO-CORTEX, SYSTEM-2 THALAMOCORTICAL
 * RECURRENT DELIBERATION, COGNITIVE DISSONANCE & ACTION-OUTCOME RPE
 * ========================================================================= */

void soma_set_circadian_hour(SomaBrain *b, int32_t hour_0_to_23) {
    if (!b) return;
    if (hour_0_to_23 < 0 || hour_0_to_23 > 23) b->circadian_hour = -1;
    else b->circadian_hour = hour_0_to_23;
}

int32_t soma_get_circadian_hour(const SomaBrain *b) {
    return b ? b->circadian_hour : -1;
}

static uint8_t classify_chrono_phase(int32_t hour) {
    if (hour < 0) return SOMA_CHRONO_MORNING_PEAK;
    if (hour >= 22 || hour <= 4) return SOMA_CHRONO_DEEP_NIGHT;
    if (hour >= 5 && hour <= 13) return SOMA_CHRONO_MORNING_PEAK;
    if (hour >= 14 && hour <= 17) return SOMA_CHRONO_AFTERNOON_DIP;
    return SOMA_CHRONO_EVENING_WIND;
}

int32_t soma_check_causal_dissonance(
    SomaBrain      *b,
    const uint16_t *cause_cols,
    int32_t         cause_len,
    const uint16_t *effect_cols,
    int32_t         effect_len,
    int32_t         effect_polarity,
    const int8_t   *known_edge_polarities,
    uint32_t       *out_conflict_edges,
    int32_t        *out_conflict_hops,
    float          *out_domain_coherence
) {
    if (!b || !cause_cols || !effect_cols || cause_len < 1 || effect_len < 1) {
        return SOMA_DISSONANCE_NONE;
    }
    if (out_conflict_hops) *out_conflict_hops = 0;

    float dom_coh = span_pooled_rri_cosine(b, cause_cols, cause_len, effect_cols, effect_len);
    if (out_domain_coherence) *out_domain_coherence = dom_coh;

    /* 1A. First check ALL direct 1-hop matching causal edges (prevents an indirect multi-hop branch from masking a direct 1-hop contradiction!) */
    if (effect_polarity != 0 && known_edge_polarities != NULL) {
        for (uint32_t ei = 0; ei < b->causal_count; ++ei) {
            const SomaCausalEdge *ke = &b->causal_edges[ei];
            if (!ke->active || ke->armor < 0.35f) continue;
            if (tokens_equal(cause_cols, cause_len, ke->effect_cols, ke->effect_len)) continue;
            int8_t kpol = known_edge_polarities[ei];
            if (kpol == 0 || (kpol * effect_polarity) >= 0) continue;
            float r_direct = causal_node_resonance(b, cause_cols, cause_len, ke->cause_cols, ke->cause_len, 0);
            if (r_direct < 0.80f) continue;

            float topic_ov = soma_span_sdr_similarity(b, effect_cols, effect_len, ke->effect_cols, ke->effect_len);
            int shared_t = 0;
            for (int i = 0; i < effect_len; ++i) {
                if (effect_cols[i] > 3 && span_contains_col(ke->effect_cols, ke->effect_len, effect_cols[i])) {
                    shared_t++;
                }
            }
            if (topic_ov >= 0.30f || shared_t >= 2) {
                if (out_conflict_edges && out_conflict_hops) {
                    out_conflict_edges[0] = ei;
                    *out_conflict_hops    = 1;
                }
                b->last_s2_trace.dissonance_code = SOMA_DISSONANCE_CONTRADICTION;
                b->last_s2_trace.conflict_hops   = 1;
                b->last_s2_trace.conflict_edges[0] = ei;
                return SOMA_DISSONANCE_CONTRADICTION;
            }
        }
    }

    /* 1B. Exhaustive 4-Hop Reachability BFS across ALL causal branches from cause_cols!
     * Ensures branching causal graphs never hide a 2/3/4-hop transitive polarity contradiction! */
    if (effect_polarity != 0 && known_edge_polarities != NULL && b->causal_count > 0) {
        uint32_t q_edge[SOMA_MAX_CAUSAL_EDGES];
        int32_t  q_parent[SOMA_MAX_CAUSAL_EDGES];
        uint8_t  q_depth[SOMA_MAX_CAUSAL_EDGES];
        uint8_t  seen_edge[SOMA_MAX_CAUSAL_EDGES];
        memset(seen_edge, 0, sizeof(seen_edge));
        int q_head = 0, q_tail = 0;

        for (uint32_t i = 0; i < b->causal_count; ++i) {
            const SomaCausalEdge *ce = &b->causal_edges[i];
            if (!ce->active || ce->armor < 0.35f) continue;
            if (tokens_equal(cause_cols, cause_len, ce->effect_cols, ce->effect_len)) continue;
            float r0 = causal_node_resonance(b, cause_cols, cause_len, ce->cause_cols, ce->cause_len, 1);
            if (r0 < 0.72f) r0 = causal_node_resonance(b, cause_cols, cause_len, ce->cause_cols, ce->cause_len, 0);
            if (r0 >= 0.72f && q_tail < SOMA_MAX_CAUSAL_EDGES) {
                seen_edge[i]     = 1;
                q_edge[q_tail]   = i;
                q_parent[q_tail] = -1;
                q_depth[q_tail]  = 1;
                q_tail++;
            }
        }

        int conflict_q_idx = -1;
        while (q_head < q_tail) {
            int cur_qi = q_head++;
            uint32_t eid = q_edge[cur_qi];
            uint8_t dep  = q_depth[cur_qi];
            const SomaCausalEdge *ke = &b->causal_edges[eid];

            int8_t kpol = known_edge_polarities[eid];
            if (kpol != 0 && (kpol * effect_polarity) < 0) {
                float topic_ov = soma_span_sdr_similarity(b, effect_cols, effect_len, ke->effect_cols, ke->effect_len);
                int shared_toks = 0;
                for (int i = 0; i < effect_len; ++i) {
                    if (effect_cols[i] > 3 && span_contains_col(ke->effect_cols, ke->effect_len, effect_cols[i])) {
                        shared_toks++;
                    }
                }
                if (topic_ov >= 0.30f || shared_toks >= 2) {
                    conflict_q_idx = cur_qi;
                    /* Prefer deepest matching terminal node along the chain */
                }
            }

            if (dep >= SOMA_MAX_CAUSAL_HOPS) continue;
            for (uint32_t nxt = 0; nxt < b->causal_count; ++nxt) {
                if (seen_edge[nxt]) continue;
                const SomaCausalEdge *ne = &b->causal_edges[nxt];
                if (!ne->active || ne->armor < 0.35f) continue;
                float lres = tokens_equal(ke->effect_cols, ke->effect_len, ne->cause_cols, ne->cause_len)
                           ? 1.20f
                           : causal_node_resonance(b, ke->effect_cols, ke->effect_len, ne->cause_cols, ne->cause_len, 0);
                if (lres >= 0.74f && q_tail < SOMA_MAX_CAUSAL_EDGES) {
                    seen_edge[nxt]   = 1;
                    q_edge[q_tail]   = nxt;
                    q_parent[q_tail] = cur_qi;
                    q_depth[q_tail]  = (uint8_t)(dep + 1);
                    q_tail++;
                }
            }
        }

        if (conflict_q_idx >= 0) {
            uint32_t rev_path[SOMA_MAX_CAUSAL_HOPS];
            int32_t cn = 0;
            int walk = conflict_q_idx;
            while (walk >= 0 && cn < SOMA_MAX_CAUSAL_HOPS) {
                rev_path[cn++] = q_edge[walk];
                walk = q_parent[walk];
            }
            uint32_t fwd_path[SOMA_MAX_CAUSAL_HOPS];
            for (int32_t k = 0; k < cn; ++k) {
                fwd_path[k] = rev_path[cn - 1 - k];
            }
            if (out_conflict_edges && out_conflict_hops) {
                memcpy(out_conflict_edges, fwd_path, (size_t)cn * sizeof(uint32_t));
                *out_conflict_hops = cn;
            }
            b->last_s2_trace.dissonance_code = SOMA_DISSONANCE_CONTRADICTION;
            b->last_s2_trace.conflict_hops   = (uint32_t)cn;
            memcpy(b->last_s2_trace.conflict_edges, fwd_path, (size_t)cn * sizeof(uint32_t));
            return SOMA_DISSONANCE_CONTRADICTION;
        }
    }

    uint32_t existing_path[SOMA_MAX_CAUSAL_HOPS];
    int32_t saved_hops = b->last_causal_hops;
    uint32_t saved_path[SOMA_MAX_CAUSAL_HOPS];
    memcpy(saved_path, b->last_causal_path, sizeof(saved_path));
    int32_t hops = soma_trace_causal_chain(
        b, cause_cols, cause_len, NULL, 0, existing_path, SOMA_MAX_CAUSAL_HOPS,
        NULL, NULL, NULL, NULL
    );
    b->last_causal_hops = saved_hops;
    memcpy(b->last_causal_path, saved_path, sizeof(saved_path));

    /* 2. Check cross-domain ontological implausibility via L2A Concept-Cluster Centroid Coherence & Centered RRI!
     * Cancels single-character surface accidents (like '温' in '温水' vs '室温超导') by testing cause_cols
     * against the entire emergent L2A concept manifold containing effect_cols! */
    float max_chain_overlap = 0.0f;
    for (int32_t h = 0; h < hops; ++h) {
        const SomaCausalEdge *ke = &b->causal_edges[existing_path[h]];
        float ov = soma_span_sdr_similarity(b, effect_cols, effect_len, ke->effect_cols, ke->effect_len);
        if (ov > max_chain_overlap) max_chain_overlap = ov;
    }
    if (max_chain_overlap < 0.28f) {
        int has_oov = 0, valid_c = 0, valid_e = 0;
        for (int i = 0; i < cause_len; ++i) {
            if (cause_cols[i] == 0 || cause_cols[i] >= SOMA_MAX_COLS || (cause_cols[i] > 3 && b->col_sdr[cause_cols[i]] == 0ULL)) {
                has_oov = 1;
            } else if (cause_cols[i] > 3) {
                valid_c++;
            }
        }
        for (int j = 0; j < effect_len; ++j) {
            if (effect_cols[j] == 0 || effect_cols[j] >= SOMA_MAX_COLS || (effect_cols[j] > 3 && b->col_sdr[effect_cols[j]] == 0ULL)) {
                has_oov = 1;
            } else if (effect_cols[j] > 3) {
                valid_e++;
            }
        }
        if (!has_oov && valid_c >= 2 && valid_e >= 2) {
            /* Check if effect targets an emergent L2A Concept Cluster whose whole category is orthogonal to cause! */
            int matched_concept = -1;
            int cause_in_same_concept = 0;
            float cluster_coh_sum = 0.0f;
            int cluster_mems = 0;
            for (uint32_t ci = 0; ci < b->concept_count; ++ci) {
                const SomaConcept *con = &b->concepts[ci];
                if (!con->active || con->member_count < 3) continue;
                int eff_hit = 0, cause_hit = 0;
                for (uint8_t m = 0; m < con->member_count; ++m) {
                    if (con->members[m].len < 2) continue;
                    if (span_contains_subspan(effect_cols, effect_len, con->members[m].tokens, con->members[m].len) >= 0) {
                        eff_hit = 1;
                    }
                    if (span_contains_subspan(cause_cols, cause_len, con->members[m].tokens, con->members[m].len) >= 0) {
                        cause_hit = 1;
                    }
                    /* Also check 2-token sub-concept overlap (e.g. '芯片' in '类脑脉冲芯片') */
                    for (int bg = 0; !cause_hit && bg + 1 < (int)con->members[m].len; ++bg) {
                        if (span_contains_subspan(cause_cols, cause_len, &con->members[m].tokens[bg], 2) >= 0) {
                            cause_hit = 1;
                        }
                    }
                }
                if (eff_hit) {
                    matched_concept = (int)ci;
                    if (cause_hit) cause_in_same_concept = 1;
                    for (uint8_t m = 0; m < con->member_count; ++m) {
                        cluster_coh_sum += span_pooled_rri_cosine(
                            b, cause_cols, cause_len, con->members[m].tokens, con->members[m].len
                        );
                        cluster_mems++;
                    }
                    break;
                }
            }
            float eff_coh = (matched_concept >= 0 && cluster_mems > 0)
                          ? (cluster_coh_sum / (float)cluster_mems)
                          : dom_coh;
            if (out_domain_coherence) *out_domain_coherence = eff_coh;

            float coh_cut = (b->l3_pair_count > 1000) ? 0.145f : 0.08f;
            if ((matched_concept >= 0 && !cause_in_same_concept && eff_coh < coh_cut) || eff_coh < -0.10f) {
                b->last_s2_trace.dissonance_code    = SOMA_DISSONANCE_IMPLAUSIBLE;
                b->last_s2_trace.semantic_coherence = eff_coh;
                return SOMA_DISSONANCE_IMPLAUSIBLE;
            }
        }
    }

    b->last_s2_trace.dissonance_code    = SOMA_DISSONANCE_NONE;
    b->last_s2_trace.semantic_coherence = dom_coh;
    return SOMA_DISSONANCE_NONE;
}

int32_t soma_system2_deliberate(
    SomaBrain      *b,
    const uint16_t *query_cols,
    int32_t         query_len,
    int32_t         max_ticks,
    uint8_t        *out_ticks,
    uint8_t        *out_chrono_phase,
    uint8_t        *out_regions_mask,
    float          *out_confidence
) {
    if (!b || !query_cols || query_len < 1) return 0;
    if (max_ticks < 3) max_ticks = 3;
    if (max_ticks > 12) max_ticks = 12;

    uint8_t ticks = 0;
    uint8_t mask  = 0;
    float   conf  = 0.25f;

    /* Tick 1: Circadian Chrono-Phase & Sensory SDR Activation */
    uint8_t chrono = classify_chrono_phase(b->circadian_hour);
    if (b->circadian_hour >= 0) mask |= (1u << 4);
    ticks++;

    /* Tick 2: Hippocampal Autobiographical & Principle Resonance Probe */
    uint32_t af_hits[4];
    if (soma_query_autofacts(b, query_cols, query_len, 0, af_hits, 4) > 0) {
        mask |= (1u << 0);
        conf += 0.22f;
    }
    ticks++;

    /* Tick 3: Layer-2A Concept Equivalence Probe */
    for (uint32_t c = 0; c < b->concept_count; ++c) {
        const SomaConcept *con = &b->concepts[c];
        if (!con->active) continue;
        int found_c = 0;
        for (uint8_t m = 0; m < con->member_count; ++m) {
            if (span_contains_subspan(query_cols, query_len, con->members[m].tokens, con->members[m].len) >= 0) {
                found_c = 1;
                break;
            }
        }
        if (found_c) {
            mask |= (1u << 1);
            conf += 0.18f;
            break;
        }
    }
    ticks++;

    /* Tick 4..5: Multi-Hop Causal & Counterfactual Graph Probe (non-mutating restore of RPE trace) */
    int32_t saved_hops = b->last_causal_hops;
    uint32_t saved_path[SOMA_MAX_CAUSAL_HOPS];
    memcpy(saved_path, b->last_causal_path, sizeof(saved_path));
    uint32_t tmp_edges[SOMA_MAX_CAUSAL_HOPS];
    int32_t ch = soma_trace_causal_chain(
        b, query_cols, query_len, NULL, 0, tmp_edges, SOMA_MAX_CAUSAL_HOPS,
        NULL, NULL, NULL, NULL
    );
    b->last_causal_hops = saved_hops;
    memcpy(b->last_causal_path, saved_path, sizeof(saved_path));
    if (ch > 0) {
        mask |= (1u << 2);
        conf += 0.26f + 0.05f * (float)ch;
        ticks++;
    }
    ticks++;

    /* Tick 6: Working-Memory & L3 Distributional Manifold Alignment */
    if (b->wm_len >= 2) {
        float wm_coh = span_pooled_rri_cosine(b, query_cols, query_len, b->wm_cols, b->wm_len);
        if (wm_coh > 0.25f) {
            mask |= (1u << 3);
            conf += 0.12f * wm_coh;
        }
        ticks++;
    }

    /* Chrono-physiological amplification during deep-night melatonin window */
    if (chrono == SOMA_CHRONO_DEEP_NIGHT && (mask & (1u << 2))) {
        conf = fminf(0.99f, conf + 0.08f);
        ticks++;
    }
    if (ticks > (uint8_t)max_ticks) ticks = (uint8_t)max_ticks;
    conf = clamp01(conf);

    b->last_s2_trace.ticks_executed      = ticks;
    b->last_s2_trace.chrono_phase        = chrono;
    b->last_s2_trace.active_regions_mask = mask;
    b->last_s2_trace.confidence          = conf;

    if (out_ticks)        *out_ticks        = ticks;
    if (out_chrono_phase) *out_chrono_phase = chrono;
    if (out_regions_mask) *out_regions_mask = mask;
    if (out_confidence)   *out_confidence   = conf;
    return (int32_t)ticks;
}

int32_t soma_apply_outcome_feedback(
    SomaBrain *b,
    float      rpe_delta,
    uint32_t  *out_pruned_edges
) {
    if (out_pruned_edges) *out_pruned_edges = 0;
    if (!b || b->last_causal_hops <= 0 || fabsf(rpe_delta) < 0.05f) return 0;

    int32_t updated = 0;
    uint32_t pruned = 0;
    for (int32_t h = 0; h < b->last_causal_hops; ++h) {
        uint32_t eid = b->last_causal_path[h];
        if (eid >= b->causal_count || !b->causal_edges[eid].active) continue;
        SomaCausalEdge *ce = &b->causal_edges[eid];
        if (rpe_delta > 0.0f) {
            ce->weight = fminf(MAX_WEIGHT, ce->weight + 0.60f * rpe_delta);
            ce->armor  = fminf(0.99f, ce->armor + 0.22f * rpe_delta);
            updated++;
        } else {
            float mag = fabsf(rpe_delta);
            float armor_drop = (ce->fire_count <= 3) ? (0.72f * mag) : (0.48f * mag);
            ce->armor  = fmaxf(0.01f, ce->armor - armor_drop);
            ce->weight *= fmaxf(0.03f, 1.0f - 0.75f * mag);
            updated++;
            if (ce->weight < b->prune_threshold * 4.5f || ce->armor <= 0.22f) {
                ce->active = 0;
                pruned++;
            }
        }
    }

    if (rpe_delta > 0.0f) {
        b->persona.bond_trust = clamp01(b->persona.bond_trust + 0.06f);
    } else {
        b->last_causal_hops = 0;
    }
    if (out_pruned_edges) *out_pruned_edges = pruned;
    return updated;
}

static float span_token_jaccard(
    const uint16_t *a, int32_t alen,
    const uint16_t *b, int32_t blen
) {
    if (!a || !b || alen <= 0 || blen <= 0) return 0.0f;
    int inter = 0;
    for (int i = 0; i < alen; ++i) {
        if (a[i] <= 3) continue;
        for (int j = 0; j < blen; ++j) {
            if (a[i] == b[j]) { inter++; break; }
        }
    }
    int uni = alen + blen - inter;
    return (uni > 0) ? ((float)inter / (float)uni) : 0.0f;
}

static float span_seed_affinity(
    const SomaBrain *b,
    const uint16_t  *span,
    int32_t          slen,
    const uint16_t  *seed,
    int32_t          seed_len
) {
    if (!span || slen <= 0 || !seed || seed_len <= 0) return 0.0f;
    if (span_contains_subspan(seed, seed_len, span, slen) >= 0 ||
        span_contains_subspan(span, slen, seed, seed_len) >= 0) {
        return 1.0f;
    }
    /* Check any 2-token subspan match */
    int bi_hits = 0;
    for (int i = 0; i + 1 < slen; ++i) {
        if (span_contains_subspan(seed, seed_len, &span[i], 2) >= 0) {
            bi_hits++;
        }
    }
    if (bi_hits > 0) {
        return fminf(0.95f, 0.58f + 0.18f * (float)bi_hits);
    }
    float sdr_s = soma_span_sdr_similarity(b, span, slen, seed, seed_len);
    float rri_s = fmaxf(0.0f, span_pooled_rri_cosine(b, span, slen, seed, seed_len));
    return 0.55f * sdr_s + 0.45f * rri_s;
}

static int causal_edges_connected_2hop(const SomaBrain *b, uint32_t e1, uint32_t e2) {
    if (e1 == e2) return 1;
    const SomaCausalEdge *a = &b->causal_edges[e1];
    const SomaCausalEdge *c = &b->causal_edges[e2];
    if (tokens_equal(a->effect_cols, a->effect_len, c->cause_cols, c->cause_len) ||
        tokens_equal(c->effect_cols, c->effect_len, a->cause_cols, a->cause_len) ||
        tokens_equal(a->cause_cols, a->cause_len, c->cause_cols, c->cause_len) ||
        tokens_equal(a->effect_cols, a->effect_len, c->effect_cols, c->effect_len)) {
        return 1;
    }
    for (uint32_t m = 0; m < b->causal_count; ++m) {
        if (!b->causal_edges[m].active || b->causal_edges[m].armor < 0.25f) continue;
        const SomaCausalEdge *mid = &b->causal_edges[m];
        if ((tokens_equal(a->effect_cols, a->effect_len, mid->cause_cols, mid->cause_len) &&
             tokens_equal(mid->effect_cols, mid->effect_len, c->cause_cols, c->cause_len)) ||
            (tokens_equal(c->effect_cols, c->effect_len, mid->cause_cols, mid->cause_len) &&
             tokens_equal(mid->effect_cols, mid->effect_len, a->cause_cols, a->cause_len))) {
            return 1;
        }
    }
    return 0;
}

int32_t soma_bisociate_domains(
    SomaBrain      *b,
    const uint16_t *seed_a_cols,
    int32_t         seed_a_len,
    const uint16_t *seed_b_cols,
    int32_t         seed_b_len,
    const int8_t   *known_edge_polarities,
    int32_t         commit_dream_edge,
    int32_t         variant_rank,
    uint32_t       *out_src_edge_id,
    uint32_t       *out_tgt_edge_id,
    uint16_t       *out_bridge_cols,
    int32_t        *out_bridge_len,
    float          *out_novelty_score,
    float          *out_structural_fit
) {
    if (out_src_edge_id)    *out_src_edge_id    = 0;
    if (out_tgt_edge_id)    *out_tgt_edge_id    = 0;
    if (out_bridge_len)     *out_bridge_len     = 0;
    if (out_novelty_score)  *out_novelty_score  = 0.0f;
    if (out_structural_fit) *out_structural_fit = 0.0f;
    if (!b) return 0;

    if (variant_rank < 0) variant_rank = 0;
    if (variant_rank > 5) variant_rank = 5;

    /* 1. Latent 128-D RRI + 64-bit SDR Associative Bridge Finder across L2A Concepts & Causal Nodes */
    float best_bridge_score = -1.0f;
    const uint16_t *best_br_ptr = NULL;
    int32_t best_br_len = 0;

    if (seed_a_cols && seed_a_len >= 2 && seed_b_cols && seed_b_len >= 2) {
        for (uint32_t ci = 0; ci < b->concept_count; ++ci) {
            const SomaConcept *con = &b->concepts[ci];
            if (!con->active) continue;
            for (uint8_t m = 0; m < con->member_count; ++m) {
                const SomaSpan *sp = &con->members[m];
                if (sp->len < 2) continue;
                if (span_token_jaccard(sp->tokens, sp->len, seed_a_cols, seed_a_len) > 0.35f ||
                    span_token_jaccard(sp->tokens, sp->len, seed_b_cols, seed_b_len) > 0.35f) {
                    continue;
                }
                float sa = 0.5f * soma_span_sdr_similarity(b, seed_a_cols, seed_a_len, sp->tokens, sp->len)
                         + 0.5f * fmaxf(0.0f, span_pooled_rri_cosine(b, seed_a_cols, seed_a_len, sp->tokens, sp->len));
                float sb = 0.5f * soma_span_sdr_similarity(b, seed_b_cols, seed_b_len, sp->tokens, sp->len)
                         + 0.5f * fmaxf(0.0f, span_pooled_rri_cosine(b, seed_b_cols, seed_b_len, sp->tokens, sp->len));
                float gm = sqrtf(fmaxf(0.01f, sa + 0.15f) * fmaxf(0.01f, sb + 0.15f));
                if (gm > best_bridge_score) {
                    best_bridge_score = gm;
                    best_br_ptr = sp->tokens;
                    best_br_len = (int32_t)sp->len;
                }
            }
        }
        for (uint32_t ei = 0; ei < b->causal_count; ++ei) {
            const SomaCausalEdge *ce = &b->causal_edges[ei];
            if (!ce->active || ce->armor < 0.25f) continue;
            if (known_edge_polarities && known_edge_polarities[ei] < 0) continue;
            for (int side = 0; side < 2; ++side) {
                const uint16_t *sp_t = (side == 0) ? ce->cause_cols : ce->effect_cols;
                int32_t sp_l = (side == 0) ? (int32_t)ce->cause_len : (int32_t)ce->effect_len;
                if (sp_l < 2 || sp_l > 12) continue;
                if (span_token_jaccard(sp_t, sp_l, seed_a_cols, seed_a_len) > 0.35f ||
                    span_token_jaccard(sp_t, sp_l, seed_b_cols, seed_b_len) > 0.35f) {
                    continue;
                }
                float sa = 0.5f * soma_span_sdr_similarity(b, seed_a_cols, seed_a_len, sp_t, sp_l)
                         + 0.5f * fmaxf(0.0f, span_pooled_rri_cosine(b, seed_a_cols, seed_a_len, sp_t, sp_l));
                float sb = 0.5f * soma_span_sdr_similarity(b, seed_b_cols, seed_b_len, sp_t, sp_l)
                         + 0.5f * fmaxf(0.0f, span_pooled_rri_cosine(b, seed_b_cols, seed_b_len, sp_t, sp_l));
                float gm = sqrtf(fmaxf(0.01f, sa + 0.15f) * fmaxf(0.01f, sb + 0.15f)) * 1.08f;
                if (gm > best_bridge_score) {
                    best_bridge_score = gm;
                    best_br_ptr = sp_t;
                    best_br_len = sp_l;
                }
            }
        }
        if (best_br_ptr && best_br_len > 0 && out_bridge_cols && out_bridge_len) {
            int32_t cpy = (best_br_len < 32) ? best_br_len : 32;
            memcpy(out_bridge_cols, best_br_ptr, (size_t)cpy * sizeof(uint16_t));
            *out_bridge_len = cpy;
        }
    }

    /* 2. Cross-Subgraph Structural Mechanism Grafting across Disconnected Causal Chains */
    if (b->causal_count < 2) {
        if (best_br_ptr && best_br_len > 0) {
            if (out_novelty_score)  *out_novelty_score  = 0.82f;
            if (out_structural_fit) *out_structural_fit = clamp01(best_bridge_score);
            return 2; /* Mode 2: Pure Concept-Manifold Bisociation */
        }
        return 0;
    }

    typedef struct {
        uint32_t src_id;
        uint32_t tgt_id;
        float    total_score;
        float    novelty;
        float    fit;
    } BisocCand;
    BisocCand top_cands[6];
    int n_top = 0;

    for (uint32_t si = 0; si < b->causal_count; ++si) {
        const SomaCausalEdge *es = &b->causal_edges[si];
        if (!es->active || es->armor < 0.25f) continue;
        int8_t sp = known_edge_polarities ? known_edge_polarities[si] : 0;
        if (sp < 0) continue;
        int src_leads_pos = (sp > 0);
        int src_leads_neg = 0;
        for (uint32_t nxt = 0; nxt < b->causal_count; ++nxt) {
            const SomaCausalEdge *ne = &b->causal_edges[nxt];
            if (!ne->active || ne->armor < 0.25f) continue;
            if (tokens_equal(es->effect_cols, es->effect_len, ne->cause_cols, ne->cause_len)) {
                int8_t np = known_edge_polarities ? known_edge_polarities[nxt] : 0;
                if (np > 0) src_leads_pos = 1;
                if (np < 0) src_leads_neg = 1;
            }
        }
        if (src_leads_neg) continue;

        for (uint32_t ti = 0; ti < b->causal_count; ++ti) {
            if (ti == si) continue;
            const SomaCausalEdge *et = &b->causal_edges[ti];
            if (!et->active || et->armor < 0.25f) continue;
            if (causal_edges_connected_2hop(b, si, ti)) continue;

            /* Target must represent an active bottleneck or harm chain (tp < 0 or downstream < 0) */
            int8_t tp = known_edge_polarities ? known_edge_polarities[ti] : 0;
            int tgt_leads_neg = (tp < 0);
            for (uint32_t nxt = 0; !tgt_leads_neg && nxt < b->causal_count; ++nxt) {
                const SomaCausalEdge *ne = &b->causal_edges[nxt];
                if (!ne->active || ne->armor < 0.25f) continue;
                if (tokens_equal(et->effect_cols, et->effect_len, ne->cause_cols, ne->cause_len)) {
                    int8_t np = known_edge_polarities ? known_edge_polarities[nxt] : 0;
                    if (np < 0) tgt_leads_neg = 1;
                }
            }
            if (!tgt_leads_neg) continue;

            float surf_ov = span_token_jaccard(
                es->cause_cols, es->cause_len, et->cause_cols, et->cause_len
            );
            if (surf_ov > 0.30f) continue; /* Reject trivial within-topic restatements */

            float domain_novelty = clamp01(1.0f - surf_ov - 0.25f * fmaxf(0.0f,
                span_pooled_rri_cosine(b, es->cause_cols, es->cause_len, et->cause_cols, et->cause_len)));
            if (domain_novelty < 0.35f) continue;

            /* Structural Dual Alignment between source regulatory effect and target bottleneck */
            float eff_sdr = soma_span_sdr_similarity(
                b, es->effect_cols, es->effect_len, et->cause_cols, et->cause_len
            );
            float eff_sdr2 = soma_span_sdr_similarity(
                b, es->effect_cols, es->effect_len, et->effect_cols, et->effect_len
            );
            float eff_rri = fmaxf(
                span_pooled_rri_cosine(b, es->effect_cols, es->effect_len, et->cause_cols, et->cause_len),
                span_pooled_rri_cosine(b, es->effect_cols, es->effect_len, et->effect_cols, et->effect_len)
            );
            float struct_fit = clamp01(0.45f * fmaxf(eff_sdr, eff_sdr2) + 0.35f * fmaxf(0.0f, eff_rri) + 0.28f);

            float seed_boost = 1.0f;
            if (seed_a_cols && seed_a_len >= 2 && seed_b_cols && seed_b_len >= 2) {
                float sa_src = fmaxf(
                    span_seed_affinity(b, es->cause_cols, es->cause_len, seed_a_cols, seed_a_len),
                    span_seed_affinity(b, es->effect_cols, es->effect_len, seed_a_cols, seed_a_len)
                );
                float sb_tgt = fmaxf(
                    span_seed_affinity(b, et->cause_cols, et->cause_len, seed_b_cols, seed_b_len),
                    span_seed_affinity(b, et->effect_cols, et->effect_len, seed_b_cols, seed_b_len)
                );
                float sa_tgt = fmaxf(
                    span_seed_affinity(b, et->cause_cols, et->cause_len, seed_a_cols, seed_a_len),
                    span_seed_affinity(b, et->effect_cols, et->effect_len, seed_a_cols, seed_a_len)
                );
                float sb_src = fmaxf(
                    span_seed_affinity(b, es->cause_cols, es->cause_len, seed_b_cols, seed_b_len),
                    span_seed_affinity(b, es->effect_cols, es->effect_len, seed_b_cols, seed_b_len)
                );
                /* Also check upstream root of si / ti for chain-level seed match! */
                for (uint32_t up = 0; up < b->causal_count; ++up) {
                    const SomaCausalEdge *ue = &b->causal_edges[up];
                    if (!ue->active || ue->armor < 0.25f) continue;
                    if (tokens_equal(ue->effect_cols, ue->effect_len, es->cause_cols, es->cause_len)) {
                        sa_src = fmaxf(sa_src, span_seed_affinity(b, ue->cause_cols, ue->cause_len, seed_a_cols, seed_a_len));
                        sb_src = fmaxf(sb_src, span_seed_affinity(b, ue->cause_cols, ue->cause_len, seed_b_cols, seed_b_len));
                    }
                    if (tokens_equal(ue->effect_cols, ue->effect_len, et->cause_cols, et->cause_len)) {
                        sb_tgt = fmaxf(sb_tgt, span_seed_affinity(b, ue->cause_cols, ue->cause_len, seed_b_cols, seed_b_len));
                        sa_tgt = fmaxf(sa_tgt, span_seed_affinity(b, ue->cause_cols, ue->cause_len, seed_a_cols, seed_a_len));
                    }
                }
                float pair_match = fmaxf(sa_src * sb_tgt, sb_src * sa_tgt);
                if (pair_match < 0.12f) continue;
                seed_boost = 1.0f + 4.5f * pair_match;
            } else if (seed_a_cols && seed_a_len >= 2) {
                float s_any = fmaxf(
                    fmaxf(
                        span_seed_affinity(b, es->cause_cols, es->cause_len, seed_a_cols, seed_a_len),
                        span_seed_affinity(b, es->effect_cols, es->effect_len, seed_a_cols, seed_a_len)
                    ),
                    fmaxf(
                        span_seed_affinity(b, et->cause_cols, et->cause_len, seed_a_cols, seed_a_len),
                        span_seed_affinity(b, et->effect_cols, et->effect_len, seed_a_cols, seed_a_len)
                    )
                );
                if (s_any < 0.22f) continue;
                seed_boost = 1.0f + 3.0f * s_any;
            }

            /* Prefer freshly learned user-specific chains (higher index ti) during autonomous dreaming */
            float recency_bonus = 1.0f + 0.15f * ((float)ti / (float)(b->causal_count + 1u));
            float pos_bonus = src_leads_pos ? 1.25f : 1.0f;
            float score = domain_novelty * struct_fit * seed_boost * recency_bonus * pos_bonus;

            /* Keep top 6 distinct-source/target bisociation candidates */
            int dup_pair = 0;
            for (int k = 0; k < n_top; ++k) {
                if (top_cands[k].src_id == si && top_cands[k].tgt_id == ti) { dup_pair = 1; break; }
            }
            if (dup_pair) continue;

            if (n_top < 6) {
                top_cands[n_top].src_id      = si;
                top_cands[n_top].tgt_id      = ti;
                top_cands[n_top].total_score = score;
                top_cands[n_top].novelty     = domain_novelty;
                top_cands[n_top].fit         = struct_fit;
                n_top++;
            } else {
                int min_i = 0;
                for (int k = 1; k < 6; ++k) {
                    if (top_cands[k].total_score < top_cands[min_i].total_score) min_i = k;
                }
                if (score > top_cands[min_i].total_score) {
                    top_cands[min_i].src_id      = si;
                    top_cands[min_i].tgt_id      = ti;
                    top_cands[min_i].total_score = score;
                    top_cands[min_i].novelty     = domain_novelty;
                    top_cands[min_i].fit         = struct_fit;
                }
            }
        }
    }

    if (n_top == 0) {
        if (best_br_ptr && best_br_len > 0) {
            if (out_novelty_score)  *out_novelty_score  = 0.84f;
            if (out_structural_fit) *out_structural_fit = clamp01(best_bridge_score);
            return 2; /* Mode 2: Concept-Manifold Bisociation */
        }
        return 0;
    }

    /* Sort top_cands descending by total_score */
    for (int i = 0; i < n_top; ++i) {
        for (int j = i + 1; j < n_top; ++j) {
            if (top_cands[j].total_score > top_cands[i].total_score) {
                BisocCand tmp = top_cands[i];
                top_cands[i]  = top_cands[j];
                top_cands[j]  = tmp;
            }
        }
    }

    int pick = variant_rank % n_top;
    BisocCand win = top_cands[pick];
    if (out_src_edge_id)    *out_src_edge_id    = win.src_id;
    if (out_tgt_edge_id)    *out_tgt_edge_id    = win.tgt_id;
    if (out_novelty_score)  *out_novelty_score  = win.novelty;
    if (out_structural_fit) *out_structural_fit = win.fit;

    if (!best_br_ptr && out_bridge_cols && out_bridge_len) {
        const SomaCausalEdge *es = &b->causal_edges[win.src_id];
        int32_t cpy = (es->effect_len < 32) ? (int32_t)es->effect_len : 32;
        memcpy(out_bridge_cols, es->effect_cols, (size_t)cpy * sizeof(uint16_t));
        *out_bridge_len = cpy;
    }

    if (commit_dream_edge) {
        /* Engrave tentative low-armor Dream Conjecture (armor=0.18 < 0.25 -> non-hallucinating until RPE-confirmed!) */
        const SomaCausalEdge *es = &b->causal_edges[win.src_id];
        const SomaCausalEdge *et = &b->causal_edges[win.tgt_id];
        int32_t dream_slot = soma_add_causal_edge(
            b,
            es->cause_cols,
            (int32_t)es->cause_len,
            et->cause_cols,
            (int32_t)et->cause_len,
            0.47f /* 0.38 * 0.47 = 0.1786 armor (< 0.25 active deduction threshold!) */
        );
        if (dream_slot >= 0 && (uint32_t)dream_slot < b->causal_count) {
            if (b->causal_edges[dream_slot].fire_count == 1) {
                b->causal_edges[dream_slot].armor = 0.18f;
            }
            b->last_causal_path[0] = (uint32_t)dream_slot;
            b->last_causal_hops    = 1;
        }
    }

    return 1; /* Mode 1: Cross-Subgraph Causal Mechanism Grafting */
}

/* =========================================================================
 * SOMA v12.0: PURE-C11 THEORY-OF-MIND (ToM), FIRST-ORDER FALSE-BELIEF
 * & JOINT SOCIAL CONSTRAINT ARBITRATION CORTEX
 * ========================================================================= */

void soma_tom_reset(SomaBrain *b) {
    if (!b) return;
    memset(b->peers, 0, sizeof(b->peers));
    b->peer_count = 0;
    memset(b->tom_objects, 0, sizeof(b->tom_objects));
    b->tom_object_count = 0;
}

static int find_tom_peer_idx(const SomaBrain *b, const uint16_t *name_cols, int32_t name_len) {
    if (!b || !name_cols || name_len < 1) return -1;
    if (name_len > 12) name_len = 12;
    for (uint32_t i = 0; i < b->peer_count; ++i) {
        const SomaPeerMind *p = &b->peers[i];
        if (!p->active) continue;
        if (tokens_equal(p->name_cols, p->name_len, name_cols, name_len)) {
            return (int)i;
        }
    }
    return -1;
}

static int find_tom_object_idx(const SomaBrain *b, const uint16_t *obj_cols, int32_t obj_len) {
    if (!b || !obj_cols || obj_len < 1) return -1;
    if (obj_len > 20) obj_len = 20;
    for (uint32_t i = 0; i < b->tom_object_count; ++i) {
        const SomaTomObject *o = &b->tom_objects[i];
        if (!o->active) continue;
        if (tokens_equal(o->obj_cols, o->obj_len, obj_cols, obj_len)) {
            return (int)i;
        }
    }
    if (obj_len >= 2) {
        for (uint32_t i = 0; i < b->tom_object_count; ++i) {
            const SomaTomObject *o = &b->tom_objects[i];
            if (!o->active || o->obj_len < 2) continue;
            if (span_contains_subspan(o->obj_cols, o->obj_len, obj_cols, obj_len) >= 0 ||
                span_contains_subspan(obj_cols, obj_len, o->obj_cols, o->obj_len) >= 0) {
                return (int)i;
            }
        }
    }
    return -1;
}

int32_t soma_tom_upsert_peer(
    SomaBrain      *b,
    const uint16_t *name_cols,
    int32_t         name_len,
    int32_t         is_present
) {
    if (!b || !name_cols || name_len < 1) return -1;
    if (name_len > 12) name_len = 12;

    int idx = find_tom_peer_idx(b, name_cols, name_len);
    if (idx >= 0) {
        if (is_present >= 0) {
            b->peers[idx].is_present = (uint8_t)(is_present ? 1 : 0);
        }
        return (int32_t)idx;
    }
    if (b->peer_count >= SOMA_MAX_PEERS) return -1;

    uint32_t slot = b->peer_count++;
    SomaPeerMind *p = &b->peers[slot];
    memset(p, 0, sizeof(SomaPeerMind));
    p->active     = 1;
    p->name_len   = (uint8_t)name_len;
    memcpy(p->name_cols, name_cols, (size_t)name_len * sizeof(uint16_t));
    p->is_present = (is_present < 0) ? 1u : (uint8_t)(is_present ? 1 : 0);
    return (int32_t)slot;
}

int32_t soma_tom_set_presence(
    SomaBrain      *b,
    const uint16_t *name_cols,
    int32_t         name_len,
    int32_t         is_present
) {
    return soma_tom_upsert_peer(b, name_cols, name_len, is_present ? 1 : 0);
}

int32_t soma_tom_add_peer_trait(
    SomaBrain      *b,
    const uint16_t *name_cols,
    int32_t         name_len,
    uint8_t         category,
    const uint16_t *val_cols,
    int32_t         val_len,
    float           armor
) {
    if (!b || !name_cols || name_len < 1 || !val_cols || val_len < 1) return -1;
    if (val_len > 24) val_len = 24;

    int32_t pidx = soma_tom_upsert_peer(b, name_cols, name_len, -1);
    if (pidx < 0) return -1;

    SomaPeerMind *p = &b->peers[pidx];
    for (uint8_t i = 0; i < p->trait_count; ++i) {
        SomaPeerTrait *tr = &p->traits[i];
        if (!tr->active) continue;
        if (tr->category == category && tokens_equal(tr->val_cols, tr->val_len, val_cols, val_len)) {
            if (armor > tr->armor) tr->armor = clamp01(armor);
            return (int32_t)i;
        }
    }
    if (p->trait_count >= SOMA_MAX_PEER_TRAITS) return -1;

    uint8_t tidx = p->trait_count++;
    SomaPeerTrait *tr = &p->traits[tidx];
    memset(tr, 0, sizeof(SomaPeerTrait));
    tr->active   = 1;
    tr->category = category;
    tr->val_len  = (uint8_t)val_len;
    tr->armor    = clamp01(armor);
    memcpy(tr->val_cols, val_cols, (size_t)val_len * sizeof(uint16_t));
    return (int32_t)tidx;
}

int32_t soma_tom_observe_transfer(
    SomaBrain      *b,
    const uint16_t *actor_cols,
    int32_t         actor_len,
    const uint16_t *obj_cols,
    int32_t         obj_len,
    const uint16_t *loc_cols,
    int32_t         loc_len
) {
    if (!b || !obj_cols || obj_len < 1 || !loc_cols || loc_len < 1) return -1;
    if (obj_len > 20) obj_len = 20;
    if (loc_len > 20) loc_len = 20;

    if (actor_cols && actor_len >= 1) {
        /* An actor physically performing a transfer is perceptually present at that event */
        soma_tom_upsert_peer(b, actor_cols, actor_len, 1);
    }

    int oidx = find_tom_object_idx(b, obj_cols, obj_len);
    if (oidx < 0) {
        if (b->tom_object_count >= SOMA_MAX_TOM_OBJECTS) return -1;
        oidx = (int)(b->tom_object_count++);
        SomaTomObject *no = &b->tom_objects[oidx];
        memset(no, 0, sizeof(SomaTomObject));
        no->active  = 1;
        no->obj_len = (uint8_t)obj_len;
        memcpy(no->obj_cols, obj_cols, (size_t)obj_len * sizeof(uint16_t));
    }

    SomaTomObject *o = &b->tom_objects[oidx];
    if ((int)o->obj_len < obj_len) {
        o->obj_len = (uint8_t)obj_len;
        memcpy(o->obj_cols, obj_cols, (size_t)obj_len * sizeof(uint16_t));
    }

    /* 1. Update Objective Physical Reality */
    o->real_loc_len = (uint8_t)loc_len;
    memcpy(o->real_loc_cols, loc_cols, (size_t)loc_len * sizeof(uint16_t));

    /* 2. Epistemic Perspective Gate: ONLY perceptually present peers witness & update their belief! */
    for (uint32_t p = 0; p < b->peer_count; ++p) {
        if (!b->peers[p].active || !b->peers[p].is_present) continue;
        o->peer_loc_len[p] = (uint8_t)loc_len;
        memcpy(o->peer_loc_cols[p], loc_cols, (size_t)loc_len * sizeof(uint16_t));
    }
    return (int32_t)oidx;
}

int32_t soma_tom_predict_search(
    const SomaBrain *b,
    const uint16_t  *peer_cols,
    int32_t          peer_len,
    const uint16_t  *obj_cols,
    int32_t          obj_len,
    uint16_t        *out_believed_loc,
    int32_t         *out_believed_len,
    uint16_t        *out_real_loc,
    int32_t         *out_real_len,
    int32_t         *out_is_false_belief
) {
    if (out_believed_len)    *out_believed_len    = 0;
    if (out_real_len)        *out_real_len        = 0;
    if (out_is_false_belief) *out_is_false_belief = 0;
    if (!b || !peer_cols || peer_len < 1 || !obj_cols || obj_len < 1) return 0;

    int pidx = find_tom_peer_idx(b, peer_cols, peer_len);
    int oidx = find_tom_object_idx(b, obj_cols, obj_len);
    if (pidx < 0 || oidx < 0) return 0;

    const SomaTomObject *o = &b->tom_objects[oidx];
    if (out_real_loc && out_real_len && o->real_loc_len > 0) {
        memcpy(out_real_loc, o->real_loc_cols, (size_t)o->real_loc_len * sizeof(uint16_t));
        *out_real_len = (int32_t)o->real_loc_len;
    }

    uint8_t blen = o->peer_loc_len[pidx];
    if (blen == 0) {
        return 2; /* Peer was absent for all observations of this object (epistemic ignorance) */
    }
    if (out_believed_loc && out_believed_len) {
        memcpy(out_believed_loc, o->peer_loc_cols[pidx], (size_t)blen * sizeof(uint16_t));
        *out_believed_len = (int32_t)blen;
    }
    if (out_is_false_belief) {
        *out_is_false_belief = tokens_equal(
            o->peer_loc_cols[pidx], blen, o->real_loc_cols, o->real_loc_len
        ) ? 0 : 1;
    }
    return 1;
}

int32_t soma_tom_check_peer_conflict(
    const SomaBrain *b,
    const uint16_t  *peer_cols,
    int32_t          peer_len,
    const uint16_t  *proposal_cols,
    int32_t          proposal_len,
    int32_t          start_trait_idx,
    uint8_t         *out_category,
    uint16_t        *out_matched_cols,
    int32_t         *out_matched_len,
    uint16_t        *out_source_trait_cols,
    int32_t         *out_source_trait_len,
    int32_t         *out_is_sibling
) {
    if (out_category)         *out_category         = 0;
    if (out_matched_len)      *out_matched_len      = 0;
    if (out_source_trait_len) *out_source_trait_len = 0;
    if (out_is_sibling)       *out_is_sibling       = 0;
    if (!b || !peer_cols || peer_len < 1 || !proposal_cols || proposal_len < 2) return -1;

    int pidx = find_tom_peer_idx(b, peer_cols, peer_len);
    if (pidx < 0) return -1;
    const SomaPeerMind *p = &b->peers[pidx];
    if (start_trait_idx < 0) start_trait_idx = 0;

    for (int32_t ti = start_trait_idx; ti < (int32_t)p->trait_count; ++ti) {
        const SomaPeerTrait *tr = &p->traits[ti];
        if (!tr->active || tr->val_len == 0) continue;
        if (tr->category != SOMA_PEER_TRAIT_ALLERGY && tr->category != SOMA_PEER_TRAIT_DISLIKE) {
            continue;
        }

        /* 1. Direct exact subspan match */
        if ((int32_t)tr->val_len <= proposal_len &&
            span_contains_subspan(proposal_cols, proposal_len, tr->val_cols, tr->val_len) >= 0) {
            if (out_category) *out_category = tr->category;
            if (out_matched_cols && out_matched_len) {
                memcpy(out_matched_cols, tr->val_cols, (size_t)tr->val_len * sizeof(uint16_t));
                *out_matched_len = (int32_t)tr->val_len;
            }
            if (out_source_trait_cols && out_source_trait_len) {
                memcpy(out_source_trait_cols, tr->val_cols, (size_t)tr->val_len * sizeof(uint16_t));
                *out_source_trait_len = (int32_t)tr->val_len;
            }
            if (out_is_sibling) *out_is_sibling = 0;
            return ti;
        }

        /* 2. Emergent L2A Concept-Sibling Generalization (e.g. peer allergic to '基围虾' -> blocks '大闸蟹' or '龙井虾仁'!) */
        int cid = find_concept_containing(b, tr->val_cols, tr->val_len);
        if (cid < 0) continue;
        const SomaConcept *con = &b->concepts[cid];
        if (!con->active) continue;

        for (uint8_t m = 0; m < con->member_count; ++m) {
            const SomaSpan *sib = &con->members[m];
            if (sib->len < 2 || (int32_t)sib->len > proposal_len) continue;
            if (tokens_equal(sib->tokens, sib->len, tr->val_cols, tr->val_len)) continue;
            if (span_contains_subspan(proposal_cols, proposal_len, sib->tokens, sib->len) >= 0) {
                if (out_category) *out_category = tr->category;
                if (out_matched_cols && out_matched_len) {
                    memcpy(out_matched_cols, sib->tokens, (size_t)sib->len * sizeof(uint16_t));
                    *out_matched_len = (int32_t)sib->len;
                }
                if (out_source_trait_cols && out_source_trait_len) {
                    memcpy(out_source_trait_cols, tr->val_cols, (size_t)tr->val_len * sizeof(uint16_t));
                    *out_source_trait_len = (int32_t)tr->val_len;
                }
                if (out_is_sibling) *out_is_sibling = 1;
                return ti;
            }
        }
    }
    return -1;
}

uint32_t soma_tom_get_peer_count(const SomaBrain *b) {
    return b ? b->peer_count : 0u;
}

int32_t soma_tom_get_peer_info(
    const SomaBrain *b,
    uint32_t         peer_idx,
    uint16_t        *out_name_cols,
    uint8_t         *out_name_len,
    uint8_t         *out_is_present,
    uint8_t         *out_trait_count
) {
    if (!b || peer_idx >= b->peer_count || !b->peers[peer_idx].active) return 0;
    const SomaPeerMind *p = &b->peers[peer_idx];
    if (out_name_cols && out_name_len) {
        memcpy(out_name_cols, p->name_cols, (size_t)p->name_len * sizeof(uint16_t));
        *out_name_len = p->name_len;
    }
    if (out_is_present)  *out_is_present  = p->is_present;
    if (out_trait_count) *out_trait_count = p->trait_count;
    return 1;
}

int32_t soma_tom_get_peer_trait(
    const SomaBrain *b,
    uint32_t         peer_idx,
    uint32_t         trait_idx,
    uint8_t         *out_category,
    uint16_t        *out_val_cols,
    uint8_t         *out_val_len
) {
    if (!b || peer_idx >= b->peer_count || !b->peers[peer_idx].active) return 0;
    const SomaPeerMind *p = &b->peers[peer_idx];
    if (trait_idx >= p->trait_count || !p->traits[trait_idx].active) return 0;
    const SomaPeerTrait *tr = &p->traits[trait_idx];
    if (out_category) *out_category = tr->category;
    if (out_val_cols && out_val_len) {
        memcpy(out_val_cols, tr->val_cols, (size_t)tr->val_len * sizeof(uint16_t));
        *out_val_len = tr->val_len;
    }
    return 1;
}

/* =========================================================================
 * SOMA v13.0: PURE-C11 ONLINE MENTOR SYNAPTIC INTERNALIZATION,
 * O(1) INCREMENTAL L3 RRI/SDR CONSOLIDATION & PROVISIONAL IMMUNE ARMOR
 * ========================================================================= */

static void ensure_online_col_ri_and_sdr(SomaBrain *b, uint16_t col) {
    if (!b || col <= 3 || col >= SOMA_MAX_COLS) return;
    if (col > b->max_col_used) b->max_col_used = col;
    float *wv = b->ri_word_vecs + ((size_t)col * SOMA_RI_DIM);
    float n2 = 0.0f;
    for (int d = 0; d < SOMA_RI_DIM; ++d) n2 += wv[d] * wv[d];
    if (n2 < 1e-6f) {
        ri_add_ternary_signature(wv, (uint32_t)col, 1.0f);
        float nn = 0.0f;
        for (int d = 0; d < SOMA_RI_DIM; ++d) nn += wv[d] * wv[d];
        if (nn > 1e-6f) {
            float inv = 1.0f / sqrtf(nn);
            for (int d = 0; d < SOMA_RI_DIM; ++d) wv[d] *= inv;
        }
    }
    float *sv = b->sdr_word_vecs + ((size_t)col * SOMA_RI_DIM);
    float sn2 = 0.0f;
    for (int d = 0; d < SOMA_RI_DIM; ++d) sn2 += sv[d] * sv[d];
    if (sn2 < 1e-6f) {
        memcpy(sv, wv, SOMA_RI_DIM * sizeof(float));
    }
    if (b->col_sdr[col] == 0ULL) {
        uint64_t sig = 0ULL;
        uint32_t seed = 0x9E3779B9u;
        for (int bit = 0; bit < 64; ++bit) {
            float proj = 0.0f;
            for (int t = 0; t < 16; ++t) {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                uint32_t dim = (uint32_t)((t * 8 + ((bit + (int)(seed & 7u)) & 7)) & 127);
                float centered = sv[dim] - b->ri_mean_vec[dim];
                proj += (seed & 0x100u) ? centered : -centered;
            }
            if (proj >= 0.0f) sig |= (1ULL << bit);
        }
        b->col_sdr[col] = (sig == 0ULL) ? 1ULL : sig;
    }
}

int32_t soma_l3_ingest_pair_online(
    SomaBrain      *b,
    const uint16_t *q_cols,
    int32_t         q_len,
    const uint16_t *a_cols,
    int32_t         a_len
) {
    if (!b) return -1;
    uint8_t was_distilled = b->l3_distilled;
    int32_t pid = soma_l3_ingest_pair(b, q_cols, q_len, a_cols, a_len);
    if (pid < 0) return -1;
    if (!was_distilled) return pid;

    SomaL3Pair *p = &b->l3_pairs[pid];
    const uint16_t *q_ptr = b->l3_token_pool + p->q_offset;
    const uint16_t *a_ptr = b->l3_token_pool + p->a_offset;

    for (uint8_t i = 0; i < p->q_len; ++i) ensure_online_col_ri_and_sdr(b, q_ptr[i]);
    for (uint8_t i = 0; i < p->a_len; ++i) ensure_online_col_ri_and_sdr(b, a_ptr[i]);

    SomaL3FeatItem feats[160];
    uint32_t nf = extract_l3_feat_items(b, q_ptr, p->q_len, 0, feats, 160);
    float lex_e = 0.0f;
    for (uint32_t i = 0; i < nf; ++i) {
        float w = l3_item_weight(b, &feats[i]);
        lex_e += w * w;
    }
    p->lex_norm = sqrtf(fmaxf(1e-5f, lex_e));

    float q_only[SOMA_RI_DIM];
    float a_only[SOMA_RI_DIM];
    memset(q_only, 0, sizeof(q_only));
    memset(a_only, 0, sizeof(a_only));

    for (uint8_t i = 0; i < p->q_len; ++i) {
        uint16_t col = q_ptr[i];
        if (col <= 3 || col >= SOMA_MAX_COLS) continue;
        float w = l3_unigram_idf(b, col);
        const float *wv = b->ri_word_vecs + ((size_t)col * SOMA_RI_DIM);
        for (int d = 0; d < SOMA_RI_DIM; ++d) q_only[d] += w * wv[d];
    }
    for (uint8_t i = 0; i < p->a_len; ++i) {
        uint16_t col = a_ptr[i];
        if (col <= 3 || col >= SOMA_MAX_COLS) continue;
        float w = l3_unigram_idf(b, col);
        const float *wv = b->ri_word_vecs + ((size_t)col * SOMA_RI_DIM);
        for (int d = 0; d < SOMA_RI_DIM; ++d) a_only[d] += w * wv[d];
    }

    float qn2 = 0.0f, an2 = 0.0f;
    for (int d = 0; d < SOMA_RI_DIM; ++d) {
        qn2 += q_only[d] * q_only[d];
        an2 += a_only[d] * a_only[d];
    }
    if (qn2 > 1e-6f) {
        float inv = 1.0f / sqrtf(qn2);
        for (int d = 0; d < SOMA_RI_DIM; ++d) q_only[d] *= inv;
    }
    if (an2 > 1e-6f) {
        float inv = 1.0f / sqrtf(an2);
        for (int d = 0; d < SOMA_RI_DIM; ++d) a_only[d] *= inv;
    }

    float coh = 0.0f;
    if (qn2 > 1e-6f && an2 > 1e-6f) {
        for (int d = 0; d < SOMA_RI_DIM; ++d) coh += q_only[d] * a_only[d];
    }
    p->qa_coherence = 1.25f + 0.05f * coh;

    float sn2 = 0.0f;
    for (int d = 0; d < SOMA_RI_DIM; ++d) {
        p->sem_vec[d] = q_only[d] + 0.35f * a_only[d];
        sn2 += p->sem_vec[d] * p->sem_vec[d];
    }
    if (sn2 > 1e-6f) {
        float inv = 1.0f / sqrtf(sn2);
        for (int d = 0; d < SOMA_RI_DIM; ++d) p->sem_vec[d] *= inv;
    }

    b->l3_distilled = 1;
    return pid;
}

int32_t soma_bind_concept_member(
    SomaBrain      *b,
    const uint16_t *anchor_cols,
    int32_t         anchor_len,
    const uint16_t *member_cols,
    int32_t         member_len,
    float           dopamine
) {
    if (!b || !anchor_cols || !member_cols || anchor_len < 2 || member_len < 2) return -1;
    if (anchor_len > SOMA_MAX_SPAN_LEN) anchor_len = SOMA_MAX_SPAN_LEN;
    if (member_len > SOMA_MAX_SPAN_LEN) member_len = SOMA_MAX_SPAN_LEN;
    for (int i = 0; i < anchor_len; ++i) ensure_online_col_ri_and_sdr(b, anchor_cols[i]);
    for (int i = 0; i < member_len; ++i) ensure_online_col_ri_and_sdr(b, member_cols[i]);
    bind_into_l2_concept(b, anchor_cols, anchor_len, member_cols, member_len, fmaxf(0.5f, dopamine));
    return (int32_t)find_concept_containing(b, member_cols, member_len);
}

int32_t soma_add_mentor_causal_edge(
    SomaBrain      *b,
    const uint16_t *cause_cols,
    int32_t         cause_len,
    const uint16_t *effect_cols,
    int32_t         effect_len,
    float           provisional_armor
) {
    if (!b || !cause_cols || !effect_cols || cause_len < 2 || effect_len < 2) return -1;
    for (int i = 0; i < cause_len; ++i) ensure_online_col_ri_and_sdr(b, cause_cols[i]);
    for (int i = 0; i < effect_len; ++i) ensure_online_col_ri_and_sdr(b, effect_cols[i]);

    int32_t eid = soma_add_causal_edge(b, cause_cols, cause_len, effect_cols, effect_len, 1.25f);
    if (eid >= 0 && (uint32_t)eid < b->causal_count) {
        /* Provisional mentor armor (default 0.28: >= 0.25 deduction gate, < 0.35 world-model anchor,
         * immediately pruned on negative RPE -1.0, hardened on positive RPE or REM sleep!) */
        float clamped_a = fmaxf(0.18f, fminf(0.42f, provisional_armor));
        if (b->causal_edges[eid].fire_count <= 2u && b->causal_edges[eid].armor > clamped_a) {
            b->causal_edges[eid].armor = clamped_a;
        }
    }
    return eid;
}

void soma_set_last_causal_path(
    SomaBrain      *b,
    const uint32_t *edge_ids,
    int32_t         hops
) {
    if (!b) return;
    if (!edge_ids || hops <= 0) {
        b->last_causal_hops = 0;
        return;
    }
    if (hops > SOMA_MAX_CAUSAL_HOPS) hops = SOMA_MAX_CAUSAL_HOPS;
    memcpy(b->last_causal_path, edge_ids, (size_t)hops * sizeof(uint32_t));
    b->last_causal_hops = hops;
}

void soma_record_mentor_metrics(
    SomaBrain *b,
    uint32_t   delta_consults,
    uint32_t   delta_internalized,
    uint32_t   delta_rejected,
    uint32_t   delta_autonomous_hits
) {
    if (!b) return;
    b->mentor_consults                += delta_consults;
    b->mentor_lessons_internalized    += delta_internalized;
    b->mentor_hallucinations_rejected += delta_rejected;
    b->mentor_autonomous_hits         += delta_autonomous_hits;
}

void soma_get_mentor_metrics(
    const SomaBrain *b,
    uint32_t        *out_consults,
    uint32_t        *out_internalized,
    uint32_t        *out_rejected,
    uint32_t        *out_autonomous_hits
) {
    if (out_consults)        *out_consults        = b ? b->mentor_consults : 0u;
    if (out_internalized)    *out_internalized    = b ? b->mentor_lessons_internalized : 0u;
    if (out_rejected)        *out_rejected        = b ? b->mentor_hallucinations_rejected : 0u;
    if (out_autonomous_hits) *out_autonomous_hits = b ? b->mentor_autonomous_hits : 0u;
}

/* ============================================================================
 * SOMA v14.0: De-Scaffolded Native Cortical Valence Field, Thalamic SDR Router
 *             & Learnable Relational Slot-Unification Schemas (0 Regex, 0 CJK)
 * ============================================================================ */

void soma_mark_negator_cols(
    SomaBrain      *b,
    const uint16_t *cols,
    int32_t         len
) {
    if (!b || !cols || len <= 0) return;
    for (int32_t i = 0; i < len; ++i) {
        uint16_t c = cols[i];
        if (c >= 4 && c < SOMA_MAX_COLS) {
            b->col_is_negator[c] = 1u;
            /* Negative operator columns carry mild neutral-zero intrinsic valence */
        }
    }
}

void soma_learn_span_valence(
    SomaBrain      *b,
    const uint16_t *cols,
    int32_t         len,
    float           valence,
    float           lr
) {
    if (!b || !cols || len <= 0) return;
    float target_v = fmaxf(-1.0f, fminf(1.0f, valence));
    float eff_lr   = fmaxf(0.05f, fminf(1.0f, lr));
    float w_sum    = 0.0f;
    float weights[64];
    int32_t n = (len > 64) ? 64 : len;

    for (int32_t i = 0; i < n; ++i) {
        uint16_t c = cols[i];
        ensure_online_col_ri_and_sdr(b, c);
        if (c <= 3 || c >= SOMA_MAX_COLS || b->col_is_negator[c]) {
            weights[i] = 0.0f;
            continue;
        }
        float idf = (b->l3_pair_count > 100) ? l3_unigram_idf(b, c) : (2.5f + 2.0f * column_specificity(b, c));
        weights[i] = (idf < 1.85f) ? 0.0f : idf;
        if (weights[i] > w_sum) w_sum = weights[i];
    }
    if (w_sum < 1e-4f) return;

    for (int32_t i = 0; i < n; ++i) {
        uint16_t c = cols[i];
        if (weights[i] <= 0.0f || c <= 3 || c >= SOMA_MAX_COLS) continue;
        float rel_w = fminf(1.0f, weights[i] / w_sum);
        float alpha = eff_lr * (0.45f + 0.55f * rel_w);
        float cur   = b->col_valence[c];
        b->col_valence[c] = fmaxf(-1.0f, fminf(1.0f, (1.0f - alpha) * cur + alpha * target_v));
    }
    b->valence_seeded = 1u;
}

void soma_diffuse_valence_manifold(
    SomaBrain *b,
    int32_t    steps
) {
    if (!b) return;
    if (steps <= 0) steps = 1;
    if (steps > 4)  steps = 4;

    uint32_t bound = (uint32_t)b->max_col_used + 1u;
    if (bound > SOMA_MAX_COLS) bound = SOMA_MAX_COLS;

    float *delta = (float *)calloc(bound, sizeof(float));
    uint8_t *cnt = (uint8_t *)calloc(bound, sizeof(uint8_t));
    if (!delta || !cnt) {
        free(delta);
        free(cnt);
        return;
    }

    for (int32_t st = 0; st < steps; ++st) {
        memset(delta, 0, bound * sizeof(float));
        memset(cnt, 0, bound * sizeof(uint8_t));

        /* 1. Lateral diffusion across 128-D RRI + 64-bit Cortical SDR semantic manifold (only when empirical L3 manifold is populated!) */
        if (b->l3_pair_count >= 1000) {
            for (uint32_t u = 4; u < bound; ++u) {
                float vu = b->col_valence[u];
                if (fabsf(vu) < 0.48f || b->col_is_negator[u]) continue;
                if (l3_unigram_idf(b, (uint16_t)u) < 2.35f) continue;

                for (uint32_t v = 4; v < bound; ++v) {
                    if (u == v || b->col_is_negator[v]) continue;
                    if (fabsf(b->col_valence[v]) >= 0.45f) continue; /* preserve strongly anchored columns */
                    float sim = token_distributed_resonance(b, (uint16_t)u, (uint16_t)v);
                    if (sim >= 0.72f) {
                        delta[v] += 0.52f * sim * vu;
                        if (cnt[v] < 250) cnt[v]++;
                    }
                }
            }

            for (uint32_t v = 4; v < bound; ++v) {
                if (cnt[v] > 0) {
                    float avg_d = delta[v] / (float)cnt[v];
                    b->col_valence[v] = fmaxf(-0.85f, fminf(0.85f, 0.55f * b->col_valence[v] + 0.45f * avg_d));
                }
            }
        }

        /* 2. Causal graph consistency: propagate terminal interoceptive valence gently across high-armor effects */
        for (uint32_t e = 0; e < b->causal_count; ++e) {
            const SomaCausalEdge *ce = &b->causal_edges[e];
            if (!ce->active || ce->armor < 0.40f) continue;
            float eff_sc = 0.0f;
            soma_estimate_span_valence(b, ce->effect_cols, ce->effect_len, &eff_sc);
            if (fabsf(eff_sc) >= 0.45f) {
                soma_learn_span_valence(b, ce->effect_cols, ce->effect_len, eff_sc, 0.18f);
            }
        }
    }

    free(delta);
    free(cnt);
    b->valence_seeded = 1u;
}

int32_t soma_estimate_span_valence(
    const SomaBrain *b,
    const uint16_t  *cols,
    int32_t          len,
    float           *out_score
) {
    if (out_score) *out_score = 0.0f;
    if (!b || !cols || len <= 0) return 0;

    uint32_t bound = (uint32_t)b->max_col_used + 1u;
    if (bound > SOMA_MAX_COLS) bound = SOMA_MAX_COLS;

    float weighted_sum = 0.0f;
    float weight_total = 0.0f;
    float leaky_v      = 0.0f; /* Temporal leaky-integrator soma potential: terminal predicates naturally override subject nouns! */
    int   neg_window   = 0;

    for (int32_t i = 0; i < len; ++i) {
        uint16_t c = cols[i];
        if (c <= 3 || c >= SOMA_MAX_COLS) continue;
        if (b->col_is_negator[c]) {
            neg_window = 3; /* flip local valence within next 3 content columns */
            continue;
        }
        float idf = (b->l3_pair_count > 100) ? l3_unigram_idf(b, c) : (2.5f + 2.0f * column_specificity(b, c));
        if (idf < 1.85f) {
            if (neg_window > 0) neg_window--;
            continue;
        }
        float v = b->col_valence[c];
        /* Zero-shot SDR manifold lookup when full mother-tongue manifold is populated */
        if (b->l3_pair_count >= 1000 && fabsf(v) < 0.08f && b->col_sdr[c] != 0ULL) {
            float best_sim = 0.0f;
            float best_nv  = 0.0f;
            for (uint32_t u = 4; u < bound; ++u) {
                if (fabsf(b->col_valence[u]) < 0.50f) continue;
                float sim = token_distributed_resonance(b, c, (uint16_t)u);
                if (sim >= 0.68f && sim > best_sim) {
                    best_sim = sim;
                    best_nv  = b->col_valence[u] * sim * 0.75f;
                }
            }
            v = best_nv;
        }
        if (fabsf(v) >= 0.08f) {
            if (neg_window > 0) {
                v = -0.85f * v;
                neg_window = 0;
            }
            weighted_sum += idf * v;
            weight_total += idf;
            leaky_v = 0.60f * leaky_v + 0.68f * v;
        } else if (neg_window > 0) {
            neg_window--;
        }
    }

    if (weight_total < 1e-4f) return 0;
    float mean_v = weighted_sum / weight_total;
    float score  = fmaxf(-1.0f, fminf(1.0f, 0.35f * mean_v + 0.65f * leaky_v));
    if (out_score) *out_score = score;
    if (score <= -0.16f) return -1;
    if (score >=  0.16f) return  1;
    return 0;
}

static void compute_span_hybrid_sem_vec(
    const SomaBrain *b,
    const uint16_t  *cols,
    int32_t          len,
    float           *out_vec
) {
    memset(out_vec, 0, SOMA_RI_DIM * sizeof(float));
    for (int32_t i = 0; i < len; ++i) {
        uint16_t c = cols[i];
        if (c <= 3 || c >= SOMA_MAX_COLS) continue;
        float w = (b->l3_pair_count > 100) ? l3_unigram_idf(b, c) : (2.2f + 2.0f * column_specificity(b, c));
        if (w < 1.75f) w *= 0.25f;
        const float *rv = b->ri_word_vecs  + ((size_t)c * SOMA_RI_DIM);
        const float *sv = b->sdr_word_vecs + ((size_t)c * SOMA_RI_DIM);
        for (int d = 0; d < SOMA_RI_DIM; ++d) {
            float centered = 0.55f * rv[d] + 0.45f * (sv[d] - b->ri_mean_vec[d]);
            out_vec[d] += w * centered;
        }
    }
    float n2 = 0.0f;
    for (int d = 0; d < SOMA_RI_DIM; ++d) n2 += out_vec[d] * out_vec[d];
    if (n2 > 1e-6f) {
        float inv = 1.0f / sqrtf(n2);
        for (int d = 0; d < SOMA_RI_DIM; ++d) out_vec[d] *= inv;
    }
}

int32_t soma_thalamic_learn_proto(
    SomaBrain      *b,
    uint8_t         intent_id,
    const uint16_t *cols,
    int32_t         len,
    float           armor
) {
    if (!b || !cols || intent_id == 0 || len < 2) return -1;
    if (len > 24) len = 24;
    for (int32_t i = 0; i < len; ++i) ensure_online_col_ri_and_sdr(b, cols[i]);

    for (uint32_t i = 0; i < b->thalamic_count; ++i) {
        SomaThalamicProto *tp = &b->thalamic_protos[i];
        if (tp->active && tp->intent_id == intent_id &&
            tokens_equal(tp->cols, tp->len, cols, len)) {
            if (armor > tp->armor) tp->armor = clamp01(armor);
            compute_span_hybrid_sem_vec(b, tp->cols, tp->len, tp->sem_vec);
            return (int32_t)i;
        }
    }
    if (b->thalamic_count >= SOMA_MAX_THALAMIC_PROTOS) return -1;

    uint32_t idx = b->thalamic_count++;
    SomaThalamicProto *tp = &b->thalamic_protos[idx];
    memset(tp, 0, sizeof(*tp));
    tp->active    = 1u;
    tp->intent_id = intent_id;
    tp->len       = (uint8_t)len;
    tp->armor     = clamp01(armor);
    memcpy(tp->cols, cols, (size_t)len * sizeof(uint16_t));
    compute_span_hybrid_sem_vec(b, tp->cols, tp->len, tp->sem_vec);
    return (int32_t)idx;
}

/* Sub-clause SDR + bigram + negator-aware resonance for Thalamic Cortical Routing */
static float thalamic_proto_resonance(
    const SomaBrain         *b,
    const uint16_t          *q_cols,
    int32_t                  q_len,
    const SomaThalamicProto *tp,
    int                     *out_preceded_by_negator
) {
    if (out_preceded_by_negator) *out_preceded_by_negator = 0;
    if (q_len < 2 || tp->len < 2) return 0.0f;

    /* Fast exact sub-span check */
    int exact_pos = span_contains_subspan(q_cols, q_len, tp->cols, tp->len);
    if (exact_pos >= 0) {
        if (out_preceded_by_negator) {
            for (int k = 1; k <= 3 && exact_pos - k >= 0; ++k) {
                uint16_t prev = q_cols[exact_pos - k];
                if (prev < SOMA_MAX_COLS && b->col_is_negator[prev]) {
                    /* Only count as external negator if prototype itself didn't already start with that negator */
                    if (!b->col_is_negator[tp->cols[0]]) {
                        *out_preceded_by_negator = 1;
                    }
                    break;
                }
            }
        }
        return 1.0f;
    }

    float w_total  = 0.0f;
    float w_hit    = 0.0f;
    int   bg_hits  = 0;
    int   first_qi = 9999;

    for (uint8_t j = 0; j < tp->len; ++j) {
        uint16_t pc = tp->cols[j];
        if (pc <= 3 || pc >= SOMA_MAX_COLS) continue;
        float w = (b->l3_pair_count > 100) ? l3_unigram_idf(b, pc) : (2.2f + 2.0f * column_specificity(b, pc));
        if (b->col_is_negator[pc]) w = fmaxf(w, 3.2f);
        if (w < 1.65f) w *= 0.30f;
        w_total += w;

        float best_s = 0.0f;
        int   best_i = -1;
        for (int32_t i = 0; i < q_len; ++i) {
            uint16_t qc = q_cols[i];
            if (qc == pc) {
                best_s = 1.0f;
                best_i = i;
                break;
            }
            if (!b->col_is_negator[pc] && !b->col_is_negator[qc]) {
                float rs = token_distributed_resonance(b, pc, qc);
                if (rs > best_s) {
                    best_s = rs;
                    best_i = i;
                }
            }
        }
        if (best_s >= 0.62f) {
            w_hit += w * best_s;
            if (best_i >= 0 && best_i < first_qi) first_qi = best_i;
        }
    }

    for (uint8_t j = 0; j + 1 < tp->len; ++j) {
        for (int32_t i = 0; i + 1 < q_len; ++i) {
            if (tp->cols[j] == q_cols[i] && tp->cols[j + 1] == q_cols[i + 1]) {
                bg_hits++;
                break;
            }
        }
    }

    if (w_total < 1e-4f) return 0.0f;
    float cov = w_hit / w_total;
    if (bg_hits >= 1) cov = fminf(0.98f, cov + 0.14f * (float)bg_hits);

    if (out_preceded_by_negator && first_qi < 9999 && !b->col_is_negator[tp->cols[0]]) {
        for (int k = 1; k <= 3 && first_qi - k >= 0; ++k) {
            uint16_t prev = q_cols[first_qi - k];
            if (prev < SOMA_MAX_COLS && b->col_is_negator[prev]) {
                *out_preceded_by_negator = 1;
                break;
            }
        }
    }
    return cov;
}

int32_t soma_thalamic_route(
    const SomaBrain *b,
    const uint16_t  *query_cols,
    int32_t          query_len,
    uint8_t         *out_intent_id,
    float           *out_score,
    float           *out_intent_scores
) {
    if (out_intent_id) *out_intent_id = SOMA_INTENT_NONE;
    if (out_score)     *out_score     = 0.0f;
    if (out_intent_scores) {
        for (int k = 0; k < 12; ++k) out_intent_scores[k] = 0.0f;
    }
    if (!b || !query_cols || query_len < 2 || b->thalamic_count == 0) return SOMA_INTENT_NONE;

    float q_sem[SOMA_RI_DIM];
    compute_span_hybrid_sem_vec(b, query_cols, query_len, q_sem);

    float scores[12];
    memset(scores, 0, sizeof(scores));

    for (uint32_t i = 0; i < b->thalamic_count; ++i) {
        const SomaThalamicProto *tp = &b->thalamic_protos[i];
        if (!tp->active || tp->intent_id == 0 || tp->intent_id >= 12) continue;

        int neg_flipped = 0;
        float align = thalamic_proto_resonance(b, query_cols, query_len, tp, &neg_flipped);
        if (align < 0.45f) continue;

        float sem_cos = 0.0f;
        for (int d = 0; d < SOMA_RI_DIM; ++d) sem_cos += q_sem[d] * tp->sem_vec[d];

        float sc = (align >= 0.99f)
                 ? 0.98f
                 : (0.76f * align + 0.24f * fmaxf(0.0f, sem_cos));
        sc *= (0.85f + 0.15f * tp->armor);

        uint8_t eff_intent = tp->intent_id;
        /* Compositional Cortical Operator: NEGATOR o RPE_POS -> RPE_NEG ('一点也不好使' -> Negative RPE!) */
        if (neg_flipped && eff_intent == SOMA_INTENT_RPE_POS) {
            eff_intent = SOMA_INTENT_RPE_NEG;
            sc *= 0.96f;
        }
        if (sc > scores[eff_intent]) {
            scores[eff_intent] = sc;
        }
    }

    if (out_intent_scores) {
        for (int k = 0; k < 12; ++k) out_intent_scores[k] = scores[k];
    }

    uint8_t best_id = SOMA_INTENT_NONE;
    float   best_sc = 0.0f;
    for (uint8_t k = 1; k < 12; ++k) {
        if (scores[k] > best_sc) {
            best_sc = scores[k];
            best_id = k;
        }
    }

    if (best_sc < 0.64f) {
        if (out_score) *out_score = best_sc;
        return SOMA_INTENT_NONE;
    }
    if (out_intent_id) *out_intent_id = best_id;
    if (out_score)     *out_score     = best_sc;
    return (int32_t)best_id;
}

uint32_t soma_thalamic_get_count(const SomaBrain *b) {
    return b ? b->thalamic_count : 0u;
}

int32_t soma_induce_rel_schema(
    SomaBrain      *b,
    uint8_t         rel_kind,
    const uint16_t *sentence_cols,
    int32_t         sentence_len,
    const uint16_t *slot_a_cols,
    int32_t         slot_a_len,
    const uint16_t *slot_b_cols,
    int32_t         slot_b_len,
    float           armor
) {
    if (!b || !sentence_cols || !slot_a_cols || rel_kind == 0) return -1;
    if (sentence_len < 3 || slot_a_len < 1) return -1;

    int has_b = (slot_b_cols != NULL && slot_b_len >= 1);
    int pos_a = span_contains_subspan(sentence_cols, sentence_len, slot_a_cols, slot_a_len);
    if (pos_a < 0) return -1;

    uint8_t  num_slots = has_b ? 2u : 1u;
    uint8_t  swapped   = 0u;
    int      p1 = pos_a, l1 = slot_a_len;
    int      p2 = -1,    l2 = 0;

    if (has_b) {
        int pos_b = -1;
        /* Search outside slot_a span to avoid overlapping identical tokens */
        for (int i = 0; i <= sentence_len - slot_b_len; ++i) {
            if (i + slot_b_len <= pos_a || i >= pos_a + slot_a_len) {
                if (tokens_equal(sentence_cols + i, slot_b_len, slot_b_cols, slot_b_len)) {
                    pos_b = i;
                    break;
                }
            }
        }
        if (pos_b < 0) return -1;
        if (pos_a < pos_b) {
            p1 = pos_a; l1 = slot_a_len;
            p2 = pos_b; l2 = slot_b_len;
            swapped = 0u;
        } else {
            p1 = pos_b; l1 = slot_b_len;
            p2 = pos_a; l2 = slot_a_len;
            swapped = 1u;
        }
    }

    int pre_len = p1;
    int mid_len = has_b ? (p2 - (p1 + l1)) : 0;
    int suf_len = has_b ? (sentence_len - (p2 + l2)) : (sentence_len - (p1 + l1));

    if (pre_len < 0 || pre_len > 10) return -1;
    if (has_b && (mid_len < 1 || mid_len > 10)) return -1;
    if (suf_len < 0 || suf_len > 10) return -1;
    if (!has_b && (pre_len + suf_len < 1)) return -1;

    const uint16_t *pre_ptr = sentence_cols;
    const uint16_t *mid_ptr = has_b ? (sentence_cols + p1 + l1) : NULL;
    const uint16_t *suf_ptr = has_b ? (sentence_cols + p2 + l2) : (sentence_cols + p1 + l1);

    for (int i = 0; i < sentence_len; ++i) ensure_online_col_ri_and_sdr(b, sentence_cols[i]);

    for (uint32_t i = 0; i < b->rel_schema_count; ++i) {
        SomaRelSchema *rs = &b->rel_schemas[i];
        if (!rs->active || rs->rel_kind != rel_kind || rs->num_slots != num_slots ||
            rs->swapped_slots != swapped) continue;
        if (rs->pre_len == pre_len && rs->mid_len == mid_len && rs->suf_len == suf_len &&
            tokens_equal(rs->pre_cols, pre_len, pre_ptr, pre_len) &&
            (!has_b || tokens_equal(rs->mid_cols, mid_len, mid_ptr, mid_len)) &&
            tokens_equal(rs->suf_cols, suf_len, suf_ptr, suf_len)) {
            if (armor > rs->armor) rs->armor = clamp01(armor);
            return (int32_t)i;
        }
    }
    if (b->rel_schema_count >= SOMA_MAX_REL_SCHEMAS) return -1;

    uint32_t idx = b->rel_schema_count++;
    SomaRelSchema *rs = &b->rel_schemas[idx];
    memset(rs, 0, sizeof(*rs));
    rs->active        = 1u;
    rs->rel_kind      = rel_kind;
    rs->num_slots     = num_slots;
    rs->swapped_slots = swapped;
    rs->pre_len       = (uint8_t)pre_len;
    rs->mid_len       = (uint8_t)mid_len;
    rs->suf_len       = (uint8_t)suf_len;
    rs->armor         = clamp01(armor);
    if (pre_len > 0) memcpy(rs->pre_cols, pre_ptr, (size_t)pre_len * sizeof(uint16_t));
    if (mid_len > 0) memcpy(rs->mid_cols, mid_ptr, (size_t)mid_len * sizeof(uint16_t));
    if (suf_len > 0) memcpy(rs->suf_cols, suf_ptr, (size_t)suf_len * sizeof(uint16_t));
    return (int32_t)idx;
}

static float rel_anchor_match_sim(
    const SomaBrain *b,
    const uint16_t  *text_cols,
    const uint16_t  *anc_cols,
    int              anc_len
) {
    if (anc_len == 0) return 1.0f;
    float sum_sim   = 0.0f;
    int   exact_cnt = 0;
    for (int i = 0; i < anc_len; ++i) {
        uint16_t tc = text_cols[i];
        uint16_t ac = anc_cols[i];
        if (tc == ac) {
            sum_sim += 1.0f;
            exact_cnt++;
            continue;
        }
        /* Allow SDR synonym substitution ONLY when full distributional RRI manifold is present and similarity is tight */
        if (b->l3_pair_count >= 1000 && anc_len >= 2 && b->col_is_negator[tc] == b->col_is_negator[ac]) {
            float rsim = token_distributed_resonance(b, tc, ac);
            if (rsim >= 0.84f) {
                sum_sim += rsim;
                continue;
            }
        }
        return 0.0f;
    }
    if (anc_len >= 2 && exact_cnt == 0 && (sum_sim / (float)anc_len) < 0.82f) {
        return 0.0f;
    }
    return sum_sim / (float)anc_len;
}

int32_t soma_extract_rel_slots(
    const SomaBrain *b,
    uint8_t          rel_kind_filter,
    const uint16_t  *clause_cols,
    int32_t          clause_len,
    uint8_t         *out_rel_kind,
    uint16_t        *out_slot_a,
    int32_t         *out_a_len,
    uint16_t        *out_slot_b,
    int32_t         *out_b_len,
    float           *out_confidence
) {
    if (out_rel_kind)   *out_rel_kind   = 0u;
    if (out_a_len)      *out_a_len      = 0;
    if (out_b_len)      *out_b_len      = 0;
    if (out_confidence) *out_confidence = 0.0f;
    if (!b || !clause_cols || clause_len < 3 || b->rel_schema_count == 0) return 0;

    float   best_conf = 0.0f;
    uint8_t best_kind = 0u;
    int     best_a_pos = 0, best_a_len = 0;
    int     best_b_pos = 0, best_b_len = 0;

    for (uint32_t si = 0; si < b->rel_schema_count; ++si) {
        const SomaRelSchema *rs = &b->rel_schemas[si];
        if (!rs->active) continue;
        if (rel_kind_filter != 0u && rs->rel_kind != rel_kind_filter) continue;

        int min_needed = (int)rs->pre_len + (int)rs->mid_len + (int)rs->suf_len + ((rs->num_slots == 2u) ? 4 : 2);
        if (clause_len < min_needed) continue;

        int max_lead_skip = (rs->pre_len >= 2u) ? 4 : 0;
        for (int s0 = 0; s0 <= max_lead_skip && s0 + min_needed <= clause_len; ++s0) {
            float pre_sim = rel_anchor_match_sim(b, clause_cols + s0, rs->pre_cols, rs->pre_len);
            if (pre_sim < 0.76f) continue;

            int p1_start = s0 + (int)rs->pre_len;
            int suf_pos  = clause_len - (int)rs->suf_len;
            float suf_sim = rel_anchor_match_sim(b, clause_cols + suf_pos, rs->suf_cols, rs->suf_len);
            if (suf_sim < 0.76f) continue;

            if (rs->num_slots == 1u) {
                int s1_len = suf_pos - p1_start;
                if (s1_len < 1 || s1_len > 24) continue;
                int anc_n = (int)rs->pre_len + (int)rs->suf_len;
                float mean_sim = ((float)rs->pre_len * pre_sim + (float)rs->suf_len * suf_sim) / (float)anc_n;
                float sim_cubed = mean_sim * mean_sim * mean_sim;
                float conf = sim_cubed * (0.55f + 0.09f * fminf(5.0f, (float)anc_n)) * (0.80f + 0.20f * rs->armor);
                if (s0 > 0) conf -= 0.02f * (float)s0;
                if (conf > best_conf) {
                    best_conf  = conf;
                    best_kind  = rs->rel_kind;
                    best_a_pos = p1_start;
                    best_a_len = s1_len;
                    best_b_pos = 0;
                    best_b_len = 0;
                }
            } else {
                int last_mid = suf_pos - (int)rs->mid_len - 2;
                for (int mpos = p1_start + 2; mpos <= last_mid; ++mpos) {
                    int s1_len = mpos - p1_start;
                    int s2_pos = mpos + (int)rs->mid_len;
                    int s2_len = suf_pos - s2_pos;
                    if (s1_len > 26 || s2_len < 2 || s2_len > 28) continue;

                    float mid_sim = rel_anchor_match_sim(b, clause_cols + mpos, rs->mid_cols, rs->mid_len);
                    if (mid_sim < 0.76f) continue;

                    int anc_n = (int)rs->pre_len + (int)rs->mid_len + (int)rs->suf_len;
                    float mean_sim = ((float)rs->pre_len * pre_sim +
                                      (float)rs->mid_len * mid_sim +
                                      (float)rs->suf_len * suf_sim) / (float)anc_n;
                    float sim_cubed = mean_sim * mean_sim * mean_sim;
                    float conf = sim_cubed * (0.55f + 0.09f * fminf(6.0f, (float)anc_n)) * (0.80f + 0.20f * rs->armor);
                    if (s0 > 0) conf -= 0.02f * (float)s0;
                    if (conf > best_conf) {
                        best_conf = conf;
                        best_kind = rs->rel_kind;
                        if (rs->swapped_slots) {
                            best_a_pos = s2_pos; best_a_len = s2_len;
                            best_b_pos = p1_start; best_b_len = s1_len;
                        } else {
                            best_a_pos = p1_start; best_a_len = s1_len;
                            best_b_pos = s2_pos; best_b_len = s2_len;
                        }
                    }
                }
            }
        }
    }

    if (best_conf <= 0.45f || best_kind == 0u) return 0;
    if (out_rel_kind)   *out_rel_kind   = best_kind;
    if (out_confidence) *out_confidence = best_conf;
    if (out_slot_a && out_a_len && best_a_len > 0) {
        int cp_a = (best_a_len > 32) ? 32 : best_a_len;
        memcpy(out_slot_a, clause_cols + best_a_pos, (size_t)cp_a * sizeof(uint16_t));
        *out_a_len = cp_a;
    }
    if (out_slot_b && out_b_len && best_b_len > 0) {
        int cp_b = (best_b_len > 32) ? 32 : best_b_len;
        memcpy(out_slot_b, clause_cols + best_b_pos, (size_t)cp_b * sizeof(uint16_t));
        *out_b_len = cp_b;
    }
    return 1;
}

uint32_t soma_get_rel_schema_count(const SomaBrain *b) {
    return b ? b->rel_schema_count : 0u;
}

uint32_t soma_get_col_df(const SomaBrain *b, uint16_t col) {
    if (!b || col >= SOMA_MAX_COLS) return 0u;
    uint32_t l3_df = b->l3_feat_df ? b->l3_feat_df[col] : 0u;
    uint32_t l1_df = b->col_doc_freq ? b->col_doc_freq[col] : 0u;
    return (l3_df > l1_df) ? l3_df : l1_df;
}

uint8_t soma_is_valence_seeded(const SomaBrain *b) {
    return b ? b->valence_seeded : 0u;
}

uint8_t soma_is_negator_col(const SomaBrain *b, uint16_t col) {
    if (!b || col >= SOMA_MAX_COLS) return 0u;
    return b->col_is_negator[col];
}
