#ifndef SOMA_H
#define SOMA_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SOMA_MAX_COLS          16384
#define SOMA_CELLS_PER_COL     64
#define SOMA_TOTAL_NEURONS     (SOMA_MAX_COLS * SOMA_CELLS_PER_COL)
#define SOMA_MAX_TRACES        256

/* Layer 2 Scaled Cortical Hierarchy Limits */
#define SOMA_MAX_SPAN_LEN      12
#define SOMA_MAX_SEQ_TOKENS    96
#define SOMA_MAX_EPISODES      4096
#define SOMA_MAX_CONCEPTS      512
#define SOMA_MAX_CONCEPT_MEMS  48
#define SOMA_MAX_SCHEMAS       256
#define SOMA_MAX_PRINCIPLES    64
#define SOMA_MAX_AUTOFACTS     128
#define SOMA_MAX_CURIOSITY     32
#define SOMA_MAX_CAUSAL_EDGES  512
#define SOMA_MAX_CAUSAL_HOPS   4

/* SOMA v12.0: Theory-of-Mind (ToM) & Social Peer Epistemic Perspective-Taking Limits */
#define SOMA_MAX_PEERS         16
#define SOMA_MAX_PEER_TRAITS   12
#define SOMA_MAX_TOM_OBJECTS   16

#define SOMA_PEER_TRAIT_PREF    1
#define SOMA_PEER_TRAIT_DISLIKE 2
#define SOMA_PEER_TRAIT_ALLERGY 5

/* Layer 3: Large-Scale Kanerva Reflective Random-Indexing Semantic & Conversational Cortex */
#define SOMA_RI_DIM            128
#define SOMA_L3_FEATS          524288
#define SOMA_L3_MAX_PAIRS      65000
#define SOMA_L3_POOL_CAP       3200000

typedef struct {
    uint32_t target;
    float    weight;
    float    armor;
} SomaSynapse;

typedef struct {
    SomaSynapse *synapses;
    uint32_t     count;
    uint32_t     capacity;
    uint32_t     fire_count;
    float        in_armor_sum;
} SomaNeuron;

typedef struct {
    uint32_t neuron_id;
    float    fast;
    float    med;
    float    slow;
} SomaTrace;

typedef struct {
    uint16_t tokens[SOMA_MAX_SPAN_LEN];
    uint8_t  len;
} SomaSpan;

/* Consolidated Hippocampal-Cortical Episode & Subconscious Tension Trace */
typedef struct {
    uint16_t tokens[SOMA_MAX_SEQ_TOKENS];
    uint8_t  len;
    float    weight;
    float    armor;
    float    tension;        /* U_e in [0, 1]: live subconscious membrane potential */
    float    pacemaker_rate; /* >0 for recurring care habits (real ~45-60m scale: ~0.00035/sec) */
    float    cooldown_sec;   /* Physiological satiation refractory period after '我已经喝完了'! */
    uint8_t  pending_mouth;
    uint8_t  distilled_to_l3; /* 1 once consolidated into Layer 3 deep semantic cortex during circadian sleep */
    uint8_t  has_echo;
    uint8_t  echo_a_len;
    uint8_t  echo_phi_len;
    uint8_t  echo_b_len;
} SomaEpisode;

typedef struct {
    uint8_t  active;
    SomaSpan members[SOMA_MAX_CONCEPT_MEMS];
    uint8_t  member_count;
    float    weight;
    float    armor;
} SomaConcept;

typedef struct {
    uint8_t  active;
    uint16_t prefix[24];
    uint8_t  prefix_len;
    uint16_t bridge[32];
    uint8_t  bridge_len;
    uint16_t suffix[24];
    uint8_t  suffix_len;
    float    weight;
    float    armor;
    uint32_t hit_count;
} SomaSchema;

/* Owner Autobiographical Hippocampal Fact Engram (e.g. '平时最爱吃' -> '清蒸鲈鱼', '家里养了' -> '一只叫煤球的黑猫') */
typedef struct {
    uint8_t  active;
    uint8_t  category;     /* 0=general, 1=food_pref, 2=residence, 3=pet_family, 4=goal_work, 5=allergy */
    uint16_t pred_cols[20];
    uint8_t  pred_len;
    uint16_t val_cols[40];
    uint8_t  val_len;
    float    armor;
} SomaAutoFact;
/* Owner Value/Taboo Principle Engram (e.g. '绝不碰[套壳快钱]' / '最讨厌[冗长套话]') */
typedef struct {
    uint8_t  active;
    uint16_t taboo_span[SOMA_MAX_SPAN_LEN];
    uint8_t  span_len;
    float    armor;
    uint32_t intercept_count;
} SomaPrinciple;

/* Epistemic Curiosity Gap (Phase 5: Blindspot Unknowns & REM Dream Cross-Concept Hypotheses) */
#define SOMA_CURIOSITY_BLINDSPOT 1
#define SOMA_CURIOSITY_DREAM     2

typedef struct {
    uint8_t  active;
    uint8_t  resolved;
    uint8_t  kind;              /* 1 = blindspot unknown question, 2 = REM dream cross-concept hypothesis */
    uint16_t topic_a[32];
    uint8_t  len_a;
    uint16_t topic_b[24];
    uint8_t  len_b;
    float    voltage;           /* U_cur in [0, 1.5]: charges during sleep, fires in breathing window */
} SomaCuriosityGap;

/* Phase 6: Cortical Multi-Hop Causal Edge (supports transitive chaining A=>B=>C & L2A sibling transfer!) */
typedef struct {
    uint8_t  active;
    uint16_t cause_cols[28];
    uint8_t  cause_len;
    uint16_t effect_cols[32];
    uint8_t  effect_len;
    float    weight;
    float    armor;
    uint32_t fire_count;
} SomaCausalEdge;

/* Phase 7 (v6.0): System-2 Thalamocortical Recurrent Deliberation & World-Model Dissonance Codes */
#define SOMA_DISSONANCE_NONE          0
#define SOMA_DISSONANCE_IMPLAUSIBLE   1
#define SOMA_DISSONANCE_CONTRADICTION 2

#define SOMA_CHRONO_DEEP_NIGHT        0  /* 22:00 - 04:59: Melatonin / sleep consolidation window */
#define SOMA_CHRONO_MORNING_PEAK      1  /* 05:00 - 13:59: Cortisol / high cognitive plasticity window */
#define SOMA_CHRONO_AFTERNOON_DIP     2  /* 14:00 - 17:59: Adenosine accumulation window */
#define SOMA_CHRONO_EVENING_WIND      3  /* 18:00 - 21:59: Circadian wind-down window */

typedef struct {
    uint8_t  ticks_executed;
    uint8_t  chrono_phase;
    uint8_t  dissonance_code;
    uint8_t  active_regions_mask; /* bit0=Hipp, bit1=L2_Concept, bit2=Causal, bit3=L3_Sem, bit4=Chrono */
    float    semantic_coherence;
    float    confidence;
    uint32_t conflict_hops;
    uint32_t conflict_edges[SOMA_MAX_CAUSAL_HOPS];
} SomaSystem2Trace;

/* SOMA's Own Endogenous Personality & Owner-Mirrored Style Neuromodulators */
typedef struct {
    float owner_directness;   /* [0,1]: adapts reply crispness to owner's impatience/directness */
    float self_backbone;      /* [0,1]: resistance to sycophancy / PUA when core beliefs challenged */
    float curiosity_dopamine; /* [0,1]: rises on frontier deep tech topics, cools on small talk */
    float bond_trust;         /* [0,1]: grows with genuine shared exploration & kept promises */
} SomaPersonaState;

/* SOMA v12.0: Social Peer Mind Partition & First-Order Epistemic Belief State (Sally-Anne / ToM) */
typedef struct {
    uint8_t  active;
    uint8_t  category;        /* 1=pref, 2=dislike/taboo, 5=allergy */
    uint16_t val_cols[24];
    uint8_t  val_len;
    float    armor;
} SomaPeerTrait;

typedef struct {
    uint8_t       active;
    uint16_t      name_cols[12];
    uint8_t       name_len;
    uint8_t       is_present; /* 1 = perceptually present in room, 0 = absent (epistemic beliefs freeze!) */
    SomaPeerTrait traits[SOMA_MAX_PEER_TRAITS];
    uint8_t       trait_count;
} SomaPeerMind;

typedef struct {
    uint8_t  active;
    uint16_t obj_cols[20];
    uint8_t  obj_len;
    uint16_t real_loc_cols[20];
    uint8_t  real_loc_len;
    uint16_t peer_loc_cols[SOMA_MAX_PEERS][20];
    uint8_t  peer_loc_len[SOMA_MAX_PEERS];
} SomaTomObject;

/* Generation routing mode codes */
#define SOMA_GEN_NONE            0
#define SOMA_GEN_L1_EPISODIC     1
#define SOMA_GEN_L2_CONCEPT      2
#define SOMA_GEN_L2_SCHEMA       3
#define SOMA_GEN_L2_RESONANCE    4
#define SOMA_GEN_PRINCIPLE_GUARD 5
#define SOMA_GEN_SELF_BACKBONE   6
#define SOMA_GEN_L3_CORTEX       7

typedef struct {
    uint32_t q_offset;
    uint32_t a_offset;
    uint8_t  q_len;
    uint8_t  a_len;
    uint8_t  q_is_question;
    uint8_t  pad_flag;
    float    lex_norm;
    float    qa_coherence;
    float    sem_vec[SOMA_RI_DIM];
} SomaL3Pair;

typedef struct {
    uint32_t *pair_ids;
    uint32_t  count;
    uint32_t  capacity;
} SomaPostingList;

/* Subconscious pulse outcome codes */
#define SOMA_PULSE_SILENT        0
#define SOMA_PULSE_INHIBITED     1
#define SOMA_PULSE_SPIKED        2

/* SOMA v14.0: Native Cortical Thalamic Intent Attractors & Learnable Relational Slot Schemas */
#define SOMA_MAX_THALAMIC_PROTOS 256
#define SOMA_MAX_REL_SCHEMAS     256

#define SOMA_INTENT_NONE           0
#define SOMA_INTENT_RPE_NEG        1
#define SOMA_INTENT_RPE_POS        2
#define SOMA_INTENT_PLAN_CHAIN     3
#define SOMA_INTENT_ABDUCE_CAUSE   4
#define SOMA_INTENT_BISOCIATE      5
#define SOMA_INTENT_SAFETY_CHECK   6
#define SOMA_INTENT_STYLE_DIRECT   7
#define SOMA_INTENT_STYLE_RELAX    8
#define SOMA_INTENT_SELF_CHALLENGE 9

#define SOMA_REL_CAUSAL_STMT       1
#define SOMA_REL_CAUSAL_WHY        2
#define SOMA_REL_CAUSAL_FWD_Q      3
#define SOMA_REL_AUTOFACT_ALLERGY  4
#define SOMA_REL_AUTOFACT_DESENS   5
#define SOMA_REL_AUTOFACT_FAV      6
#define SOMA_REL_AUTOFACT_LOC      7
#define SOMA_REL_AUTOFACT_JOB      8
#define SOMA_REL_AUTOFACT_NAME     9
#define SOMA_REL_PRINCIPLE_TABOO  10
#define SOMA_REL_BISOCIATE_PAIR   11

typedef struct {
    uint8_t  active;
    uint8_t  intent_id;
    uint8_t  len;
    float    armor;
    uint16_t cols[24];
    float    sem_vec[SOMA_RI_DIM];
} SomaThalamicProto;

typedef struct {
    uint8_t  active;
    uint8_t  rel_kind;
    uint8_t  num_slots;     /* 1 or 2 */
    uint8_t  swapped_slots; /* 1 when surface order is [SLOT_B ... SLOT_A] */
    uint8_t  pre_len;
    uint8_t  mid_len;
    uint8_t  suf_len;
    float    armor;
    uint16_t pre_cols[10];
    uint16_t mid_cols[10];
    uint16_t suf_cols[10];
} SomaRelSchema;

typedef struct {
    SomaNeuron  *neurons;
    SomaTrace    traces[SOMA_MAX_TRACES];
    uint32_t     trace_count;

    float       *pred_pot;
    uint32_t    *touched_neurons;
    uint32_t     touched_count;

    float       *col_scores;
    uint16_t    *touched_cols;
    uint32_t     touched_cols_count;

    /* Column document frequency for biological habituation / specificity g(c) */
    uint32_t    *col_doc_freq;

    uint32_t     active_neurons[SOMA_CELLS_PER_COL * 4];
    uint32_t     active_count;

    /* Heap-allocated Layer 2 Hierarchical Abstraction Cortex */
    SomaEpisode *episodes;
    uint32_t     episode_count;
    SomaConcept *concepts;
    uint32_t     concept_count;
    SomaSchema    *schemas;
    uint32_t       schema_count;

    /* Dual-Personality & Autobiographical Hippocampal Cortex */
    SomaPrinciple    principles[SOMA_MAX_PRINCIPLES];
    uint32_t         principle_count;
    SomaAutoFact     autofacts[SOMA_MAX_AUTOFACTS];
    uint32_t         autofact_count;
    SomaCuriosityGap curiosity_gaps[SOMA_MAX_CURIOSITY];
    uint32_t         curiosity_count;
    int32_t          awaiting_curiosity_idx; /* >= 0 when SOMA proactively asked a curiosity question awaiting owner's natural answer */
    SomaCausalEdge   causal_edges[SOMA_MAX_CAUSAL_EDGES];
    uint32_t         causal_count;
    uint32_t         circadian_cycles;
    uint32_t         episodes_reverse_distilled;
    SomaPersonaState persona;

    /* Layer 3: Mother-Tongue Distributional Semantic & Conversational Cortex */
    float           *ri_word_vecs;     /* SOMA_MAX_COLS * SOMA_RI_DIM pristine L3 mother-tongue RRI vectors */
    float           *sdr_word_vecs;    /* SOMA_MAX_COLS * SOMA_RI_DIM idempotent plastic L1/L2+L3 SDR manifold */
    float            ri_mean_vec[SOMA_RI_DIM]; /* Cortical lateral-inhibition mean vector (isotropic centering) */
    uint64_t        *col_sdr;          /* SOMA_MAX_COLS 64-bit binary Cortical SimHash SDRs (v6.0) */
    uint32_t        *l3_feat_keys;     /* SOMA_L3_FEATS exact (c1<<16)|c2 key table (0% hash collision!) */
    uint32_t        *l3_feat_df;       /* SOMA_L3_FEATS document frequency */
    SomaPostingList *l3_postings;      /* SOMA_L3_FEATS sparse inverted cortical index */
    SomaL3Pair      *l3_pairs;         /* SOMA_L3_MAX_PAIRS distilled dialogue memories */
    uint32_t         l3_pair_count;
    uint16_t        *l3_token_pool;    /* SOMA_L3_POOL_CAP contiguous token arena */
    uint32_t         l3_pool_used;
    uint64_t         l3_postings_pruned;
    uint8_t          l3_distilled;
    float           *l3_cand_lex;      /* Persistent zero-syscall sparse L3 lexical accumulator */
    float           *l3_cand_peak_w;   /* Persistent zero-syscall sparse L3 peak-weight tracker */
    uint8_t         *l3_cand_salient;  /* Persistent zero-syscall sparse L3 salient-bigram counter */
    uint32_t        *l3_touched_pids;  /* Persistent touched candidate index stack (O(touched_n) clear!) */
    uint16_t         max_col_used;     /* Active vocabulary upper bound (eliminates idle 16k scans) */

    uint16_t     arrow_col;
    int32_t      last_gen_mode;
    int32_t      last_l2_unit_id;
    int32_t      last_spiked_ep;       /* Most recent proactively reminded episode index */
    uint8_t      awaiting_owner_turn;  /* 1 after proactive ping: NEVER double-ping until owner speaks! */

    /* Prefrontal Working-Memory Trace & L3 Refractory Ring Buffer (prevents robotic verbatim repeats!) */
    uint16_t     wm_cols[32];
    uint8_t      wm_len;
    int32_t      last_l3_pids[4];
    uint8_t      last_l3_cursor;

    /* v6.0 System-2 Thalamocortical Workspace, Circadian Chrono-Clock & Action-Outcome RPE Trace */
    int32_t          circadian_hour;    /* 0..23 real local hour (-1 = unset) */
    uint32_t         last_causal_path[SOMA_MAX_CAUSAL_HOPS];
    int32_t          last_causal_hops;
    SomaSystem2Trace last_s2_trace;

    /* v12.0 Theory-of-Mind (ToM) & Social Peer Epistemic Perspective-Taking Cortex */
    SomaPeerMind     peers[SOMA_MAX_PEERS];
    uint32_t         peer_count;
    SomaTomObject    tom_objects[SOMA_MAX_TOM_OBJECTS];
    uint32_t         tom_object_count;

    /* v13.0 Cortical Mentor Bridge & Guarded Synaptic Internalization Telemetry */
    uint32_t         mentor_consults;
    uint32_t         mentor_lessons_internalized;
    uint32_t         mentor_hallucinations_rejected;
    uint32_t         mentor_autonomous_hits;

    /* v14.0 De-Scaffolded Native Cortical Valence Field, Thalamic Router & Relational Schemas */
    float             col_valence[SOMA_MAX_COLS];
    uint8_t           col_is_negator[SOMA_MAX_COLS];
    uint8_t           valence_seeded;
    SomaThalamicProto thalamic_protos[SOMA_MAX_THALAMIC_PROTOS];
    uint32_t          thalamic_count;
    SomaRelSchema     rel_schemas[SOMA_MAX_REL_SCHEMAS];
    uint32_t          rel_schema_count;

    /* Hyperparameters */
    float        lr_potentiate;
    float        lr_depress;
    float        lr_armor;
    float        match_threshold;
    float        prune_threshold;
    float        tau0_hours;
    float        beta_armor;

    /* Telemetry */
    uint64_t     total_synapses;
    uint64_t     total_steps;
    uint64_t     synapses_born;
    uint64_t     synapses_pruned;
    float        last_surprise;
    int32_t      last_predicted_col;
} SomaBrain;

/* Lifecycle */
SomaBrain* soma_create(void);
void       soma_destroy(SomaBrain *brain);
void       soma_reset_context(SomaBrain *brain);
void       soma_set_arrow_col(SomaBrain *brain, uint16_t arrow_col);

/* Learning */
int32_t soma_observe_token(SomaBrain *brain, uint16_t col_id, int learn, float dopamine);
float   soma_learn_sequence_ex(
    SomaBrain      *brain,
    const uint16_t *cols,
    int32_t         len,
    float           dopamine,
    float           subconscious_tension,
    float           pacemaker_rate
);
float   soma_learn_sequence(
    SomaBrain      *brain,
    const uint16_t *cols,
    int32_t         len,
    float           dopamine
);

/* Prediction & Hierarchical Generation */
int32_t soma_predict_next(
    SomaBrain *brain,
    uint16_t  *out_cols,
    float     *out_scores,
    int32_t    top_k
);

int32_t soma_generate(
    SomaBrain      *brain,
    const uint16_t *prompt_cols,
    int32_t         prompt_len,
    uint16_t       *out_cols,
    int32_t         max_len,
    uint16_t        stop_col
);

int32_t soma_get_last_gen_mode(const SomaBrain *brain);
int32_t soma_get_last_l2_id(const SomaBrain *brain);

/* Pure-C Subconscious Associative Spiking & Busy-Pulse Inhibitory Gate
 * Returns SOMA_PULSE_SILENT (0), SOMA_PULSE_INHIBITED (1 - held on tip-of-tongue), or SOMA_PULSE_SPIKED (2).
 * Writes matched episode tokens into `out_cols` (up to `max_out`), returning token count in `*out_len`.
 */
int32_t soma_subconscious_pulse(
    SomaBrain      *brain,
    const uint16_t *stimulus_cols,
    int32_t         stimulus_len,
    float           inhibitory_current,
    uint16_t       *out_cols,
    int32_t         max_out,
    int32_t        *out_len,
    float          *out_voltage
);

/* Clear social turn lock whenever owner sends a message */
void soma_notify_owner_active(SomaBrain *brain);

/* Dual-Personality Cortex Operations */
int32_t soma_add_owner_principle(
    SomaBrain      *brain,
    const uint16_t *taboo_cols,
    int32_t         taboo_len,
    float           armor
);
/* Check principle conflict:
 * Returns >0 length of matched taboo span in `out_taboo_cols`.
 * Sets `*out_is_sibling = 1` if caught via emergent L2A concept-cluster sibling (e.g. taboo '冰美式' catching '热拿铁'!),
 * and writes the parent taboo into `out_parent_taboo_cols` / `*out_parent_len`.
 */
int32_t soma_check_principle_conflict(
    SomaBrain      *brain,
    const uint16_t *prompt_cols,
    int32_t         prompt_len,
    uint16_t       *out_taboo_cols,
    int32_t         max_out,
    int32_t        *out_is_sibling,
    uint16_t       *out_parent_taboo_cols,
    int32_t        *out_parent_len
);
void soma_modulate_persona(
    SomaBrain *brain,
    float      delta_directness,
    float      delta_curiosity,
    float      delta_bond
);
void soma_get_persona_state(
    const SomaBrain *brain,
    float           *out_directness,
    float           *out_backbone,
    float           *out_curiosity,
    float           *out_bond
);
uint32_t soma_get_principle_count(const SomaBrain *brain);
uint32_t soma_get_principle_item(
    const SomaBrain *brain,
    uint32_t         idx,
    uint16_t        *out_cols,
    uint32_t        *out_intercepts
);

/* Autobiographical Hippocampal Fact Memory (Declarative -> Interrogative Recall & Symbiotic Personalization) */
int32_t soma_store_autofact(
    SomaBrain      *brain,
    uint8_t         category,
    uint8_t         is_singleton,
    const uint16_t *pred_cols,
    int32_t         pred_len,
    const uint16_t *val_cols,
    int32_t         val_len,
    float           armor
);
int32_t soma_remove_autofact(
    SomaBrain      *brain,
    uint8_t         category,
    const uint16_t *cue_cols,
    int32_t         cue_len
);
int32_t soma_query_autofacts(
    const SomaBrain *brain,
    const uint16_t  *q_cols,
    int32_t          q_len,
    uint8_t          category_filter,
    uint32_t        *out_indices,
    int32_t          max_out
);
uint32_t soma_get_autofact_count(const SomaBrain *brain);
int32_t  soma_get_autofact_item(
    const SomaBrain *brain,
    uint32_t         idx,
    uint8_t         *out_category,
    uint16_t        *out_pred,
    uint8_t         *out_pred_len,
    uint16_t        *out_val,
    uint8_t         *out_val_len
);

/* Layer 3: Pure-CPU Mother-Tongue Schooling & Sleep Synaptic Distillation (Zero Backprop) */
int32_t  soma_l3_ingest_pair(
    SomaBrain      *brain,
    const uint16_t *q_cols,
    int32_t         q_len,
    const uint16_t *a_cols,
    int32_t         a_len
);
uint64_t soma_l3_sleep_distill(SomaBrain *brain);
int32_t  soma_l3_respond(
    SomaBrain      *brain,
    const uint16_t *q_cols,
    int32_t         q_len,
    uint16_t       *out_cols,
    int32_t         max_out,
    float          *out_score
);
int32_t  soma_l3_nearest_words(
    const SomaBrain *brain,
    uint16_t         query_col,
    uint16_t        *out_cols,
    float           *out_sims,
    int32_t          top_k
);
uint32_t soma_l3_get_pair_count(const SomaBrain *brain);
uint64_t soma_l3_get_pruned_postings(const SomaBrain *brain);

/* Homeostatic Negative Feedback Quenching ('好的，我已经喝完了' / '搞定了' / '别提醒了'):
 * Discharges matching (or most recently spiked) tension/pacemaker synapse and sets physiological cooldown!
 * Writes quenched episode tokens into `out_cols`/`*out_len`. Returns 1 if quenched, 0 if none matched.
 */
int32_t soma_quench_tension(
    SomaBrain      *brain,
    const uint16_t *cue_cols,
    int32_t         cue_len,
    int             cancel_forever,
    float           cooldown_sec,
    uint16_t       *out_cols,
    int32_t         max_out,
    int32_t        *out_len
);

/* Autonomous Endogenous Pacemaker Tick: advances self-charging habit synapses by `dt_sec` with thermal jitter */
int32_t soma_pacemaker_tick(
    SomaBrain *brain,
    float      dt_sec,
    float      inhibitory_current,
    uint16_t  *out_cols,
    int32_t    max_out,
    int32_t   *out_len,
    float     *out_voltage
);

/* Inspect active subconscious tension traces */
uint32_t soma_get_tension_episodes(
    const SomaBrain *brain,
    uint32_t        *out_ep_indices,
    float           *out_voltages,
    float           *out_armors,
    uint8_t         *out_pending_mouth,
    uint32_t         max_items
);
uint32_t soma_get_episode_tokens(
    const SomaBrain *brain,
    uint32_t         ep_idx,
    uint16_t        *out_tokens,
    uint32_t         max_tokens
);

/* Metabolism, REM & Phase 4/5 Autonomous Circadian Self-Evolution */
uint64_t soma_metabolic_decay(SomaBrain *brain, float hours);
uint64_t soma_rem_sleep_cycle(SomaBrain *brain, int32_t dream_rollouts, int32_t rollout_len);
void     soma_mark_episodes_distilled(SomaBrain *brain);
int32_t  soma_circadian_sleep_evolve(
    SomaBrain *brain,
    float      decay_hours,
    uint64_t  *out_pruned_synapses,
    uint64_t  *out_rem_links,
    uint32_t  *out_l3_merged,
    uint32_t  *out_curiosity_born
);
int32_t  soma_record_curiosity_blindspot(
    SomaBrain      *brain,
    const uint16_t *topic_cols,
    int32_t         topic_len,
    float           initial_voltage
);
int32_t  soma_curiosity_tick(
    SomaBrain *brain,
    float      dt_sec,
    float      inhibitory_current,
    uint8_t   *out_kind,
    uint16_t  *out_a,
    int32_t   *out_len_a,
    uint16_t  *out_b,
    int32_t   *out_len_b
);
int32_t  soma_resolve_curiosity(
    SomaBrain      *brain,
    const uint16_t *answer_cols,
    int32_t         answer_len,
    int             abort_only,
    uint8_t        *out_kind,
    uint16_t       *out_a,
    int32_t        *out_len_a,
    uint16_t       *out_b,
    int32_t        *out_len_b
);
int32_t  soma_resolve_gap_by_id(
    SomaBrain      *brain,
    uint32_t        gap_idx,
    const uint16_t *answer_cols,
    int32_t         answer_len
);
int32_t  soma_is_awaiting_curiosity(const SomaBrain *brain);
int32_t  soma_get_curiosity_item(
    const SomaBrain *brain,
    uint32_t         idx,
    uint8_t         *out_resolved,
    uint8_t         *out_kind,
    float           *out_voltage,
    uint16_t        *out_a,
    uint8_t         *out_len_a,
    uint16_t        *out_b,
    uint8_t         *out_len_b
);
uint32_t soma_get_curiosity_count(const SomaBrain *brain);
uint32_t soma_get_circadian_cycles(const SomaBrain *brain);

/* Persistence */
int soma_save(const SomaBrain *brain, const char *filepath);
int soma_load(SomaBrain *brain, const char *filepath);

/* Telemetry */
uint64_t soma_get_synapse_count(const SomaBrain *brain);
uint64_t soma_get_active_neuron_count(const SomaBrain *brain);
uint64_t soma_get_born_count(const SomaBrain *brain);
uint64_t soma_get_pruned_count(const SomaBrain *brain);
float    soma_get_last_surprise(const SomaBrain *brain);

uint32_t soma_get_concept_count(const SomaBrain *brain);
uint32_t soma_get_concept_member_count(const SomaBrain *brain, uint32_t concept_idx);
uint32_t soma_get_concept_member(
    const SomaBrain *brain,
    uint32_t         concept_idx,
    uint32_t         member_idx,
    uint16_t        *out_tokens,
    float           *out_armor
);

uint32_t soma_get_schema_count(const SomaBrain *brain);
int      soma_get_schema_info(
    const SomaBrain *brain,
    uint32_t         schema_idx,
    uint16_t        *out_prefix,
    uint8_t         *out_prefix_len,
    uint16_t        *out_bridge,
    uint8_t         *out_bridge_len,
    uint16_t        *out_suffix,
    uint8_t         *out_suffix_len,
    float           *out_armor,
    uint32_t        *out_hits
);

uint32_t soma_get_reverse_distilled_count(const SomaBrain *brain);

/* Phase 6: Pure-C Multi-Hop Causal Cortex & L2A Analogical Causal Chaining */
int32_t  soma_add_causal_edge(
    SomaBrain      *brain,
    const uint16_t *cause_cols,
    int32_t         cause_len,
    const uint16_t *effect_cols,
    int32_t         effect_len,
    float           dopamine
);
int32_t  soma_trace_causal_chain(
    SomaBrain      *brain,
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
);
uint32_t soma_get_causal_count(const SomaBrain *brain);
uint32_t soma_get_causal_used_slots(const SomaBrain *brain);
int32_t  soma_get_causal_edge(
    const SomaBrain *brain,
    uint32_t         idx,
    uint16_t        *out_cause,
    uint8_t         *out_cause_len,
    uint16_t        *out_effect,
    uint8_t         *out_effect_len,
    float           *out_armor,
    uint32_t        *out_fires
);

/* Phase 7 (SOMA v6.0): 64-Bit Cortical SDRs, System-2 Thalamocortical Loop, Cognitive Dissonance & RPE */
void     soma_rebuild_sdr_signatures(SomaBrain *brain);
float    soma_get_sdr_bit_entropy(const SomaBrain *brain);
float    soma_span_sdr_similarity(
    const SomaBrain *brain,
    const uint16_t  *a_cols,
    int32_t          a_len,
    const uint16_t  *b_cols,
    int32_t          b_len
);
void     soma_set_circadian_hour(SomaBrain *brain, int32_t hour_0_to_23);
int32_t  soma_get_circadian_hour(const SomaBrain *brain);
int32_t  soma_check_causal_dissonance(
    SomaBrain      *brain,
    const uint16_t *cause_cols,
    int32_t         cause_len,
    const uint16_t *effect_cols,
    int32_t         effect_len,
    int32_t         effect_polarity, /* -1 = harm/inhibition, +1 = benefit/enhancement, 0 = neutral */
    const int8_t   *known_edge_polarities,
    uint32_t       *out_conflict_edges,
    int32_t        *out_conflict_hops,
    float          *out_domain_coherence
);
int32_t  soma_system2_deliberate(
    SomaBrain      *brain,
    const uint16_t *query_cols,
    int32_t         query_len,
    int32_t         max_ticks,
    uint8_t        *out_ticks,
    uint8_t        *out_chrono_phase,
    uint8_t        *out_regions_mask,
    float          *out_confidence
);
int32_t  soma_apply_outcome_feedback(
    SomaBrain *brain,
    float      rpe_delta, /* >0 = helpful/confirmed, <0 = failed/refuted */
    uint32_t  *out_pruned_edges
);

/* SOMA v11.0: Pure-C11 Koestler Structural Bisociation & Cross-Domain Dream Hypothesis Engine
 * Discovers structural dualities across disconnected causal subgraphs + 128-D RRI / 64-bit SDR latent bridges,
 * optionally engraving a tentative low-armor (armor=0.18 < 0.25) Dream Conjecture subject to Dopaminergic RPE. */
int32_t  soma_bisociate_domains(
    SomaBrain      *brain,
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
);

/* SOMA v12.0: Pure-C11 Theory-of-Mind (ToM), First-Order False-Belief & Joint Social Constraint Cortex */
void     soma_tom_reset(SomaBrain *brain);
int32_t  soma_tom_upsert_peer(
    SomaBrain      *brain,
    const uint16_t *name_cols,
    int32_t         name_len,
    int32_t         is_present /* 1=present, 0=absent, -1=keep existing (default 1 on creation) */
);
int32_t  soma_tom_set_presence(
    SomaBrain      *brain,
    const uint16_t *name_cols,
    int32_t         name_len,
    int32_t         is_present
);
int32_t  soma_tom_add_peer_trait(
    SomaBrain      *brain,
    const uint16_t *name_cols,
    int32_t         name_len,
    uint8_t         category,
    const uint16_t *val_cols,
    int32_t         val_len,
    float           armor
);
int32_t  soma_tom_observe_transfer(
    SomaBrain      *brain,
    const uint16_t *actor_cols,
    int32_t         actor_len,
    const uint16_t *obj_cols,
    int32_t         obj_len,
    const uint16_t *loc_cols,
    int32_t         loc_len
);
int32_t  soma_tom_predict_search(
    const SomaBrain *brain,
    const uint16_t  *peer_cols,
    int32_t          peer_len,
    const uint16_t  *obj_cols,
    int32_t          obj_len,
    uint16_t        *out_believed_loc,
    int32_t         *out_believed_len,
    uint16_t        *out_real_loc,
    int32_t         *out_real_len,
    int32_t         *out_is_false_belief
);
int32_t  soma_tom_check_peer_conflict(
    const SomaBrain *brain,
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
);
uint32_t soma_tom_get_peer_count(const SomaBrain *brain);
int32_t  soma_tom_get_peer_info(
    const SomaBrain *brain,
    uint32_t         peer_idx,
    uint16_t        *out_name_cols,
    uint8_t         *out_name_len,
    uint8_t         *out_is_present,
    uint8_t         *out_trait_count
);
int32_t  soma_tom_get_peer_trait(
    const SomaBrain *brain,
    uint32_t         peer_idx,
    uint32_t         trait_idx,
    uint8_t         *out_category,
    uint16_t        *out_val_cols,
    uint8_t         *out_val_len
);

/* SOMA v13.0: Pure-C11 Online Mentor Synaptic Internalization, Provisional Armor & Immune Telemetry */
int32_t  soma_l3_ingest_pair_online(
    SomaBrain      *brain,
    const uint16_t *q_cols,
    int32_t         q_len,
    const uint16_t *a_cols,
    int32_t         a_len
);
int32_t  soma_bind_concept_member(
    SomaBrain      *brain,
    const uint16_t *anchor_cols,
    int32_t         anchor_len,
    const uint16_t *member_cols,
    int32_t         member_len,
    float           dopamine
);
int32_t  soma_add_mentor_causal_edge(
    SomaBrain      *brain,
    const uint16_t *cause_cols,
    int32_t         cause_len,
    const uint16_t *effect_cols,
    int32_t         effect_len,
    float           provisional_armor
);
void     soma_set_last_causal_path(
    SomaBrain      *brain,
    const uint32_t *edge_ids,
    int32_t         hops
);
void     soma_record_mentor_metrics(
    SomaBrain *brain,
    uint32_t   delta_consults,
    uint32_t   delta_internalized,
    uint32_t   delta_rejected,
    uint32_t   delta_autonomous_hits
);
void     soma_get_mentor_metrics(
    const SomaBrain *brain,
    uint32_t        *out_consults,
    uint32_t        *out_internalized,
    uint32_t        *out_rejected,
    uint32_t        *out_autonomous_hits
);

/* SOMA v14.0: Native Cortical Valence Field, Thalamic SDR Router & Learnable Relational Slot Schemas */
void     soma_mark_negator_cols(
    SomaBrain      *brain,
    const uint16_t *cols,
    int32_t         len
);
void     soma_learn_span_valence(
    SomaBrain      *brain,
    const uint16_t *cols,
    int32_t         len,
    float           valence,
    float           lr
);
void     soma_diffuse_valence_manifold(
    SomaBrain *brain,
    int32_t    steps
);
int32_t  soma_estimate_span_valence(
    const SomaBrain *brain,
    const uint16_t  *cols,
    int32_t          len,
    float           *out_score
);
int32_t  soma_thalamic_learn_proto(
    SomaBrain      *brain,
    uint8_t         intent_id,
    const uint16_t *cols,
    int32_t         len,
    float           armor
);
int32_t  soma_thalamic_route(
    const SomaBrain *brain,
    const uint16_t  *query_cols,
    int32_t          query_len,
    uint8_t         *out_intent_id,
    float           *out_score,
    float           *out_intent_scores /* optional float[12] */
);
uint32_t soma_thalamic_get_count(const SomaBrain *brain);
int32_t  soma_induce_rel_schema(
    SomaBrain      *brain,
    uint8_t         rel_kind,
    const uint16_t *sentence_cols,
    int32_t         sentence_len,
    const uint16_t *slot_a_cols,
    int32_t         slot_a_len,
    const uint16_t *slot_b_cols,
    int32_t         slot_b_len,
    float           armor
);
int32_t  soma_extract_rel_slots(
    const SomaBrain *brain,
    uint8_t          rel_kind_filter, /* 0 = any rel_kind, else exact rel_kind */
    const uint16_t  *clause_cols,
    int32_t          clause_len,
    uint8_t         *out_rel_kind,
    uint16_t        *out_slot_a,
    int32_t         *out_a_len,
    uint16_t        *out_slot_b,
    int32_t         *out_b_len,
    float           *out_confidence
);
uint32_t soma_get_rel_schema_count(const SomaBrain *brain);
uint32_t soma_get_col_df(const SomaBrain *brain, uint16_t col);
uint8_t  soma_is_valence_seeded(const SomaBrain *brain);
uint8_t  soma_is_negator_col(const SomaBrain *brain, uint16_t col);

#ifdef __cplusplus
}
#endif

#endif /* SOMA_H */
