#ifndef SOMA_GENESIS_H
#define SOMA_GENESIS_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * SOMA-Genesis (v7.0): Zero-Scaffold Pure-C11 Predictive Coding,
 * Unsupervised Morphological/Syntactic Emergence & Active Inference Kernel.
 *
 * STRICT INVARIANT: 0 hardcoded human words, 0 regexes, 0 string templates.
 * Every word chunk, syntactic role, grammar skeleton, causal credit weight,
 * and generated sentence emerges purely from integer spike streams & rewards.
 * ========================================================================= */

#define GEN_PAD               0
#define GEN_BOS               1
#define GEN_EOS               2
#define GEN_SEP               3
#define GEN_FIRST_RAW         4

#define GEN_RAW_MAX           8192
#define GEN_MAX_CHUNKS        4096
#define GEN_TOTAL_SYMS        (GEN_RAW_MAX + GEN_MAX_CHUNKS)

#define GEN_MAX_CHUNK_LEN     8
#define GEN_NGRAM_SLOTS       262144
#define GEN_POS_DIM           64
#define GEN_MAX_ROLES         256
#define GEN_MAX_SKELETONS     512
#define GEN_MAX_SKEL_LEN      28
#define GEN_MAX_SEQ_LEN       160
#define GEN_MAX_CONJUNCTS     1024
#define GEN_MAX_CONJ_ARITY    4
#define GEN_SUBSET_OBS_SLOTS  4096
#define GEN_WM_SLOTS          16
#define GEN_MAX_SKILLS        64
#define GEN_MAX_SKILL_STEPS   8

/* Response generation modes (emergent dynamics diagnostics) */
#define GEN_MODE_SILENT             0
#define GEN_MODE_PREDICTIVE_DIRECT  1
#define GEN_MODE_FREE_ENERGY_PLAN   2
#define GEN_MODE_CAUSAL_PROJECTION  3
#define GEN_MODE_EPISTEMIC_INQUIRY  4

typedef struct {
    uint32_t target;
    float    weight;
    uint32_t count;
} GenSynapse;

typedef struct {
    GenSynapse *edges;
    uint32_t    count;
    uint32_t    capacity;
    uint32_t    total_obs;
} GenNode;

/* Open-addressed contiguous n-gram assembly for surprise-trough word discovery */
typedef struct {
    uint64_t key_hash;
    uint16_t tokens[GEN_MAX_CHUNK_LEN];
    uint8_t  len;
    uint8_t  promoted;
    uint32_t count;
    uint64_t left_mask;
    uint64_t right_mask;
} GenNgramSlot;

/* Layer-2 Emergent Macro-Column (unsupervised multi-character word/chunk neuron) */
typedef struct {
    uint8_t  active;
    uint8_t  len;
    uint16_t tokens[GEN_MAX_CHUNK_LEN];
    uint32_t freq;
    float    cohesion_pmi;
    float    boundary_variety;
} GenChunk;

/* Layer-3 Emergent Syntactic Equivalence Role (unsupervised proto-POS cluster) */
typedef struct {
    uint8_t  active;
    uint32_t member_count;
    float    centroid[GEN_POS_DIM];
} GenRole;

/* Slot element inside an emergent cortical discourse skeleton */
typedef struct {
    uint8_t  is_anchor;     /* 1 = emergent high-entropy functional operator, 0 = abstract syntactic role slot */
    int8_t   slot_polarity; /* -1 = aversive state slot, 0 = neutral/cause slot, +1 = homeostatic relief slot */
    uint16_t sym_or_role;
} GenSkelItem;

/* Emergent discourse skeleton induced from segmented macro-column episodes */
typedef struct {
    uint8_t     active;
    uint8_t     len;
    uint8_t     valence_regime; /* 0 = neutral/causal, 1 = hazard->remedy guard, 2 = positive/allow, 3 = epistemic inquiry */
    uint32_t    support_count;
    float       score;
    GenSkelItem items[GEN_MAX_SKEL_LEN];
} GenSkeleton;

/* Layer-4B Dendritic NMDA Coincidence Interneuron (k-ary Nonlinear Configural AND-Gate: syms[0..arity-1] -> target) */
typedef struct {
    uint8_t  active;
    uint8_t  arity;                      /* 2..GEN_MAX_CONJ_ARITY */
    uint16_t syms[GEN_MAX_CONJ_ARITY];   /* canonical sorted order: syms[0] < syms[1] < ... */
    uint16_t target;
    float    weight;
    uint32_t count;
} GenConjunct;

/* Layer-5 Cerebellar Procedural Macro-Skill Neuron (Hierarchical Option Abstraction: steps[0..step_count-1] => post_goal) */
typedef struct {
    uint8_t  active;
    uint8_t  step_count;
    uint8_t  pre_count;
    uint16_t pre_syms[4];                /* True external NMDA preconditions not produced internally */
    uint16_t steps[GEN_MAX_SKILL_STEPS]; /* Compiled primitive macro-action sequence */
    uint16_t post_goal;                  /* Terminal postcondition state unlocked */
    float    cached_value;
    uint32_t invocations;
} GenProceduralSkill;

/* Telemetry snapshot for Active Inference & Emergence phase transitions */
typedef struct {
    float    rolling_free_energy;
    float    initial_free_energy;
    uint32_t raw_vocab_seen;
    uint32_t emergent_chunks;
    uint32_t emergent_roles;
    uint32_t emergent_skeletons;
    uint32_t world_causal_synapses;
    uint32_t world_inhibitory_synapses;
    uint32_t world_conjunctive_synapses;
    uint32_t world_higher_order_synapses; /* arity >= 3 k-ary dendritic triad/tetrad interneurons */
    uint32_t procedural_skills;           /* Crystallized hierarchical cerebellar macro-skills */
    uint32_t working_memory_active;
    uint32_t total_experiences;
    uint32_t sleep_cycles;
    int32_t  last_mode;
    float    last_expected_free_energy;
    float    last_pragmatic_risk;
    float    last_epistemic_gain;
    uint16_t last_rollout_syms[8];
    uint8_t  last_rollout_count;
    uint16_t last_chosen_action;
} GenTelemetry;

typedef struct SomaGenesis SomaGenesis;

/* Lifecycle & Fast Binary Checkpointing (Stage-1 Base Cognition -> Stage-2 Individual Forking) */
SomaGenesis* soma_genesis_create(void);
void         soma_genesis_destroy(SomaGenesis *g);
int32_t      soma_genesis_save(const SomaGenesis *g, const char *filepath);
int32_t      soma_genesis_load(SomaGenesis *g, const char *filepath);

/* Phase 1: Observe raw unsegmented character stream (updates L1 predictive error, Free Energy & n-gram surprise table) */
float soma_genesis_observe_raw(
    SomaGenesis    *g,
    const uint16_t *raw_cols,
    int32_t         len
);

/* Phase 2: Unsupervised Morphological Neurogenesis (promotes surprise-trough + high-boundary-variety n-grams into Macro-Columns) */
int32_t soma_genesis_induce_morphology(
    SomaGenesis *g,
    uint32_t     min_freq,
    float        min_cohesion
);

/* Segment any raw symbol stream into emergent Macro-Columns (greedy maximal cohesion segmentation) */
int32_t soma_genesis_segment(
    const SomaGenesis *g,
    const uint16_t    *raw_cols,
    int32_t            raw_len,
    uint16_t          *out_macro_syms,
    int32_t            max_out
);

/* Expand a Macro-Column sequence back into raw sensory symbols */
int32_t soma_genesis_expand(
    const SomaGenesis *g,
    const uint16_t    *macro_syms,
    int32_t            macro_len,
    uint16_t          *out_raw_cols,
    int32_t            max_out
);

/* Phase 3: Experience-Driven Predictive World-Model & Syntactic Plasticity
 * - Learns L2 macro-sequence transitions, 64-D left/right syntactic signatures, and Rao-Ballard world transitions (with Kamin blocking!)
 * - `Has GEN_SEP`: tokens before GEN_SEP act as conditioning state/action X_t; tokens after GEN_SEP act as outcome/utterance Y_{t+1}
 * - `valence` in [-1.0, +1.0]: interoceptive homeostatic feedback (-1 = pain/hazard, +1 = comfort/relief, 0 = neutral)
 * - `is_interrogative`: 1 if utterance carries rising-intonation / epistemic-inquiry marker (learned purely as structural signal)
 */
void soma_genesis_experience_episode(
    SomaGenesis    *g,
    const uint16_t *raw_cols,
    int32_t         raw_len,
    float           valence,
    int32_t         is_interrogative
);

/* Consolidate emergent syntactic Role Clusters (proto-POS) and abstract Anchor-Role Grammar Skeletons */
int32_t soma_genesis_consolidate_syntax(SomaGenesis *g);

/* Autonomous REM Sleep Dreaming & Homeostatic Pruning:
 * Prunes transient 1-off n-gram noise, replays high-surprise episodes, sharpens causal/inhibitory weights,
 * and re-consolidates emergent syntactic roles & skeletons. Returns total pruned + consolidated items. */
int32_t soma_genesis_sleep_dream(SomaGenesis *g, uint32_t dream_rollouts);

/* Direct embodied environment transition step: (state_syms, action_sym) -> outcome_syms + homeostatic reward
 * Simultaneously updates Rao-Ballard predictive world model AND naive Hebbian baseline for scientific comparison! */
float soma_genesis_env_step(
    SomaGenesis    *g,
    const uint16_t *state_raw,
    int32_t         state_len,
    const uint16_t *action_raw,
    int32_t         action_len,
    const uint16_t *outcome_raw,
    int32_t         outcome_len,
    float           valence
);

/* Active Inference Action Selection in Embodied Arena:
 * Evaluates candidate actions (action_bank packed by GEN_SEP) under current state,
 * returning index of action minimizing Expected Free Energy G(a) = Risk(a) - gamma * EpistemicEntropy(a)! */
int32_t soma_genesis_select_action(
    SomaGenesis    *g,
    const uint16_t *state_raw,
    int32_t         state_len,
    const uint16_t *actions_packed_raw,
    int32_t         actions_packed_len,
    float           epistemic_gamma,
    float          *out_best_G
);

/* Pure-C Zero-Scaffold Response Synthesis:
 * Parses stimulus into Macro-Columns -> Runs 3-hop Predictive Rollout & Expected Free Energy minimization ->
 * Generates novel multi-concept response purely via C Broca Attractor + Inhibition-of-Return dynamics! */
int32_t soma_genesis_respond(
    SomaGenesis    *g,
    const uint16_t *stimulus_raw,
    int32_t         stimulus_len,
    float           epistemic_gamma,
    uint16_t       *out_response_raw,
    int32_t         max_out
);

/* Inspection & Scientific Verification Exports */
void    soma_genesis_get_telemetry(const SomaGenesis *g, GenTelemetry *out_t);
int32_t soma_genesis_get_chunk_info(
    const SomaGenesis *g,
    int32_t            chunk_idx,
    uint16_t          *out_raw_tokens,
    int32_t            max_toks,
    uint32_t          *out_freq,
    float             *out_pmi,
    int32_t           *out_role_id,
    float             *out_valence
);
int32_t soma_genesis_get_role_members(
    const SomaGenesis *g,
    int32_t            role_id,
    uint16_t          *out_macro_syms,
    int32_t            max_members
);
int32_t soma_genesis_get_operators(
    const SomaGenesis *g,
    uint16_t          *out_macro_syms,
    int32_t            max_ops
);
float   soma_genesis_query_world_weight(
    const SomaGenesis *g,
    const uint16_t    *cause_raw,
    int32_t            cause_len,
    const uint16_t    *effect_raw,
    int32_t            effect_len,
    int32_t            use_hebbian_baseline
);
void    soma_genesis_reset_wm(SomaGenesis *g);
int32_t soma_genesis_snapshot_wm(
    const SomaGenesis *g,
    uint16_t          *out_syms,
    float             *out_strength,
    int32_t            max_slots
);
void    soma_genesis_restore_wm(
    SomaGenesis       *g,
    const uint16_t    *syms,
    const float       *strength,
    int32_t            count
);
float   soma_genesis_query_conjunctive_weight(
    const SomaGenesis *g,
    const uint16_t    *cause_a_raw,
    int32_t            len_a,
    const uint16_t    *cause_b_raw,
    int32_t            len_b,
    const uint16_t    *effect_raw,
    int32_t            effect_len
);

/* Query k-ary (2 <= k <= 4) nonlinear NMDA coincidence weight (causes_packed_raw separated by GEN_SEP) */
float   soma_genesis_query_kary_weight(
    const SomaGenesis *g,
    const uint16_t    *causes_packed_raw,
    int32_t            causes_packed_len,
    const uint16_t    *effect_raw,
    int32_t            effect_len
);

/* Multi-Step Goal-Directed Precondition Chaining Planner (backward subgoal potential + forward cumulative-state beam search) */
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
);

/* Counterfactual Abductive Root-Cause Diagnosis (backward Bayesian hypothesis search over unary & k-ary NMDA graphs) */
int32_t soma_genesis_abduce(
    SomaGenesis    *g,
    const uint16_t *observed_effect_raw,
    int32_t         effect_len,
    const uint16_t *known_context_raw,
    int32_t         context_len,
    uint16_t       *out_abduced_raw,
    int32_t         max_out,
    float          *out_posterior_conf
);

/* SOMA v11.0: Cross-Subgraph Topological Isomorphism & REM Dream Hypothesis Synthesis (0 hardcoded words/templates)
 * Discovers an unshielded causal bottleneck (x -> m1 -> h1_neg) and grafts an inhibitory regulator (s2 -| m2)
 * from a causally disconnected subgraph sharing isomorphic mediator topology. Packs [x | m1 | h1 | s2 | m2] into out_hypothesis_raw. */
int32_t soma_genesis_dream_invent(
    SomaGenesis    *g,
    const uint16_t *focus_raw,
    int32_t         focus_len,
    int32_t         commit_hypothesis,
    uint16_t       *out_hypothesis_raw,
    int32_t         max_out,
    float          *out_bisociation_score
);

/* SOMA v12.0: Cerebellar Procedural Macro-Skill Crystallization & Hierarchical Deep Option Planning */
int32_t soma_genesis_compile_skill(
    SomaGenesis    *g,
    const uint16_t *init_state_raw,
    int32_t         init_state_len,
    const uint16_t *goal_state_raw,
    int32_t         goal_state_len
);
uint32_t soma_genesis_get_skill_count(const SomaGenesis *g);
int32_t  soma_genesis_get_skill_info(
    const SomaGenesis *g,
    int32_t            skill_idx,
    uint16_t          *out_skill_raw,
    int32_t            max_out,
    uint32_t          *out_step_count,
    uint32_t          *out_invocations,
    float             *out_cached_value
);

#ifdef __cplusplus
}
#endif

#endif /* SOMA_GENESIS_H */
