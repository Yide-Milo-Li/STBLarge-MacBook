// Concurrency's types (core/conc.cu): sequence slots that share the weights and the expert cache, and a verify forward that holds
// several sequences' positions. Not a compile unit: stbl/model.cu includes it last, inside the anonymous namespace, before the models'
// STBL_PART_CONC (core/parts.h).

// A batched forward's position table: R sequences, sequence i's n[i] positions from pos[i] in columns col[i] .. col[i] + n[i] - 1
// (prefix sums), its tokens there in tokens[]; rec_par / rec_pend: its kRecurrent record parity and pending positions (core/state_list.h).
struct ConcBatch {
    int R = 0, N = 0;
    int seq[kMaxPos] = {}, pos[kMaxPos] = {}, n[kMaxPos] = {}, col[kMaxPos] = {}, rec_par[kMaxPos] = {}, rec_pend[kMaxPos] = {};
    const int *tokens = nullptr;
    void *core[kMaxPos] = {};  // sequence i's slot (core/conc.cu ConcSeq): its rollback log, for conc_undo_swap
};

// A batched forward's mid, sequence i of a recipe that logs overwrites (a sliding window's ring, core/state_list.cu state_undo): the
// live rollback log exchanged with the sequence's own; called before the sequence's steps and again after them (core/conc.cu).
void conc_undo_swap(stbl_model *m, const ConcBatch &b, int i);

// A model's part of it (its directory's conc.cu at STBL_PART_CONC), for a recipe whose graph segments (front parts 0 and 2) do not read
// the position. A slot's model state is opaque to the core (void *): what its recipe and draft head keep per sequence.
//   refuse: nullptr when this load can run batched forwards, else why not.
//   open:   the part's own scratch for this load (one per stbl_conc).
//   seq_own / seq_new: slot 0 (the load's buffers) / a new slot of ctx positions (allocated and zeroed); bytes: what seq_new allocates.
//   save / load: the live fields (what the single-sequence path reads) into the slot / from the slot. After load the slot's copy is stale
//           until the next save (vectors are swapped, not copied).
//   begin:  a batched forward's start (every slot saved): each slot's history and tokens, the forward's rows read, the embeddings.
//   layer_input / mid: layer il's steps before its front half / between its graph segments (front part 1), per sequence.
//   end:    after the recipe's final_hidden: what each slot's draft head reads of its positions.
//   round:  a batched round's draft starts (true) / ends (false): the single round's per-forward state that several drafts would
//           overwrite turned off (Qwen: the early n-gram reads).
struct ConcOps {
    const char *(*refuse)(stbl_model *m);
    void *(*open)(stbl_model *m);
    void *(*seq_own)(stbl_model *m);
    void *(*seq_new)(stbl_model *m, int ctx);
    size_t (*seq_bytes)(const stbl_model *m, int ctx);
    void (*save)(stbl_model *m, void *seq);
    void (*load)(stbl_model *m, void *seq);
    void (*begin)(stbl_model *m, void *ctx, void *const *seqs, const ConcBatch &b);
    void (*layer_input)(stbl_model *m, int il, void *ctx, void *const *seqs, const ConcBatch &b);
    void (*mid)(stbl_model *m, int il, void *ctx, void *const *seqs, const ConcBatch &b);
    void (*end)(stbl_model *m, void *ctx, void *const *seqs, const ConcBatch &b);
    void (*round)(stbl_model *m, void *ctx, bool batched);
    // stbl_close (core/conc.cu conc_free): a slot's and the part's host objects deleted, given what seq_own / seq_new / open returned
    // (or null); their device buffers are the model's in the ledger (core/close_ledger.h), freed after this
    void (*seq_free)(void *seq);
    void (*close)(void *ctx);
};

struct ConcEntry {
    const char *model_type;
    const ConcOps *ops;
};
