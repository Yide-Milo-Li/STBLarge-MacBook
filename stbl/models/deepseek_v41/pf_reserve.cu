// STBL_PF_FAST's BF16 copies of the attention's rows (prefill_dense.cu ds_kv16; parts k, c, o: modes 4 and up, or STBL_PF_PARTS) live
// in pff_keep's own device buffers, outside the expert cache; the source layers' compressed rows among them grow with the history, up
// to ctx / ratio + 1 rows of head_dim BF16 values (1 GiB at a million positions with ratio 1). The load keeps that much out of the
// cache besides pff_load_reserve_gib's room (measured at a 65536-position context). 0: another model, mode 0, or none of k, c, o.
// Not a compile unit: stbl/model.cu includes it inside the anonymous namespace, last.
double ds_pf_rows_reserve_gib(const stbl_model *m) {
    if (strcmp(m->recipe->name(), "deepseek_v41")) return 0;
    const char *f = getenv("STBL_PF_FAST"), *parts = getenv("STBL_PF_PARTS"), *plain = getenv("STBL_PF_PLAIN");
    const int mode = f && f[0] ? atoi(f) : 0;
    if (mode < 1 || mode > kPfModeMax) return 0;  // (core/pf_fast.cu)
    const std::string have = parts && parts[0] ? (mode >= 3 ? parts : "") : mode >= 9 ? "kco" : mode >= 4 ? "kc" : "";  // (pff_parts)
    bool on = false;
    for (const char ch : {'k', 'c', 'o'}) on |= have.find(ch) != std::string::npos && !(plain && strchr(plain, ch));
    int r = 0;
    for (const int x : ds_of(m->c)->ratio)
        if (x > 0 && (!r || x < r)) r = x;
    if (!on || !r) return 0;
    return ((double)m->ctx / r + 1) * (double)ds_of(m->c)->head_dim * 2 / (1LL << 30);
}
