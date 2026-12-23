// DeepSeek-V4.1 vision C API entry points (included by stbl/model.cu at STBL_PART_API inside extern "C").

static bool dsv_is_model(const stbl_model *m) {
    return m && m->recipe && m->rs && dynamic_cast<const DsRecipe *>(m->recipe.get()) != nullptr;
}

int stbl_dsv_has_vision(const stbl_model *m) {
    if (!dsv_is_model(m)) return 0;
    return (ds_of(m)->vis_cfg.enabled && ds_vision_compiled()) ? 1 : 0;
}

int stbl_dsv_encode(stbl_model *m, const float *patches_f32, int n_vit_h, int n_vit_w,
                    const int *types, int n_span, uint16_t *out_bf16) {
    try {
        if (!dsv_is_model(m))
            throw std::runtime_error("deepseek_v41 vision: model is not deepseek_v41");
        DsState *ds = ds_of(m);
        if (!ds->vis_cfg.enabled)
            throw std::runtime_error("deepseek_v41 vision: disabled or checkpoint has no valid vision config/weights");
        if (!patches_f32 || !types || !out_bf16)
            throw std::runtime_error("deepseek_v41 vision: null buffer");
        if (!ds->vision) {
            ds->vision = ds_vision_create(m->f, ds->vis_cfg, m->st);
        }
        ds_vision_encode_span(ds->vision, patches_f32, n_vit_h, n_vit_w, types, n_span, out_bf16, m->st);
        return 0;
    } catch (const std::exception &e) {
        if (m) m->err = e.what();
        return -1;
    }
}

int stbl_dsv_prefill(stbl_model *m, const int *tokens, int n, const uint16_t *img_embeds,
                     const int *img_pos, int n_img, float *logits) {
    struct InPrefill {
        InPrefill() { g_io.prefill = 1; }
        ~InPrefill() { g_io.prefill = 0; }
    } in_prefill;
    try {
        if (n_img > 0 && !dsv_is_model(m))
            throw std::runtime_error("deepseek_v41 vision: model is not deepseek_v41");
        if (n_img > 0 && !ds_of(m)->vis_cfg.enabled)
            throw std::runtime_error("deepseek_v41 vision: off (STBL_VISION=0, or no valid vision config or bias_vl in the checkpoint); "
                                     "image positions are not taken");
        if (m->mg) mg_poll(m);
        seq_ready(m);
        seq_checks(m, tokens, n, 1 << 30);
        // the screens' candidate counts: sampling reads the last forward's, stbl_head_screen_stats and the close's lines all of them;
        // past 4096 they start over here, so their memory does not grow with the requests served
        if (m->hs_counts.size() > 4096) m->hs_counts.clear();
        if (m->dh.counts.size() > 4096) m->dh.counts.clear();
        ev_long_set(m, false);
        int r = 0;
        seq_forward(m, [&] { r = prefill_vl(m, tokens, n, img_embeds, img_pos, n_img, logits); });
        m->ev_long_from = m->pos;
        return r;
    } catch (const std::exception &e) {
        if (m) m->err = e.what();
        return -1;
    }
}
