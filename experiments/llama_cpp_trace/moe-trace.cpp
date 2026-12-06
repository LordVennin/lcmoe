// Records which experts every token selects at every layer, through llama.cpp's
// public eval callback (no change to llama.cpp itself).
//
//   llama-moe-trace -m model.gguf -f prompts.txt -ngl 999 -c 512
//   env LCMOE_OUT=trace.bin   output file (default moe_trace.bin)
//   env LCMOE_MAX_TOKENS=256  tokens kept per prompt
//
// prompts.txt holds prompts separated by a line "<<<LCMOE-PROMPT>>>".
// Output: records of int32 {prompt, layer, k, n_tokens} followed by
// int32[k * n_tokens] expert ids (token-major), from the "ffn_moe_argsort"
// node: the first k entries of each token's descending sort are its experts.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml-backend.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct trace_state {
    FILE * out = nullptr;
    int32_t prompt = 0;
    int32_t k = 0;
    long records = 0;
    std::vector<int32_t> buf, sel;
};

static bool trace_cb(struct ggml_tensor * t, bool ask, void * user) {
    static const char * tag = "ffn_moe_argsort-";
    const bool want = strncmp(t->name, tag, strlen(tag)) == 0;
    if (ask) {
        return want;
    }
    if (!want) {
        return true;
    }
    auto * st = (trace_state *) user;
    const int32_t layer = atoi(t->name + strlen(tag));
    const int64_t n_expert = t->ne[0], n_tokens = t->ne[1];
    GGML_ASSERT(t->type == GGML_TYPE_I32);
    st->buf.resize(n_expert * n_tokens);
    ggml_backend_tensor_get(t, st->buf.data(), 0, ggml_nbytes(t));
    st->sel.resize(st->k * n_tokens);
    for (int64_t i = 0; i < n_tokens; i++) {
        memcpy(&st->sel[i * st->k], &st->buf[i * n_expert], st->k * sizeof(int32_t));
    }
    const int32_t hdr[4] = { st->prompt, layer, st->k, (int32_t) n_tokens };
    fwrite(hdr, sizeof(int32_t), 4, st->out);
    fwrite(st->sel.data(), sizeof(int32_t), st->sel.size(), st->out);
    st->records++;
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    trace_state st;
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    const char * out_path = getenv("LCMOE_OUT") ? getenv("LCMOE_OUT") : "moe_trace.bin";
    const size_t max_tokens = getenv("LCMOE_MAX_TOKENS") ? atoi(getenv("LCMOE_MAX_TOKENS")) : 256;

    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = trace_cb;
    params.cb_eval_user_data = &st;
    params.warmup = false;

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        LOG_ERR("failed to init\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const bool add_bos = llama_vocab_get_add_bos(vocab);

    std::vector<std::string> prompts;
    {
        const std::string sep = "\n<<<LCMOE-PROMPT>>>\n";
        size_t pos = 0, next;
        while ((next = params.prompt.find(sep, pos)) != std::string::npos) {
            prompts.push_back(params.prompt.substr(pos, next - pos));
            pos = next + sep.size();
        }
        if (pos < params.prompt.size()) {
            prompts.push_back(params.prompt.substr(pos));
        }
    }
    st.out = fopen(out_path, "wb");
    if (!st.out) {
        LOG_ERR("cannot open %s\n", out_path);
        return 1;
    }
    // k is not in the public API: read it from the model metadata
    {
        char arch[64] = {0}, val[64] = {0};
        llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
        std::string key = std::string(arch) + ".expert_used_count";
        if (llama_model_meta_val_str(model, key.c_str(), val, sizeof(val)) < 0) {
            LOG_ERR("no %s in model metadata\n", key.c_str());
            return 1;
        }
        st.k = atoi(val);
    }
    LOG_INF("%zu prompts, k = %d, max %zu tokens each -> %s\n", prompts.size(), st.k, max_tokens, out_path);

    for (size_t p = 0; p < prompts.size(); p++) {
        std::vector<llama_token> tokens = common_tokenize(ctx, prompts[p], add_bos, true);
        if (tokens.size() > max_tokens) {
            tokens.resize(max_tokens);
        }
        st.prompt = (int32_t) p;
        llama_memory_clear(llama_get_memory(ctx), true);
        common_batch batch = common_batch_get_one(ctx, tokens);
        for (int32_t i = 0; i < batch.size(); i++) {
            batch.set_output(i, true); // otherwise the last layer is computed for the last token only
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            LOG_ERR("failed to eval prompt %zu\n", p);
            return 1;
        }
        if (p % 10 == 0) {
            LOG_INF("prompt %zu/%zu, %zu tokens, %ld records\n", p + 1, prompts.size(), tokens.size(), st.records);
        }
    }
    fclose(st.out);
    llama_perf_context_print(ctx);
    llama_backend_free();
    return 0;
}
