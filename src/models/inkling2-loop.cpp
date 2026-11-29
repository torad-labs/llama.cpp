#include "models.h"

int llama_model_inkling2_loop::layer_phys(int il) const {
    return il < n_phys ? il : core_start + (il - n_phys) % (core_end - core_start);
}

void llama_model_inkling2_loop::load_arch_hparams(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_hparams(ml);

    ml.get_key(LLM_KV_LOOP_START,     core_start);
    ml.get_key(LLM_KV_LOOP_END,       core_end);
    ml.get_key(LLM_KV_LOOP_COUNT,     n_passes);
    ml.get_key(LLM_KV_LOOP_GATE_RANK, gate_rank);
    ml.get_key(LLM_KV_LOOP_VARYING,   varying, false);

    n_phys = hparams.n_layer();
    const uint32_t block = hparams.attn_res_block_size;
    // a fixed loop needs at least 2 passes, a variable loop at least 1
    if (n_passes < (varying ? 1u : 2u) || !gate_rank || !core_start || core_start >= core_end || core_end > (uint32_t) n_phys ||
        core_start % block || core_end % block || hparams.n_layer_nextn) {
        throw std::runtime_error(format("inkling2_loop: invalid loop core [%u, %u) with block size %u, %u passes or gate rank %u for %d layers",
                core_start, core_end, block, n_passes, gate_rank, n_phys));
    }
    // the slots are built for the maximum pass count: the active count (LLAMA_LOOP_PASSES, or the context's setter) picks
    // how many a decode runs, and everything a run-time count stands on -- the slots, their per-layer hparams and the
    // weight aliases -- is sized here. 0: the GGUF's loop.count. A maximum under the trained count would break it.
    n_passes_max = std::max(n_passes, (uint32_t) std::max<int64_t>(0, ggml_env_int("LLAMA_LOOP_PASSES_MAX")));

    const size_t n_slot = n_phys + (size_t) (n_passes_max - 1)*(core_end - core_start);
    if (n_slot > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("inkling2_loop: %zu cache slots exceed the maximum of %d", n_slot, LLAMA_MAX_LAYERS));
    }

    // expand to the cache slots before load_tensors() allocates the layers and the memory
    hparams.n_layer_all = n_slot;
    for (int il = n_phys; il < (int) n_slot; ++il) {
        const int p = layer_phys(il);
        hparams.n_head_arr[il]        = hparams.n_head_arr[p];
        hparams.n_head_kv_arr[il]     = hparams.n_head_kv_arr[p];
        hparams.n_ff_arr[il]          = hparams.n_ff_arr[p];
        hparams.n_ff_exp_arr[il]      = hparams.n_ff_exp_arr[p];
        hparams.n_expert_used_arr[il] = hparams.n_expert_used_arr[p];
        hparams.is_swa_impl[il]       = hparams.is_swa_impl[p];
        hparams.is_recr_impl[il]      = hparams.is_recr_impl[p];
    }
}

void llama_model_inkling2_loop::load_arch_tensors(llama_model_loader & ml) {
    llama_model_inkling2::load_arch_tensors(ml);

    const int64_t n_embd = hparams.n_embd;
    const int64_t rank   = gate_rank;
    const llm_tensor down[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_DOWN,   LLM_TENSOR_LOOP_K_CTRL_DOWN,   LLM_TENSOR_LOOP_V_CTRL_DOWN,   LLM_TENSOR_LOOP_FFN_CTRL_DOWN   };
    const llm_tensor gain[LOOP_CTRL_COUNT]   = { LLM_TENSOR_LOOP_Q_CTRL_GAIN,   LLM_TENSOR_LOOP_K_CTRL_GAIN,   LLM_TENSOR_LOOP_V_CTRL_GAIN,   LLM_TENSOR_LOOP_FFN_CTRL_GAIN   };
    const llm_tensor forget[LOOP_CTRL_COUNT] = { LLM_TENSOR_LOOP_Q_CTRL_FORGET, LLM_TENSOR_LOOP_K_CTRL_FORGET, LLM_TENSOR_LOOP_V_CTRL_FORGET, LLM_TENSOR_LOOP_FFN_CTRL_FORGET };

    loop_layers.resize(core_end - core_start);
    for (uint32_t il = core_start; il < core_end; ++il) {
        auto & l = loop_layers[il - core_start];
        // the q, k, v and ffn message queries
        l.msg_query = create_tensor(tn(LLM_TENSOR_LOOP_MSG_QUERY, "weight", il), {n_embd, LOOP_CTRL_COUNT}, 0);
        for (int c = 0; c < LOOP_CTRL_COUNT; ++c) {
            l.ctrl_down[c]   = create_tensor(tn(down[c],   "weight", il), {2*n_embd, rank}, 0);
            l.ctrl_gain[c]   = create_tensor(tn(gain[c],   "weight", il), {rank, n_embd}, 0);
            l.ctrl_forget[c] = create_tensor(tn(forget[c], "weight", il), {rank, n_embd}, 0);
        }
    }
}

void llama_model_inkling2_loop::post_arch_tensors(llama_model_loader &) {
    // share the physical weights, each cache slot keeps its own KV and conv state
    for (int il = n_phys; il < (int) hparams.n_layer(); ++il) {
        layers[il] = layers[layer_phys(il)];
    }
}

std::unique_ptr<llm_graph_context> llama_model_inkling2_loop::build_arch_graph(const llm_graph_params & params) const {
    // a count the model cannot run is refused before the graph context exists: the context takes the parameters into
    // the result as it is made, and a result left holding a refused build's parameters and no inputs is one the next
    // decode with the same parameters reuses (a retained graph's slot), and computes empty
    const uint32_t passes = passes_for(params);
    return std::make_unique<graph>(params, passes);
}

uint32_t llama_model_inkling2_loop::passes_for(const llm_graph_params & params) const {
    // the model's own count unless the context set another (LLAMA_LOOP_PASSES). A count the model was not trained for
    // needs loop.varying or LLAMA_LOOP_PASSES_ANY, and the draft's layer taps read fixed slots, so they need the
    // model's own count.
    const uint32_t passes = params.loop_passes ? params.loop_passes : n_passes;
    if (passes != n_passes) {
        if (passes == 0 || passes > n_passes_max) {
            throw std::runtime_error(format("inkling2_loop: %u passes requested, the cache holds slots for %u (the model's own count: %u)",
                    passes, n_passes_max, n_passes));
        }
        if (!varying && !ggml_env_switch("LLAMA_LOOP_PASSES_ANY")) {
            throw std::runtime_error(format("inkling2_loop: %u passes requested of a fixed-loop model (loop.varying false, its own count: %u); set LLAMA_LOOP_PASSES_ANY=1 to run it untrained",
                    passes, n_passes));
        }
        if (params.layer_inp_dev) {
            throw std::runtime_error(format("inkling2_loop: the draft's layer taps read fixed cache slots, so a decode cannot run %u passes (the model's own count: %u)",
                    passes, n_passes));
        }
    }
    const int first_skipped = n_phys + (int) (passes - 1) * (core_end - core_start);
    const auto & taps = params.cparams.embeddings_layer_inp;
    for (int il = first_skipped; il < (int) hparams.n_layer() && il < (int) taps.size(); ++il) {
        if (taps[il]) {
            throw std::runtime_error(format("inkling2_loop: layer tap %d belongs to a skipped loop pass (running %u of %u allocated passes)",
                    il, passes, n_passes_max));
        }
    }
    return passes;
}

llama_model_inkling2_loop::graph::graph(const llm_graph_params & params, uint32_t passes) : llama_model_inkling2::graph(params, no_build{}) {
    const auto & m = static_cast<const llama_model_inkling2_loop &>(model);
    const int start = m.core_start;
    const int end   = m.core_end;

    auto * cur = build_inputs(params);
    std::vector<ggml_tensor *> blocks;
    for (int il = 0; il < start; ++il) {
        cur = build_layer(il, il, cur, blocks);
    }

    // every pass starts from the prelude output
    auto * prelude = cur;
    const auto prelude_blocks = blocks;
    for (uint32_t pass = 0; pass < passes; ++pass) {
        // the bank of the previous pass: its blocks after the first core block, and its output
        std::vector<ggml_tensor *> bank;
        ggml_tensor * bank_out = nullptr;
        if (pass > 0) {
            bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
            bank_out = cur;
            cur = prelude;
            blocks = prelude_blocks;
        }
        for (int ip = start; ip < end; ++ip) {
            const int il = pass == 0 ? ip : m.n_phys + (pass - 1)*(end - start) + (ip - start);
            if (pass == 0) {
                cur = build_layer(il, ip, cur, blocks);
                continue;
            }
            const auto & loop = m.loop_layers[ip - start];
            cur = build_layer(il, ip, cur, blocks, mix(bank, bank_out, loop.msg_query, il), &loop);
        }
    }

    for (int il = end; il < m.n_phys; ++il) {
        cur = build_layer(il, il, cur, blocks);
    }
    build_output(cur, blocks);
}
