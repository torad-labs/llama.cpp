#include "server-context.h"
#include "server-known-prompt.h"
#include "../src/llama-step-future.h"

#include "ggml.h"

#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <mutex>
#include <set>
#include <thread>

// Drive the same queue handoff used while the server's submitted step is outstanding. While the fourth rank is pending the
// queue serves only what cannot touch live state (a cancel is recorded) and declines the rest. The known-prompt
// description of what arrived is built at ordinary ingress once the step is done, never during the wait.
static void test_queue_declines_during_pending_rank_and_prepares_after() {
    server_queue queue;
    server_known_prompt_batch next;
    next.setup(2);
    std::mutex mutex;
    std::condition_variable changed;
    bool committed = false;
    int submitted = 0;
    int declined = 0;
    int builds = 0;
    int calls = 0;
    const int32_t tokens[] = {1, 2, 3, 4};
    const std::vector<float> logits{0.0f, 1.0f, 2.0f, 3.0f};
    llama_step_executor executor(1);
    llama_step_id active{};

    queue.on_new_task([&](server_task && task, bool yielding) {
        if (yielding) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                GGML_ASSERT(!committed && submitted == 1);
                GGML_ASSERT(builds == 0 && "nothing is prepared while the step is outstanding");
                ++declined;
            }
            changed.notify_one();
            return false;
        }
        if (task.type == SERVER_TASK_TYPE_CANCEL) {
            next.cancel(task.id_target);
            return true;
        }
        next.add({task.id, task.id_slot, (uint64_t) task.id, 0}, tokens, 4, 16, false);
        ++builds;
        return true;
    });

    queue.on_update_slots([&] {
        if (++calls == 2) {
            // Ordinary ingress after the step: the canceled request was removed from the queue before it was offered
            // again, and the other two arrivals were described once each.
            GGML_ASSERT(committed && submitted == 1 && builds == 2);
            GGML_ASSERT(!next.find({11, 1, 11, 0}));
            GGML_ASSERT(!next.find({12, 1, 11, 0}));
            GGML_ASSERT(next.find({12, 1, 12, 0}));
            GGML_ASSERT(!next.take({13, 2, 13, 1})); // changed committed offset
            GGML_ASSERT(!next.take({13, 2, 13, 0, 1})); // replay at the same offset
            const auto survivor = next.take({13, 2, 13, 0});
            GGML_ASSERT(survivor && survivor->end == 4 && survivor->valid);
            GGML_ASSERT(!next.take({13, 2, 13, 0}));
            queue.terminate();
            return false;
        }

        llama_step_plan plan;
        plan.output_kind       = LLAMA_STEP_OUTPUT_FULL_LOGITS;
        plan.n_tokens          = 1;
        plan.n_outputs         = 1;
        plan.n_vocab           = 4;
        plan.n_ranks           = 4;
        plan.h2d_rank_mask     = 0xf;
        plan.compute_rank_mask = 0xf;
        plan.readback_rank_mask = 0xf;

        const auto staged = executor.stage(plan);
        GGML_ASSERT(staged);
        auto issued = executor.submit(staged.value());
        GGML_ASSERT(issued);
        GGML_ASSERT(executor.mark_h2d_complete(staged.value()) == LLAMA_STEP_ERR_NONE);
        for (uint32_t rank = 0; rank < 3; ++rank) {
            GGML_ASSERT(executor.on_rank_compute_complete(staged.value(), rank, true) == LLAMA_STEP_ERR_NONE);
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            active = staged.value();
            ++submitted;
        }
        changed.notify_one();
        queue.yield_to_queue([&] {
            auto result = issued.value().await_host();
            GGML_ASSERT(result);
            const float * row = result.value().full_logits_row(0);
            GGML_ASSERT(row && row[3] == 3.0f);
        });
        committed = true;
        GGML_ASSERT(builds == 0 && declined == 4);
        return false; // the declined tasks are offered again before the next call
    });

    std::thread serving([&] { queue.start_loop(); });
    // Wait until the execution owner has entered the held step, before injecting HTTP work.
    {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return submitted == 1; });
    }
    server_task b(SERVER_TASK_TYPE_COMPLETION);
    b.id = 11;
    b.id_slot = 1;
    queue.post(std::move(b));
    server_task cancel(SERVER_TASK_TYPE_CANCEL);
    cancel.id = 14;
    cancel.id_target = 11;
    // A cancellation of an arrival the queue already set aside removes it before it is offered again.
    {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return declined == 1; });
    }
    queue.post(std::move(cancel));
    server_task c(SERVER_TASK_TYPE_COMPLETION);
    c.id = 13;
    c.id_slot = 2;
    queue.post(std::move(c));
    server_task replacement(SERVER_TASK_TYPE_COMPLETION);
    replacement.id = 12;
    replacement.id_slot = 1;
    queue.post(std::move(replacement));
    {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return declined == 4; });
        GGML_ASSERT(!committed && submitted == 1 && builds == 0);
        GGML_ASSERT(executor.state(active) == LLAMA_STEP_STATE_H2D_COMPLETE);
        GGML_ASSERT(executor.active_host_lease_count(active) == 0);
    }

    GGML_ASSERT(executor.on_rank_compute_complete(active, 3, true) == LLAMA_STEP_ERR_NONE);
    llama_step_host_payload payload;
    payload.n_vocab         = 4;
    payload.n_rows          = 1;
    payload.full_logits     = logits.data();
    payload.full_logits_cap = logits.size();
    GGML_ASSERT(executor.mark_readback_ready(active, std::move(payload)) == LLAMA_STEP_ERR_NONE);
    serving.join();
}

struct hold_readback {
    std::mutex mutex;
    std::condition_variable changed;
    unsigned seen = 0;
    unsigned hold_at = 0;
    llama_step_id held{};
    bool released = false;
    bool terminal = false;

    void arm(unsigned after = 2) {
        std::lock_guard<std::mutex> lock(mutex);
        hold_at = seen + after; // prompt output, then first verification
        held = {};
        released = false;
        terminal = false;
    }

    void request_finished() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            terminal = true;
        }
        changed.notify_all();
    }

    void observe(llama_step_id step) {
        std::unique_lock<std::mutex> lock(mutex);
        if (++seen == hold_at) {
            held = step;
            changed.notify_all();
            changed.wait(lock, [&] { return released; });
        }
    }

    llama_step_id wait() {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return held.valid() || terminal; });
        GGML_ASSERT(held.valid() && "request terminated before readback could be held");
        return held;
    }

    void open() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            released = true;
        }
        changed.notify_all();
    }
};

struct live_server {
    server_context context;
    std::thread worker;

    explicit live_server(const char * model, hold_readback * hold = nullptr, bool cache = false) {
        common_params params;
        params.model.path = model;
        params.n_gpu_layers = 0;
        params.n_parallel = 2;
        params.n_ctx = cache ? 512 : 128;
        params.n_batch = params.n_ubatch = 32;
        params.cpuparams.n_threads = params.cpuparams_batch.n_threads = 1;
        if (cache) {
            params.kv_unified = true;
            params.cache_idle_slots = false;
            params.cache_ram_mib = 32;
            params.cache_ram_explicit = true;
        }
        if (hold && !cache) {
            params.speculative.types = {COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE};
            params.speculative.ngram_simple.size_n = 2;
            params.speculative.ngram_simple.size_m = 3;
        }
        GGML_ASSERT(context.load_model(params));
        if (hold) {
            auto * target = context.get_llama_context();
            llama_synchronize(target);
            llama_context_set_readback_hook_for_test(target, [hold](llama_step_id step) { hold->observe(step); });
        }
        worker = std::thread([this] { context.start_loop(); });
    }

    ~live_server() {
        context.terminate();
        worker.join();
    }
};

static server_task make_completion(server_response_reader & reader, int slot, const llama_tokens & prompt,
        const llama_tokens & grammar_tokens, const std::string & stop, int n_predict) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.id_slot = slot;
    task.tokens = server_tokens(prompt, false);
    task.params.return_tokens = true;
    task.params.n_predict = n_predict;
    task.params.sampling.seed = 42;
    task.params.sampling.temp = 0.0f;
    std::string grammar = "root ::=";
    for (const auto id : grammar_tokens) {
        grammar += " <[" + std::to_string(id) + "]>";
    }
    task.params.sampling.grammar = {COMMON_GRAMMAR_TYPE_USER, std::move(grammar)};
    if (!stop.empty()) {
        task.params.antiprompt = {stop};
    }
    return task;
}

static server_task_result_ptr completed(server_response_reader & reader) {
    auto reply = reader.wait_for_all([] { return false; });
    GGML_ASSERT(!reply.is_terminated && !reply.error && reply.results.size() == 1);
    return std::move(reply.results.front());
}

static json live_slots(server_context & context) {
    auto reader = context.get_response_reader();
    server_task task(SERVER_TASK_TYPE_SLOT_GET);
    task.id = reader.get_new_id();
    reader.post_task(std::move(task));
    const auto reply = completed(reader);
    const auto * slots = dynamic_cast<const server_task_result_slots *>(reply.get());
    GGML_ASSERT(slots && slots->slots_data.size() == 2);
    return slots->slots_data;
}

// The grammar chooses X,Y,Z. The prompt teaches the real n-gram drafter Y,W,V.
// The recurrent target must restore its checkpoint to discard W and V.
static void test_live_replay_stop_and_reuse(const char * model) {
    const llama_tokens prompt{5, 10, 40, 41, 70, 71, 12, 13, 10};
    const llama_tokens grammar{40, 41, 42, 43};
    const llama_tokens other_prompt{22, 23, 24, 25, 26, 27};
    const llama_tokens other_grammar{50, 51};
    std::string stop;
    server_task_result_ptr expected;
    {
        live_server plain(model);
        const auto * vocab = llama_model_get_vocab(llama_get_model(plain.context.get_llama_context()));
        stop = common_token_to_piece(vocab, 41) + common_token_to_piece(vocab, 42);
        GGML_ASSERT(!stop.empty());
        auto reader = plain.context.get_response_reader();
        reader.post_task(make_completion(reader, 0, prompt, grammar, stop, 8));
        expected = completed(reader);
    }

    const auto * direct = dynamic_cast<const server_task_result_cmpl_final *>(expected.get());
    GGML_ASSERT(direct && direct->stop == STOP_TYPE_WORD && direct->n_decoded == 3);
    GGML_ASSERT(direct->n_tokens_cached == int(prompt.size()) + 2);

    hold_readback hold;
    live_server live(model, &hold);
    auto * target = live.context.get_llama_context();

    hold.arm();
    auto a = live.context.get_response_reader();
    auto a_task = make_completion(a, 0, prompt, grammar, stop, 8);
    const int a_id = a_task.id;
    a.post_task(std::move(a_task));
    server_task_result_ptr completed_a;
    std::thread read_a([&] {
        completed_a = completed(a);
        hold.request_finished();
    });
    const auto first = hold.wait();

    auto b = live.context.get_response_reader();
    b.post_task(make_completion(b, 1, other_prompt, other_grammar, "", 2));
    const auto during = live_slots(live.context);
    GGML_ASSERT(during[0]["id_task"] == a_id);
    GGML_ASSERT(during[0]["n_prompt_tokens"] == prompt.size());
    GGML_ASSERT(during[0]["next_token"][0]["n_decoded"] == 1);
    GGML_ASSERT(llama_context_last_step_id(target) == first);
    GGML_ASSERT(!llama_context_has_active_host_readers(target));
    hold.open();

    read_a.join();
    const auto * replayed = dynamic_cast<const server_task_result_cmpl_final *>(completed_a.get());
    GGML_ASSERT(replayed && replayed->stop == direct->stop && replayed->stopping_word == stop);
    GGML_ASSERT(replayed->content.text == direct->content.text && replayed->tokens == direct->tokens);
    GGML_ASSERT(replayed->n_decoded == direct->n_decoded && replayed->n_tokens_cached == direct->n_tokens_cached);
    GGML_ASSERT(replayed->stats.n_draft_tokens == 3 && replayed->stats.n_draft_accepted == 1);
    GGML_ASSERT(replayed->stats.n_draft_verif_attempts == 2 && replayed->stats.n_draft_replay_attempts == 1);
    GGML_ASSERT(replayed->stats.n_draft_verif_steps == 1 && replayed->stats.n_draft_verif_rows == 6);

    const auto completed_b = completed(b);
    const auto * independent = dynamic_cast<const server_task_result_cmpl_final *>(completed_b.get());
    GGML_ASSERT(independent && independent->tokens == other_grammar);

    hold.arm();
    auto cancelled = live.context.get_response_reader();
    auto cancel_task = make_completion(cancelled, 0, prompt, grammar, stop, 8);
    const int cancelled_id = cancel_task.id;
    cancelled.post_task(std::move(cancel_task));
    const auto late = hold.wait();
    // Keep observing A after the real cancel task so an erroneous terminal is visible.
    server_task cancel(SERVER_TASK_TYPE_CANCEL);
    cancel.id_target = cancelled_id;
    cancel.id = cancelled.get_new_id();
    cancelled.queue_tasks.post(std::move(cancel), true);
    cancelled.cancelled = true;

    auto replacement = live.context.get_response_reader();
    auto next_task = make_completion(replacement, 0, other_prompt, other_grammar, "", 2);
    const int next_id = next_task.id;
    replacement.post_task(std::move(next_task));
    const auto before_reuse = live_slots(live.context);
    GGML_ASSERT(before_reuse[0]["id_task"] == cancelled_id);
    GGML_ASSERT(llama_context_last_step_id(target) == late);
    hold.open();

    const auto completed_replacement = completed(replacement);
    const auto * next = dynamic_cast<const server_task_result_cmpl_final *>(completed_replacement.get());
    GGML_ASSERT(next && next->id == next_id && next->tokens == other_grammar && next->n_decoded == 2);
    GGML_ASSERT(next->n_tokens_cached == int(other_prompt.size()) + 1);
    GGML_ASSERT(!cancelled.queue_results.recv_with_timeout({cancelled_id}, 0));

    // Reuse the cancelled slot again, this time with the original prompt. Neither the
    // aborted verification nor the intervening request may leak into the cached suffix.
    auto again = live.context.get_response_reader();
    again.post_task(make_completion(again, 0, prompt, grammar, stop, 8));
    const auto completed_again = completed(again);
    const auto * restored = dynamic_cast<const server_task_result_cmpl_final *>(completed_again.get());
    GGML_ASSERT(restored && restored->tokens == direct->tokens && restored->content.text == direct->content.text);
    GGML_ASSERT(restored->stop == direct->stop && restored->n_tokens_cached == direct->n_tokens_cached);
}

#ifndef _WIN32
struct hold_state_copy {
    const char * variable;
    std::string path;

    explicit hold_state_copy(bool restore) :
        variable(restore ? "LLAMA_TEST_STATE_RESTORE_HOLD" : "LLAMA_TEST_STATE_SAVE_HOLD") {
        char dir[] = "/tmp/llama-step-copy.XXXXXX";
        GGML_ASSERT(mkdtemp(dir));
        path = std::string(dir) + "/copy";
        GGML_ASSERT(mkfifo(path.c_str(), 0600) == 0);
        GGML_ASSERT(mkfifo((path + ".held").c_str(), 0600) == 0);
        GGML_ASSERT(setenv(variable, path.c_str(), 1) == 0);
    }

    void wait_for_slot(int slot) const {
        std::ifstream held(path + ".held");
        int id = -1;
        GGML_ASSERT((held >> id) && id == slot);
    }

    void open() const {
        std::ofstream release(path);
        release << '1';
        GGML_ASSERT(release.good());
    }

    ~hold_state_copy() {
        unsetenv(variable);
        unlink(path.c_str());
        unlink((path + ".held").c_str());
        rmdir(path.substr(0, path.rfind('/')).c_str());
    }
};

static int post_greedy(server_response_reader & reader, int slot, const llama_tokens & prompt) {
    server_task task(SERVER_TASK_TYPE_COMPLETION);
    task.id = reader.get_new_id();
    task.id_slot = slot;
    task.tokens = server_tokens(prompt, false);
    task.params.return_tokens = true;
    task.params.n_predict = 1;
    task.params.sampling.seed = 42;
    task.params.sampling.temp = 0;
    task.params.sampling.n_probs = 8;
    const int id = task.id;
    reader.post_task(std::move(task));
    return id;
}

static const server_task_result_cmpl_final & final(const server_task_result_ptr & reply) {
    const auto * result = dynamic_cast<const server_task_result_cmpl_final *>(reply.get());
    GGML_ASSERT(result && result->tokens.size() == 1 && result->probs_output.size() == 1);
    return *result;
}

static void check_same_prediction(const server_task_result_ptr & a, const server_task_result_ptr & b) {
    const auto & x = final(a);
    const auto & y = final(b);
    GGML_ASSERT(x.tokens == y.tokens);
    const auto & p = x.probs_output[0].probs;
    const auto & q = y.probs_output[0].probs;
    GGML_ASSERT(p.size() == 8 && q.size() == p.size());
    for (size_t i = 0; i < p.size(); ++i) {
        GGML_ASSERT(p[i].tok == q[i].tok && std::abs(p[i].prob - q[i].prob) < 1e-4f);
    }
}

static void test_cancel_does_not_retire_a_held_cache_copy(const char * model, bool restore) {
    llama_tokens saved;
    for (llama_token t = 5; t < 29; ++t) {
        saved.push_back(t);
    }
    const llama_tokens replacement_prompt{31, 32, 33, 34, 35, 36};
    const llama_tokens other_prompt{51, 52, 53, 54, 55, 56};

    server_task_result_ptr expected_other, expected_replacement;
    {
        live_server control(model, nullptr, true);
        auto other = control.context.get_response_reader();
        post_greedy(other, 1, other_prompt);
        expected_other = completed(other);
        auto replacement = control.context.get_response_reader();
        post_greedy(replacement, 0, replacement_prompt);
        expected_replacement = completed(replacement);
    }

    hold_readback step;
    hold_state_copy copy(restore);
    live_server live(model, &step, true);
    auto * ctx = live.context.get_llama_context();

    auto save = live.context.get_response_reader();
    post_greedy(save, 0, saved);
    const auto expected_saved = completed(save);

    if (restore) {
        auto displace = live.context.get_response_reader();
        post_greedy(displace, 0, replacement_prompt);
        check_same_prediction(completed(displace), expected_replacement);
    }

    auto cancelled = live.context.get_response_reader();
    const int cancelled_id = post_greedy(cancelled, 0, restore ? saved : replacement_prompt);
    copy.wait_for_slot(0);

    step.arm(1);
    auto other = live.context.get_response_reader();
    const int other_id = post_greedy(other, 1, other_prompt);
    server_task_result_ptr other_result;
    std::thread read_other([&] {
        other_result = completed(other);
        step.request_finished();
    });
    step.wait();

    const auto before = live_slots(live.context);
    GGML_ASSERT(before[1]["id_task"] == other_id);
    GGML_ASSERT(llama_state_seq_async_pending(ctx, 0));
    const auto pos_before = llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
    GGML_ASSERT(pos_before >= 0);
    if (restore) {
        GGML_ASSERT(before[0]["id_task"] == cancelled_id && before[0]["is_processing"] == true);
    } else {
        // A save owns the old tenant's rows. The incoming tenant has not been admitted.
        GGML_ASSERT(before[0]["is_processing"] == false);
    }

    server_task cancel(SERVER_TASK_TYPE_CANCEL);
    cancel.id_target = cancelled_id;
    cancel.id = cancelled.get_new_id();
    cancelled.queue_tasks.post(std::move(cancel), true);
    cancelled.cancelled = true;

    auto replacement = live.context.get_response_reader();
    const auto & next_prompt = restore ? saved : replacement_prompt;
    const int replacement_id = post_greedy(replacement, 0, next_prompt);
    live_slots(live.context); // the queue saw the cancel before the outstanding step returns
    step.open();
    read_other.join();
    check_same_prediction(other_result, expected_other);

    // Ordinary ingress has retired the cancelled request but the copy still owns its cells.
    const auto after = live_slots(live.context);
    GGML_ASSERT(after[0]["is_processing"] == false);
    GGML_ASSERT(llama_state_seq_async_pending(ctx, 0));
    GGML_ASSERT(llama_memory_seq_pos_max(llama_get_memory(ctx), 0) == pos_before);
    copy.open();

    const auto reused = completed(replacement);
    GGML_ASSERT(reused->id == replacement_id);
    check_same_prediction(reused, restore ? expected_saved : expected_replacement);
    if (restore) {
        GGML_ASSERT(final(reused).n_prompt_tokens_cache > 0);
    } else {
        auto restored = live.context.get_response_reader();
        post_greedy(restored, 0, saved);
        const auto result = completed(restored);
        GGML_ASSERT(final(result).n_prompt_tokens_cache > 0);
        check_same_prediction(result, expected_saved);
    }
    GGML_ASSERT(!cancelled.queue_results.recv_with_timeout({cancelled_id}, 0));
}
#endif

static void test_failed_step_with_active_reader_releases_slab_on_sync(const char * model_path) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    GGML_ASSERT(model != nullptr);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 64;
    cparams.n_batch = 16;
    cparams.n_ubatch = 16;
    cparams.n_seq_max = 2;
    llama_context * ctx = llama_init_from_model(model, cparams);
    GGML_ASSERT(ctx != nullptr);
    llama_set_embeddings_layer_inp(ctx, 0, true);
    llama_set_embeddings_layer_inp_dev(ctx, true);

    auto make_step_batch = [&](llama_pos pos) {
        common_batch b(ctx);
        b.add(5, pos, 0, true);
        return b;
    };

    // Mode 0: full logits + explicit llama_synchronize(); mode 1: full logits + implicit reconcile;
    // mode 2: compact verify + implicit retire_drained_failed_steps().
    for (int mode = 0; mode < 3; ++mode) {
        llama_memory_clear(llama_get_memory(ctx), true);
        if (mode == 2) {
            llama_set_output_candidates(ctx, 1);
            GGML_ASSERT(llama_set_seq_temp_sample(ctx, 0, 1.0f, 77u));
            llama_set_seq_sample_seed(ctx, 0, 77u);
        } else {
            llama_set_output_candidates(ctx, 0);
        }
        llama_context_set_readback_hook_for_test(ctx, [ctx](llama_step_id id) {
            llama_context_fail_step_for_test(ctx, id);
        });

        common_batch b1 = make_step_batch(0);
        auto sub1 = llama_context_decode_async_step(ctx, *b1.get());
        GGML_ASSERT(sub1.ok());
        auto fut1 = std::move(sub1).value();

        auto dev_lease = llama_context_acquire_device_handoff(ctx, 0, 0, 1);
        GGML_ASSERT(dev_lease.ok());

        auto ready1 = fut1.await_host();
        GGML_ASSERT(!ready1.ok());
        llama_context_set_readback_hook_for_test(ctx, {});

        // Output slab stays busy while the device reader pins the failed step.
        common_batch b2 = make_step_batch(1);
        auto busy = llama_context_decode_async_step(ctx, *b2.get());
        GGML_ASSERT(!busy.ok() && busy.error() == LLAMA_STEP_ERR_OUTPUT_STORAGE_BUSY);

        // Once the reader drops, synchronize (mode 0) or next step submit (modes 1, 2) frees the slab.
        dev_lease.value().release();
        if (mode == 0) {
            llama_synchronize(ctx);
        }

        auto sub3 = llama_context_decode_async_step(ctx, *b2.get());
        GGML_ASSERT(sub3.ok());
        auto ready3 = sub3.value().await_host();
        GGML_ASSERT(ready3.ok());
        if (mode == 2) {
            llama_sampling_row row = {};
            GGML_ASSERT(ready3.value().read_sampling_row(0, row) && row.token != LLAMA_TOKEN_NULL);
        } else {
            GGML_ASSERT(ready3.value().full_logits_row(0) != nullptr);
        }
        ready3.value().release();
    }

    llama_free(ctx);
    llama_model_free(model);
}

static void test_multi_ubatch_temp_sample_independent_draws(const char * model_path) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    GGML_ASSERT(model != nullptr);

    auto run_eval = [&](uint32_t n_ubatch, uint32_t seed, bool reject = false) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = 64;
        cparams.n_batch = 16;
        cparams.n_ubatch = n_ubatch;
        cparams.n_seq_max = 1;
        llama_context * ctx = llama_init_from_model(model, cparams);
        GGML_ASSERT(ctx != nullptr);
        llama_set_output_candidates(ctx, 1);
        GGML_ASSERT(llama_set_seq_temp_sample(ctx, 0, 1.0f, seed));
        llama_set_seq_sample_seed(ctx, 0, seed);

        common_batch b(ctx);
        for (int i = 0; i < 8; ++i) {
            b.add(5 + (i % 4), i, 0, true);
            if (reject && i < 7) {
                llama_token_data q = { 8 + i, 0.0f, 1.0f };
                llama_set_seq_reject_row(ctx, 0, i, q.id, &q, 1, i % 2 ? 0.999999f : 0.0f, 0.37f);
            }
        }
        GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);

        std::vector<llama_token> toks(8, LLAMA_TOKEN_NULL);
        for (int i = 0; i < 8; ++i) {
            GGML_ASSERT(llama_get_sampling_row_route_ith(ctx, i) == (reject && i < 7 ? LLAMA_SAMPLING_ROW_REJECT : LLAMA_SAMPLING_ROW_SAMPLE));
            const auto row = llama_get_sampling_row_ith(ctx, i);
            GGML_ASSERT(row.token != LLAMA_TOKEN_NULL);
            if (reject && i < 7) {
                GGML_ASSERT(row.rejection_decided && (row.token == 8 + i) == (i % 2 == 0));
            } else {
                GGML_ASSERT(!row.rejection_decided);
            }
            toks[i] = row.token;
        }
        if (reject) {
            for (bool clear : {false, true}) {
                llama_memory_clear(llama_get_memory(ctx), true);
                llama_set_seq_sample_seed(ctx, 0, seed);
                if (!clear) {
                    for (int i = 0; i < 7; ++i) {
                        llama_token_data q = { 28 + i, 0.0f, 1.0f };
                        llama_set_seq_reject_row(ctx, 0, i, q.id, &q, 1, 0.0f, 0.77f);
                    }
                }
                GGML_ASSERT(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
                for (int i = 0; i < 7; ++i) {
                    const auto row = llama_get_sampling_row_ith(ctx, i);
                    GGML_ASSERT(row.rejection_decided == !clear);
                    GGML_ASSERT(clear || row.token == 28 + i);
                }
            }
        }
        llama_free(ctx);
        return toks;
    };

    // 4 physical microbatches (n_ubatch=2) must match 1 microbatch (n_ubatch=8) row-for-row.
    const auto single_a = run_eval(8, 12345u);
    const auto split_a  = run_eval(2, 12345u);
    const auto split_a2 = run_eval(2, 12345u);
    const auto split_b  = run_eval(2, 54321u);
    GGML_ASSERT(run_eval(2, 7, true) == run_eval(8, 7, true));
    GGML_ASSERT(split_a == single_a);
    GGML_ASSERT(split_a == split_a2);
    GGML_ASSERT(split_a != split_b);
    // Rows at ubatch offset 0 across microbatches (0, 2, 4, 6) must not collapse to one draw.
    std::set<llama_token> ubatch_heads{ split_a[0], split_a[2], split_a[4], split_a[6] };
    GGML_ASSERT(ubatch_heads.size() > 1);

    llama_model_free(model);
}

int main(int argc, char ** argv) {
    test_queue_declines_during_pending_rank_and_prepares_after();
    if (argc > 1) {
        common_init();
        llama_backend_init();
        test_failed_step_with_active_reader_releases_slab_on_sync(argv[1]);
        test_multi_ubatch_temp_sample_independent_draws(argv[1]);
#ifndef _WIN32
        GGML_ASSERT(setenv("LLAMA_STATE_SAVE_ASYNC", "1", 1) == 0);
        GGML_ASSERT(setenv("LLAMA_STATE_RESTORE_ASYNC", "1", 1) == 0);
        test_cancel_does_not_retire_a_held_cache_copy(argv[1], true);
        test_cancel_does_not_retire_a_held_cache_copy(argv[1], false);
#endif
        if (argc == 2) {
            test_live_replay_stop_and_reuse(argv[1]);
        }
        llama_backend_free();
    }
}
