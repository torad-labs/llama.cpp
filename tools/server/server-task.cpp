#include "server-task.h"

#include "build-info.h"
#include "server-chat.h"
#include "chat.h"
#include "common.h"
#include "json-schema-to-grammar.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "server-common.h"

#include <cinttypes>
#include <sstream>

//
// task_params
//

json task_params::format_logit_bias(const std::vector<llama_logit_bias> & logit_bias) const {
    json data = json::array();
    for (const auto & lb : logit_bias) {
        data.push_back(json{
            {"bias", lb.bias},
            {"token", lb.token},
        });
    }
    return data;
}

json task_params::to_json(bool only_metrics) const {
    std::vector<std::string> samplers;
    samplers.reserve(sampling.samplers.size());
    for (const auto & sampler : sampling.samplers) {
        samplers.emplace_back(common_sampler_type_to_str(sampler));
    }

    json lora = json::array();
    for (auto & it : this->lora) {
        lora.push_back({{"id", it.first}, {"scale", it.second}});
    }

    if (only_metrics) {
        return json {
            {"seed",                      sampling.seed},
            {"temperature",               sampling.temp},
            {"dynatemp_range",            sampling.dynatemp_range},
            {"dynatemp_exponent",         sampling.dynatemp_exponent},
            {"top_k",                     sampling.top_k},
            {"top_p",                     sampling.top_p},
            {"min_p",                     sampling.min_p},
            {"top_n_sigma",               sampling.top_n_sigma},
            {"xtc_probability",           sampling.xtc_probability},
            {"xtc_threshold",             sampling.xtc_threshold},
            {"typical_p",                 sampling.typ_p},
            {"repeat_last_n",             sampling.penalty_last_n},
            {"repeat_penalty",            sampling.penalty_repeat},
            {"presence_penalty",          sampling.penalty_present},
            {"frequency_penalty",         sampling.penalty_freq},
            {"dry_multiplier",            sampling.dry_multiplier},
            {"dry_base",                  sampling.dry_base},
            {"dry_allowed_length",        sampling.dry_allowed_length},
            {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
            {"mirostat",                  sampling.mirostat},
            {"mirostat_tau",              sampling.mirostat_tau},
            {"mirostat_eta",              sampling.mirostat_eta},
            {"adaptive_target",           sampling.adaptive_target},
            {"adaptive_decay",            sampling.adaptive_decay},
            {"max_tokens",                n_predict},
            {"n_predict",                 n_predict}, // TODO: deduplicate?
            {"n_keep",                    n_keep},
            {"n_discard",                 n_discard},
            {"ignore_eos",                sampling.ignore_eos},
            {"stream",                    stream},
            {"n_probs",                   sampling.n_probs},
            {"min_keep",                  sampling.min_keep},
            {"chat_format",               common_chat_format_name(chat_format)},
            {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
            {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
            {"generation_prompt",         sampling.generation_prompt},
            {"samplers",                  samplers},
            {"speculative.types",         common_speculative_type_name_str(speculative.types)},
            {"timings_per_token",         timings_per_token},
            {"post_sampling_probs",       post_sampling_probs},
            {"backend_sampling",          sampling.backend_sampling},
            {"lora",                      lora},
        };
    }

    auto grammar_triggers = json::array();
    for (const auto & trigger : sampling.grammar_triggers) {
        server_grammar_trigger ct(trigger);
        grammar_triggers.push_back(ct.to_json());
    }

    return json {
        {"seed",                      sampling.seed},
        {"temperature",               sampling.temp},
        {"dynatemp_range",            sampling.dynatemp_range},
        {"dynatemp_exponent",         sampling.dynatemp_exponent},
        {"top_k",                     sampling.top_k},
        {"top_p",                     sampling.top_p},
        {"min_p",                     sampling.min_p},
        {"top_n_sigma",               sampling.top_n_sigma},
        {"xtc_probability",           sampling.xtc_probability},
        {"xtc_threshold",             sampling.xtc_threshold},
        {"typical_p",                 sampling.typ_p},
        {"repeat_last_n",             sampling.penalty_last_n},
        {"repeat_penalty",            sampling.penalty_repeat},
        {"presence_penalty",          sampling.penalty_present},
        {"frequency_penalty",         sampling.penalty_freq},
        {"dry_multiplier",            sampling.dry_multiplier},
        {"dry_base",                  sampling.dry_base},
        {"dry_allowed_length",        sampling.dry_allowed_length},
        {"dry_penalty_last_n",        sampling.dry_penalty_last_n},
        {"dry_sequence_breakers",     sampling.dry_sequence_breakers},
        {"mirostat",                  sampling.mirostat},
        {"mirostat_tau",              sampling.mirostat_tau},
        {"mirostat_eta",              sampling.mirostat_eta},
        {"adaptive_target",           sampling.adaptive_target},
        {"adaptive_decay",            sampling.adaptive_decay},
        {"stop",                      antiprompt},
        {"max_tokens",                n_predict},
        {"n_predict",                 n_predict}, // TODO: deduplicate?
        {"n_keep",                    n_keep},
        {"n_discard",                 n_discard},
        {"ignore_eos",                sampling.ignore_eos},
        {"stream",                    stream},
        {"logit_bias",                format_logit_bias(sampling.logit_bias)},
        {"n_probs",                   sampling.n_probs},
        {"min_keep",                  sampling.min_keep},
        {"grammar",                   common_grammar_value(sampling.grammar)},
        {"grammar_lazy",              sampling.grammar_lazy},
        {"grammar_triggers",          grammar_triggers},
        {"preserved_tokens",          sampling.preserved_tokens},
        {"chat_format",               common_chat_format_name(chat_format)},
        {"reasoning_format",          common_reasoning_format_name(reasoning_format)},
        {"reasoning_in_content",      stream && reasoning_format == COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY},
        {"generation_prompt",         sampling.generation_prompt},
        {"samplers",                  samplers},
        {"speculative.types",         common_speculative_type_name_str(speculative.types)},
        {"timings_per_token",         timings_per_token},
        {"post_sampling_probs",       post_sampling_probs},
        {"backend_sampling",          sampling.backend_sampling},
        {"lora",                      lora},
    };
}

//
// task_result_state
//
task_result_state::task_result_state(common_chat_session session)
    : chat_session(std::move(session))
    , chat_msg(chat_session.msg())
    , oai_resp_id("resp_" + random_string())
    , oai_resp_reasoning_id("rs_" + random_string())
    , oai_resp_message_id("msg_" + random_string()) {
}

common_chat_msg task_result_state::update_chat_msg(
        const common_chat_input & added,
        bool is_partial,
        std::vector<common_chat_msg_diff> & diffs,
        bool filter_tool_calls) {
    auto msg_prv_copy = chat_msg;
    auto new_msg = is_partial ? chat_session.feed(added) : chat_session.finish(added);
    if (!new_msg.empty()) {
        new_msg.set_tool_call_ids(generated_tool_call_ids, gen_tool_call_id);
        chat_msg = new_msg;
        auto all_diffs = common_chat_msg_diff::compute_diffs(msg_prv_copy, chat_msg);

        if (!filter_tool_calls) {
            diffs = std::move(all_diffs);
        } else {
            for (auto & d : all_diffs) {
                // If this is a new type of delta, flush all currently pending tool call names
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (sent_tool_call_names.count(i) || chat_msg.tool_calls[i].name.empty()) {
                        continue;
                    }
                    if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }

                if (d.tool_call_index == std::string::npos) {
                    diffs.push_back(std::move(d));
                } else {
                    size_t i = d.tool_call_index;
                    if (sent_tool_call_names.count(i)) {
                        if (!d.tool_call_delta.arguments.empty()) {
                            d.tool_call_delta.name = "";
                            d.tool_call_delta.id   = "";
                            diffs.push_back(std::move(d));
                        }
                    } else {
                        // Not sent yet.
                        if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                            d.tool_call_delta.name = chat_msg.tool_calls[i].name;
                            d.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                            diffs.push_back(std::move(d));
                            sent_tool_call_names.insert(i);
                        } else {
                            // Suppress
                        }
                    }
                }
            }
            // Final check at EOF
            if (!is_partial) {
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (!sent_tool_call_names.count(i) && !chat_msg.tool_calls[i].name.empty()) {
                        common_chat_msg_diff header;
                        header.tool_call_index      = i;
                        header.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        header.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        diffs.push_back(std::move(header));
                        sent_tool_call_names.insert(i);
                    }
                }
            }
        }
    }
    return chat_msg;
}

//
// result_prompt_progress
//
json result_prompt_progress::to_json() const {
    return json {
        {"total",     total},
        {"cache",     cache},
        {"processed", processed},
        {"time_ms",   time_ms},
    };
}

static inline std::string stop_type_to_str(stop_type type) {
    switch (type) {
        case STOP_TYPE_EOS:   return "eos";
        case STOP_TYPE_WORD:  return "word";
        case STOP_TYPE_LIMIT: return "limit";
        default:              return "none";
    }
}

//
// completion_token_output
//

json completion_token_output::to_json(bool post_sampling_probs) const {
    json probs_for_token = json::array();
    for (const auto & p : probs) {
        std::string txt(p.txt);
        txt.resize(validate_utf8(txt));
        probs_for_token.push_back(json {
            {"id",      p.tok},
            {"token",   txt},
            {"bytes",   str_to_bytes(p.txt)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
        });
    }
    return probs_for_token;
}

json completion_token_output::probs_vector_to_json(const std::vector<completion_token_output> & probs, bool post_sampling_probs) {
    json out = json::array();
    for (const auto & p : probs) {
        std::string txt(p.text_to_send);
        txt.resize(validate_utf8(txt));
        out.push_back(json {
            {"id",           p.tok},
            {"token",        txt},
            {"bytes",        str_to_bytes(p.text_to_send)},
            {
                post_sampling_probs ? "prob" : "logprob",
                post_sampling_probs ? p.prob : logarithm(p.prob)
            },
            {
                post_sampling_probs ? "top_probs" : "top_logprobs",
                p.to_json(post_sampling_probs)
            },
        });
    }
    return out;
}

float completion_token_output::logarithm(float x) {
    // the JSON library converts -inf to null, so we need to prevent that
    return x == 0.0f ? std::numeric_limits<float>::lowest() : std::log(x);
}

std::vector<unsigned char> completion_token_output::str_to_bytes(const std::string & str) {
    std::vector<unsigned char> bytes;
    for (unsigned char c : str) {
        bytes.push_back(c);
    }
    return bytes;
}

//
// server_task_result_cmpl_final
//
json server_task_result_cmpl_final::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return stream ? to_json_oaicompat_chat_stream() : to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return stream ? to_json_oaicompat_resp_stream() : to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return stream ? to_json_anthropic_stream() : to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_final::to_json_non_oaicompat() {
    json res = json {
        {"index",               index},
        {"content",             content.text},
        {"tokens",              tokens},
        {"id_slot",             id_slot},
        {"stop",                true},
        {"model",               oaicompat_model},
        {"tokens_predicted",    n_decoded},
        {"tokens_evaluated",    n_prompt_tokens},
        {"generation_settings", generation_params.to_json()},
        {"prompt",              prompt},
        {"has_new_line",        has_new_line},
        {"truncated",           truncated},
        {"stop_type",           stop_type_to_str(stop)},
        {"stopping_word",       stopping_word},
        {"tokens_cached",       n_tokens_cached},
        {"timings",             stats.to_json()},
    };
    if (!stream && !probs_output.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs);
    }
    return response_fields.empty() ? res : json_get_nested_values(response_fields, res);
}

json server_task_result_cmpl_final::usage_json_oaicompat() {
    return json {
        {"completion_tokens", n_decoded},
        {"prompt_tokens",     n_prompt_tokens},
        {"total_tokens",      n_decoded + n_prompt_tokens},
        {"prompt_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
    };
}

json server_task_result_cmpl_final::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (!stream && probs_output.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }
    json finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = "stop";
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", finish_reason},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat() {
    std::string finish_reason = "length";
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json choice {
        {"finish_reason", finish_reason},
        {"index", index},
        {"message", msg.to_json_oaicompat()},
    };

    if (!stream && probs_output.size() > 0) {
        choice["logprobs"] = json{
            {"content", completion_token_output::probs_vector_to_json(probs_output, post_sampling_probs)},
        };
    }

    std::time_t t = std::time(0);

    json res = json {
        {"choices",            json::array({choice})},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion"},
        {"usage",              usage_json_oaicompat()},
        {"id", oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_chat_stream() {
    std::time_t t = std::time(0);
    std::string finish_reason = "length";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        finish_reason = oaicompat_msg.tool_calls.empty() ? "stop" : "tool_calls";
    }

    json deltas = json::array();
    for (const auto & diff : oaicompat_msg_diffs) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", server_chat_msg_diff_to_json_oaicompat(diff)},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    }

    deltas.push_back({
        {"choices", json::array({
            json {
                {"finish_reason", finish_reason},
                {"index", index},
                {"delta", json::object()},
            },
        })},
        {"created",            t},
        {"id",                 oaicompat_cmpl_id},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "chat.completion.chunk"},
    });

    if (include_usage) {
        // OpenAI API spec for chat.completion.chunks specifies an empty `choices` array for the last chunk when including usage
        // https://platform.openai.com/docs/api-reference/chat_streaming/streaming#chat_streaming/streaming-choices
        deltas.push_back({
            {"choices", json::array()},
            {"created",            t},
            {"id",                 oaicompat_cmpl_id},
            {"model",              oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object",             "chat.completion.chunk"},
            {"usage",              usage_json_oaicompat()},
        });
    }

    if (stats.is_set()) {
        deltas.back()["timings"] = stats.to_json();
    }

    // extra fields for debugging purposes
    if (verbose && !deltas.empty()) {
        deltas.front()["__verbose"] = to_json_non_oaicompat();
    }

    return deltas;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp() {
    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    std::vector<json> output;

    if (msg.reasoning_content != "") {
        output.push_back(json {
            {"id",      "rs_" + random_string()},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
            {"status",            "completed"},
        });
    }

    if (msg.content != "") {
        output.push_back(json {
            {"content", json::array({ json {
                {"type",        "output_text"},
                {"annotations", json::array()},
                {"logprobs",    json::array()},
                {"text",        msg.content},
            }})},
            {"id",     "msg_" + random_string()},
            {"role",   msg.role},
            {"status", "completed"},
            {"type",   "message"},
        });
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        output.push_back(json {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name},
        });
    }

    std::time_t t = std::time(0);
    json res = {
        {"completed_at", t},
        {"created_at",   t},
        {"id",           oai_resp_id},
        {"model",        oaicompat_model},
        {"object",       "response"},
        {"output",       output},
        {"status",       "completed"},
        {"usage",        json {
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };

    return res;
}

json server_task_result_cmpl_final::to_json_oaicompat_resp_stream() {
    std::vector<json> server_sent_events;
    std::vector<json> output;
    size_t output_index = 0;

    if (oaicompat_msg.reasoning_content != "") {
        const size_t item_output_index = output_index++;
        const json output_item = json {
            {"id",      oai_resp_reasoning_id},
            {"summary", json::array()},
            {"type",    "reasoning"},
            {"content", json::array({ json {
                {"text", oaicompat_msg.reasoning_content},
                {"type", "reasoning_text"},
            }})},
            {"encrypted_content", ""},
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    if (oaicompat_msg.content != "") {
        const size_t item_output_index = output_index++;
        server_sent_events.push_back(json {
            {"event", "response.output_text.done"},
            {"data", json {
                {"type",    "response.output_text.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"text",    oaicompat_msg.content}
            }}
        });

        const json content_part = {
            {"type",        "output_text"},
            {"annotations", json::array()},
            {"logprobs",    json::array()},
            {"text",        oaicompat_msg.content}
        };

        server_sent_events.push_back(json {
            {"event", "response.content_part.done"},
            {"data", json {
                {"type",    "response.content_part.done"},
                {"item_id", oai_resp_message_id},
                {"output_index", item_output_index},
                {"content_index", 0},
                {"part",    content_part}
            }}
        });
        const json output_item = {
            {"type",    "message"},
            {"status",  "completed"},
            {"id",      oai_resp_message_id},
            {"content", json::array({content_part})},
            {"role",    "assistant"}
        };

        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    for (const common_chat_tool_call & tool_call : oaicompat_msg.tool_calls) {
        const size_t item_output_index = output_index++;
        const json output_item = {
            {"id",        "fc_" + tool_call.id},
            {"type",      "function_call"},
            {"status",    "completed"},
            {"arguments", tool_call.arguments},
            {"call_id",   "call_" + tool_call.id},
            {"name",      tool_call.name}
        };
        server_sent_events.push_back(json {
            {"event", "response.output_item.done"},
            {"data", json {
                {"type", "response.output_item.done"},
                {"output_index", item_output_index},
                {"item", output_item}
            }}
        });
        output.push_back(output_item);
    }

    std::time_t t = std::time(0);
    server_sent_events.push_back(json {
        {"event", "response.completed"},
        {"data", json {
            {"type", "response.completed"},
            {"response", json {
                {"id",         oai_resp_id},
                {"object",     "response"},
                {"created_at", t},
                {"status",     "completed"},
                {"model",      oaicompat_model},
                {"output",     output},
                {"usage",      json {
                    {"input_tokens",  n_prompt_tokens},
                    {"output_tokens", n_decoded},
                    {"total_tokens",  n_decoded + n_prompt_tokens},
                    {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
                }}
            }},
        }}
    });

    if (stats.is_set()) {
        server_sent_events.back().at("data")["timings"] = stats.to_json();
    }

    return server_sent_events;
}

json server_task_result_cmpl_final::to_json_oaicompat_asr() {
    json event = json {
        {"type",  "transcript.text.done"},
        {"text",  oaicompat_msg.content},
        {"usage", json {
            {"type",         "tokens"},
            {"input_tokens",  n_prompt_tokens},
            {"output_tokens", n_decoded},
            {"total_tokens",  n_decoded + n_prompt_tokens},
            {"input_tokens_details", json { {"cached_tokens", n_prompt_tokens_cache} }},
        }},
    };
    return event;
}

json server_task_result_cmpl_final::to_json_anthropic() {
    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    json content_blocks = json::array();

    common_chat_msg msg;
    if (!oaicompat_msg.empty()) {
        msg = oaicompat_msg;
    } else {
        msg.role = "assistant";
        msg.content = content.text;
    }

    // thinking block comes first (Anthropic extended thinking format)
    if (!msg.reasoning_content.empty()) {
        content_blocks.push_back({
            {"type", "thinking"},
            {"thinking", msg.reasoning_content},
            {"signature", ""}  // empty signature for local models (no cryptographic verification)
        });
    }

    if (!msg.content.empty()) {
        content_blocks.push_back({
            {"type", "text"},
            {"text", msg.content}
        });
    }

    for (const auto & tool_call : msg.tool_calls) {
        json tool_use_block = {
            {"type", "tool_use"},
            {"id", tool_call.id},
            {"name", tool_call.name}
        };

        try {
            tool_use_block["input"] = json::parse(tool_call.arguments);
        } catch (const std::exception &) {
            tool_use_block["input"] = json::object();
        }

        content_blocks.push_back(tool_use_block);
    }

    json res = {
        {"id", oaicompat_cmpl_id},
        {"type", "message"},
        {"role", "assistant"},
        {"content", content_blocks},
        {"model", oaicompat_model},
        {"stop_reason", stop_reason},
        {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)},
        {"usage", {
            {"cache_read_input_tokens", n_prompt_tokens_cache},
            {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
            {"output_tokens", n_decoded}
        }}
    };

    return res;
}

json server_task_result_cmpl_final::to_json_anthropic_stream() {
    json events = json::array();

    std::string stop_reason = "max_tokens";
    if (stop == STOP_TYPE_WORD || stop == STOP_TYPE_EOS) {
        stop_reason = oaicompat_msg.tool_calls.empty() ? "end_turn" : "tool_use";
    }

    bool has_thinking = !oaicompat_msg.reasoning_content.empty();
    bool has_text     = !oaicompat_msg.content.empty();
    size_t num_tool_calls = oaicompat_msg.tool_calls.size();

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    size_t text_block_index     = has_thinking ? 1 : 0;

    bool thinking_block_started = false;
    bool text_block_started     = false;
    std::unordered_set<size_t> tool_calls_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_block_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + diff.tool_call_index;

            if (tool_calls_started.find(diff.tool_call_index) == tool_calls_started.end()) {
                const auto & full_tool_call = oaicompat_msg.tool_calls[diff.tool_call_index];

                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", full_tool_call.id},
                            {"name", full_tool_call.name}
                        }}
                    }}
                });
                tool_calls_started.insert(diff.tool_call_index);
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    // close content blocks in order
    if (has_thinking) {
        // Anthropic API requires a signature_delta before closing thinking blocks
        // We use an empty signature since we can't generate a cryptographic signature for local models
        events.push_back({
            {"event", "content_block_delta"},
            {"data", {
                {"type", "content_block_delta"},
                {"index", thinking_block_index},
                {"delta", {
                    {"type", "signature_delta"},
                    {"signature", ""}
                }}
            }}
        });
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", thinking_block_index}
            }}
        });
    }

    if (has_text) {
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", text_block_index}
            }}
        });
    }

    for (size_t i = 0; i < num_tool_calls; i++) {
        size_t content_block_index = (has_thinking ? 1 : 0) + (has_text ? 1 : 0) + i;
        events.push_back({
            {"event", "content_block_stop"},
            {"data", {
                {"type", "content_block_stop"},
                {"index", content_block_index}
            }}
        });
    }

    events.push_back({
        {"event", "message_delta"},
        {"data", {
            {"type", "message_delta"},
            {"delta", {
                {"stop_reason", stop_reason},
                {"stop_sequence", stopping_word.empty() ? nullptr : json(stopping_word)}
            }},
            {"usage", {
                {"output_tokens", n_decoded}
            }}
        }}
    });

    events.push_back({
        {"event", "message_stop"},
        {"data", {
            {"type", "message_stop"}
        }}
    });

    return events;
}

//
// server_task_result_cmpl_partial
//
void server_task_result_cmpl_partial::update(task_result_state & state) {
    is_updated = true;
    if (is_begin) {
        return; // begin marker only flushes headers, skip parsing
    }
    state.update_chat_msg(content, true, oaicompat_msg_diffs);

    // Copy current state for use in to_json_*() (reflects state BEFORE this chunk)
    thinking_block_started = state.thinking_block_started;
    text_block_started     = state.text_block_started;

    oai_resp_created       = state.oai_resp_created;
    oai_resp_id            = state.oai_resp_id;
    oai_resp_reasoning_id  = state.oai_resp_reasoning_id;
    oai_resp_message_id    = state.oai_resp_message_id;
    oai_resp_fc_id         = state.oai_resp_fc_id;

    // track if the accumulated message has any reasoning content
    anthropic_has_reasoning = !state.chat_msg.reasoning_content.empty();

    if (res_type == TASK_RESPONSE_TYPE_OAI_RESP && !state.oai_resp_created && (is_progress || n_decoded == 1)) {
        state.oai_resp_created = true;
    }

    // Pre-compute state updates based on diffs (for next chunk)
    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty() && !state.thinking_block_started) {
            state.thinking_block_started = true;
        }
        if (!diff.content_delta.empty() && !state.text_block_started) {
            state.text_block_started = true;
        }
        if (!diff.tool_call_delta.name.empty()) {
            state.oai_resp_fc_id = diff.tool_call_delta.id;
        }
    }
}

json server_task_result_cmpl_partial::to_json() {
    GGML_ASSERT(is_updated && "update() must be called before to_json()");
    if (is_begin) {
        return nullptr; // simply signal to HTTP handler to send the headers and status code
    }
    switch (res_type) {
        case TASK_RESPONSE_TYPE_NONE:
            return to_json_non_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CMPL:
            return to_json_oaicompat();
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            return to_json_oaicompat_chat();
        case TASK_RESPONSE_TYPE_OAI_RESP:
            return to_json_oaicompat_resp();
        case TASK_RESPONSE_TYPE_OAI_ASR:
            return to_json_oaicompat_asr();
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            return to_json_anthropic();
        default:
            GGML_ASSERT(false && "Invalid task_response_type");
    }
}

json server_task_result_cmpl_partial::to_json_non_oaicompat() {
    // non-OAI-compat JSON
    json res = json {
        {"index",            index},
        {"content",          content.text},
        {"tokens",           tokens},
        {"stop",             false},
        {"id_slot",          id_slot},
        {"tokens_predicted", n_decoded},
        {"tokens_evaluated", n_prompt_tokens},
    };
    // populate the timings object when needed (usually for the last response or with timings_per_token enabled)
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }
    if (!prob_output.probs.empty()) {
        res["completion_probabilities"] = completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs);
    }
    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat() {
    std::time_t t = std::time(0);
    json logprobs = json(nullptr); // OAI default to null
    if (prob_output.probs.size() > 0) {
        logprobs = json{
            {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
        };
    }
    json res = json {
        {"choices",            json::array({
            json{
                {"text",          content.text},
                {"index",         index},
                {"logprobs",      logprobs},
                {"finish_reason", nullptr},
            }
        })},
        {"created",            t},
        {"model",              oaicompat_model},
        {"system_fingerprint", std::string(llama_build_info())},
        {"object",             "text_completion"},
        {"id",                 oaicompat_cmpl_id}
    };

    // extra fields for debugging purposes
    if (verbose) {
        res["__verbose"] = to_json_non_oaicompat();
    }
    if (stats.is_set()) {
        res["timings"] = stats.to_json();
    }
    if (is_progress) {
        res["prompt_progress"] = progress.to_json();
    }

    return res;
}

json server_task_result_cmpl_partial::to_json_oaicompat_chat() {
    bool first = n_decoded == 1;
    std::time_t t = std::time(0);
    json choices;

    std::vector<json> deltas;
    auto add_delta = [&](const json & delta) {
        deltas.push_back({
            {"choices", json::array({
                json {
                    {"finish_reason", nullptr},
                    {"index", index},
                    {"delta", delta},
                },
            })},
            {"created", t},
            {"id", oaicompat_cmpl_id},
            {"model", oaicompat_model},
            {"system_fingerprint", std::string(llama_build_info())},
            {"object", "chat.completion.chunk"},
        });
    };
    // We have to send an initial update to conform to openai behavior
    if (first || is_progress) {
        add_delta({
            {"role", "assistant"},
            {"content", nullptr},
        });
    }

    for (const auto & diff : oaicompat_msg_diffs) {
        add_delta(server_chat_msg_diff_to_json_oaicompat(diff));
    }

    if (!deltas.empty()) {
        auto & last_json = deltas[deltas.size() - 1];
        GGML_ASSERT(last_json.at("choices").size() >= 1);

        if (prob_output.probs.size() > 0) {
            last_json.at("choices").at(0)["logprobs"] = json {
                {"content", completion_token_output::probs_vector_to_json({prob_output}, post_sampling_probs)},
            };
        }

        if (stats.is_set()) {
            last_json["timings"] = stats.to_json();
        }
        if (is_progress) {
            last_json["prompt_progress"] = progress.to_json();
        }
    }

    return deltas;
}

json server_task_result_cmpl_partial::to_json_oaicompat_resp() {
    std::vector<json> events;

    if (!oai_resp_created) {
        events.push_back(json {
            {"event", "response.created"},
            {"data", json {
                {"type", "response.created"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    } else if (is_progress) {
        events.push_back(json {
            {"event", "response.in_progress"},
            {"data", json {
                {"type", "response.in_progress"},
                {"response", json {
                    {"id",     oai_resp_id},
                    {"object", "response"},
                    {"status", "in_progress"},
                }},
            }},
        });
    }

    for (const common_chat_msg_diff & diff : oaicompat_msg_diffs) {
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"output_index", 0},
                        {"item", json {
                            {"id",                oai_resp_reasoning_id},
                            {"summary",           json::array()},
                            {"type",              "reasoning"},
                            {"content",           json::array()},
                            {"encrypted_content", ""},
                            {"status",            "in_progress"},
                        }},
                    }},
                });
                thinking_block_started = true;
            }
            events.push_back(json {
                {"event", "response.reasoning_text.delta"},
                {"data", json {
                    {"type",    "response.reasoning_text.delta"},
                    {"output_index", 0},
                    {"content_index", 0},
                    {"delta",   diff.reasoning_content_delta},
                    {"item_id", oai_resp_reasoning_id},
                }},
            });
        }

        if (!diff.content_delta.empty()) {
            if (!text_block_started) {
                events.push_back(json {
                    {"event", "response.output_item.added"},
                    {"data", json {
                        {"type", "response.output_item.added"},
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
                        {"item", json {
                            {"content", json::array()},
                            {"id",      oai_resp_message_id},
                            {"role",    "assistant"},
                            {"status",  "in_progress"},
                            {"type",    "message"},
                        }},
                    }},
                });
                events.push_back(json {
                    {"event", "response.content_part.added"},
                    {"data", json {
                        {"type",    "response.content_part.added"},
                        {"item_id", oai_resp_message_id},
                        {"output_index", anthropic_has_reasoning ? 1 : 0},
                        {"content_index", 0},
                        {"part", json {
                            {"type", "output_text"},
                            {"text", ""},
                        }},
                    }},
                });
                text_block_started = true;
            }
            events.push_back(json {
                {"event", "response.output_text.delta"},
                {"data", json {
                    {"type",    "response.output_text.delta"},
                    {"item_id", oai_resp_message_id},
                    {"output_index", anthropic_has_reasoning ? 1 : 0},
                    {"content_index", 0},
                    {"delta",   diff.content_delta},
                }},
            });
        }

        if (!diff.tool_call_delta.name.empty()) {
            events.push_back(json {
                {"event", "response.output_item.added"},
                {"data", json {
                    {"type",  "response.output_item.added"},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                    {"item", json {
                        {"id",        "fc_" + diff.tool_call_delta.id},
                        {"arguments", ""},
                        {"call_id",   "call_" + diff.tool_call_delta.id},
                        {"name",      diff.tool_call_delta.name},
                        {"type",      "function_call"},
                        {"status",    "in_progress"},
                    }},
                }},
            });
            oai_resp_fc_id = diff.tool_call_delta.id;
        }

        if (!diff.tool_call_delta.arguments.empty()) {
            events.push_back(json {
                {"event", "response.function_call_arguments.delta"},
                {"data", json {
                    {"type",    "response.function_call_arguments.delta"},
                    {"delta",   diff.tool_call_delta.arguments},
                    {"item_id", "fc_" + oai_resp_fc_id},
                    {"output_index", (anthropic_has_reasoning ? 1 : 0) + (text_block_started ? 1 : 0) + diff.tool_call_index},
                }},
            });
        }
    }

    if (!events.empty()) {
        json & data = events.back().at("data");
        if (stats.is_set()) {
            data["timings"] = stats.to_json();
        }
        if (is_progress) {
            data["prompt_progress"] = progress.to_json();
        }
    }

    return events;
}

json server_task_result_cmpl_partial::to_json_oaicompat_asr() {
    // only the parsed content is the transcript, e.g. the "language XXX" prefix of Qwen3-ASR is reasoning
    json events = json::array();
    for (const auto & diff : oaicompat_msg_diffs) {
        if (!diff.content_delta.empty()) {
            events.push_back({
                {"type", "transcript.text.delta"},
                {"delta", diff.content_delta},
            });
        }
    }
    return events;
}

json server_task_result_cmpl_partial::to_json_anthropic() {
    json events = json::array();
    bool first = (n_decoded == 1);
    // use member variables to track block state across streaming calls
    // (anthropic_thinking_block_started, anthropic_text_block_started)

    if (first) {
        events.push_back({
            {"event", "message_start"},
            {"data", {
                {"type", "message_start"},
                {"message", {
                    {"id", oaicompat_cmpl_id},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"content", json::array()},
                    {"model", oaicompat_model},
                    {"stop_reason", nullptr},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"cache_read_input_tokens", n_prompt_tokens_cache},
                        {"input_tokens", n_prompt_tokens - n_prompt_tokens_cache},
                        {"output_tokens", 0}
                    }}
                }}
            }}
        });
    }

    // content block indices: thinking (0) -> text (0 or 1) -> tool_use (n+)
    size_t thinking_block_index = 0;
    // use anthropic_has_reasoning (set in update()) to know if ANY reasoning was generated
    size_t text_block_index     = anthropic_has_reasoning ? 1 : 0;

    // use local copies of streaming state (copied from task_result_state in update())
    // these reflect the state BEFORE this chunk was processed
    bool thinking_started = thinking_block_started;
    bool text_started     = text_block_started;

    for (const auto & diff : oaicompat_msg_diffs) {
        // handle thinking/reasoning content
        if (!diff.reasoning_content_delta.empty()) {
            if (!thinking_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", thinking_block_index},
                        {"content_block", {
                            {"type", "thinking"},
                            {"thinking", ""}
                        }}
                    }}
                });
                thinking_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", thinking_block_index},
                    {"delta", {
                        {"type", "thinking_delta"},
                        {"thinking", diff.reasoning_content_delta}
                    }}
                }}
            });
        }

        // handle regular text content
        if (!diff.content_delta.empty()) {
            if (!text_started) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", text_block_index},
                        {"content_block", {
                            {"type", "text"},
                            {"text", ""}
                        }}
                    }}
                });
                text_started = true;
            }

            events.push_back({
                {"event", "content_block_delta"},
                {"data", {
                    {"type", "content_block_delta"},
                    {"index", text_block_index},
                    {"delta", {
                        {"type", "text_delta"},
                        {"text", diff.content_delta}
                    }}
                }}
            });
        }

        // handle tool calls
        if (diff.tool_call_index != std::string::npos) {
            // use anthropic_has_reasoning for thinking block count (persists across calls)
            size_t content_block_index = (anthropic_has_reasoning ? 1 : 0) + (text_started ? 1 : 0) + diff.tool_call_index;

            if (!diff.tool_call_delta.name.empty()) {
                events.push_back({
                    {"event", "content_block_start"},
                    {"data", {
                        {"type", "content_block_start"},
                        {"index", content_block_index},
                        {"content_block", {
                            {"type", "tool_use"},
                            {"id", diff.tool_call_delta.id},
                            {"name", diff.tool_call_delta.name}
                        }}
                    }}
                });
            }

            if (!diff.tool_call_delta.arguments.empty()) {
                events.push_back({
                    {"event", "content_block_delta"},
                    {"data", {
                        {"type", "content_block_delta"},
                        {"index", content_block_index},
                        {"delta", {
                            {"type", "input_json_delta"},
                            {"partial_json", diff.tool_call_delta.arguments}
                        }}
                    }}
                });
            }
        }
    }

    return events;
}

//
// server_task_result_embd
//
json server_task_result_embd::to_json() {
    return res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? to_json_oaicompat()
        : to_json_non_oaicompat();
}

json server_task_result_embd::to_json_non_oaicompat() {
    return json {
        {"index",     index},
        {"embedding", embedding},
    };
}

json server_task_result_embd::to_json_oaicompat() {
    return json {
        {"index",            index},
        {"embedding",        embedding[0]},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_rerank
//
json server_task_result_rerank::to_json() {
    return json {
        {"index",            index},
        {"score",            score},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_tts
//
json server_task_result_realtime::to_json() {
    return json {
        {"text",          content.text},
        {"n_samples",     audio.size()},
        {"response_done", response_done},
        {"cancelled",     cancelled},
        {"n_decoded",     n_decoded},
    };
}

json server_task_result_tts::to_json() {
    return json {
        {"sample_rate", sample_rate},
        {"n_bytes",     audio.size()},
        {"final",       final},
    };
}

//
// server_task_result_decision
//
json server_task_result_decision::to_json() {
    return json {
        {"index",            index},
        {"scores",           scores},
        {"tokens_evaluated", n_tokens},
    };
}

//
// server_task_result_error
//
json server_task_result_error::to_json() {
    json res = format_error_response(err_msg, err_type);
    if (err_type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
        res["n_prompt_tokens"] = n_prompt_tokens;
        res["n_ctx"]           = n_ctx;
    }
    return res;
}

//
// server_task_result_metrics
//
json server_task_result_slots::to_json() {
    return slots_data;
}

json server_task_result_metrics::to_json() {
    // not used, /metrics renders prometheus text via to_metrics()
    return json{};
}

// metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
std::string server_task_result_metrics::to_metrics() {
    const std::vector<metric_item> counters = {
        {
            "prompt_tokens_total",
            "Number of prompt tokens processed, excluding cached tokens",
            (double) metrics.prompt.count
        }, {
            "prompt_tokens_cached_total",
            "Number of prompt tokens reused from the cache",
            (double) metrics.n_prompt_cached
        }, {
            "prompt_seconds_total",
            "Total time spent processing prompts",
            metrics.prompt.time / 1.e6
        }, {
            "tokens_predicted_total",
            "Number of generation tokens processed",
            (double) metrics.predict.count
        }, {
            "tokens_predicted_seconds_total",
            "Total time spent generating tokens",
            metrics.predict.time / 1.e6
        }, {
            "n_decode_total",
            "Total number of llama_decode() calls, excluding speculative decoding and multimodal decoding",
            (double) metrics.n_decode
        }, {
            "n_tokens_max",
            "Largest observed sequence length (prompt + generation)",
            (double) metrics.n_tokens_max
        }, {
            "spec_decode_num_draft_tokens_total",
            "Speculative: Total draft tokens generated",
            (double) metrics.n_draft_tokens
        }, {
            "spec_decode_num_accepted_tokens_total",
            "Speculative: Total draft tokens accepted by the target model",
            (double) metrics.n_draft_accepted
        }, {
            "spec_decode_num_drafts_total",
            "Speculative: Total speculative decoding verification steps",
            (double) metrics.n_draft_verif_steps
        }, {
            "spec_decode_num_reject_rows_total",
            "Speculative: Total draft rows verified by rejection sampling",
            (double) metrics.n_draft_reject_rows
        }, {
            "requests_rejected_pool_pressure_total",
            "Requests rejected because the shared KV pool could not fit them",
            (double) metrics.requests_rejected_pool_pressure_total
        }, {
            "requests_truncated_pool_pressure_total",
            "Streamed generations ended at the shared KV pool's capacity because no request could make progress",
            (double) metrics.requests_truncated_pool_pressure_total
        }, {
            "slot_restores_total",
            "Completed slot restores from the host prompt cache",
            (double) prompt_cache_stats.restores
        }, {
            "slot_restored_bytes_total",
            "Bytes of snapshots restored from the host prompt cache",
            (double) prompt_cache_stats.restored_bytes
        }, {
            "prompt_cache_hits_total",
            "Prompt lookups that selected a snapshot in the host cache",
            (double) prompt_cache_stats.hits
        }, {
            "prompt_cache_misses_total",
            "Prompt lookups that did not select a snapshot in the host cache",
            (double) prompt_cache_stats.misses
        }, {
            "prompt_cache_pin_hits_total",
            "Number of prompt restores from pinned prefixes",
            (double) prompt_cache_stats.pin_hits
        }, {
            "prompt_cache_evictions_total",
            "Prompt cache snapshots dropped to make room",
            (double) prompt_cache_stats.evictions
        }, {
            "prompt_tokens_restored_total",
            "Prompt tokens reused from restored host snapshots",
            (double) metrics.n_prompt_restored
        }, {
            "prompt_tokens_prefilled_total",
            "Prompt tokens evaluated by the model",
            (double) metrics.prompt.count
        },
    };

    const std::vector<metric_item> gauges = {
        {
            "prompt_tokens_seconds",
            "Average prompt throughput in tokens/s",
            metrics.prompt_bucket.n_per_second()
        }, {
            "predicted_tokens_seconds",
            "Average generation throughput in tokens/s",
            metrics.predict_bucket.n_per_second()
        }, {
            "requests_processing",
            "Number of requests processing",
            (double) n_processing_slots
        }, {
            "requests_deferred",
            "Number of requests deferred",
            (double) n_tasks_deferred
        }, {
            "n_busy_slots_per_decode",
            "Average number of busy slots per llama_decode() call",
            (double) metrics.n_busy_slots / std::max((double) metrics.n_decode, 1.0)
        }, {
            "slots_resident",
            "Slots holding a prompt in model memory",
            (double) n_slots_resident
        }, {
            "slots_idle",
            "Slots not processing a request",
            (double) n_slots_idle
        }, {
            "slots_offloaded",
            "Slots with their offloaded snapshot still in the host prompt cache",
            (double) n_slots_offloaded
        }, {
            "prompt_cache_bytes",
            "Bytes of published snapshots in the host prompt cache",
            (double) prompt_cache_bytes
        }, {
            "prompt_cache_pins",
            "Number of pinned prefixes in the host prompt cache",
            (double) prompt_cache_pins
        }, {
            "prompt_cache_pin_bytes",
            "Bytes of pinned prefixes in the host prompt cache",
            (double) prompt_cache_pin_bytes
        }, {
            "prompt_cache_entries",
            "Published snapshots in the host prompt cache",
            (double) prompt_cache_entries
        },
    };

    std::stringstream prometheus;

    auto add_items = [&prometheus](const char * type, const std::vector<metric_item> & items) {
        for (const auto & item : items) {
            prometheus << "# HELP llamacpp:" << item.name << " " << item.description << "\n"
                       << "# TYPE llamacpp:" << item.name << " " << type             << "\n"
                       << "llamacpp:"        << item.name << " " << item.value       << "\n";
        }
    };

    add_items("counter", counters);
    add_items("gauge",   gauges);

    prometheus << "# HELP llamacpp:slot_offloads_total Slots cleared after saving to the host prompt cache\n"
               << "# TYPE llamacpp:slot_offloads_total counter\n"
               << "llamacpp:slot_offloads_total{reason=\"idle\"} " << metrics.n_idle_offloads << "\n"
               << "llamacpp:slot_offloads_total{reason=\"pressure\"} " << metrics.n_pressure_offloads << "\n";

    constexpr auto & bounds = server_prompt_cache_stats::restore_bounds;
    prometheus << "# HELP llamacpp:slot_restore_seconds Host prompt cache restore latency in seconds\n"
               << "# TYPE llamacpp:slot_restore_seconds histogram\n";
    for (size_t i = 0; i < bounds.size(); ++i) {
        prometheus << "llamacpp:slot_restore_seconds_bucket{le=\"" << bounds[i] << "\"} " << prompt_cache_stats.restore_buckets[i] << "\n";
    }
    prometheus << "llamacpp:slot_restore_seconds_bucket{le=\"+Inf\"} " << prompt_cache_stats.restores << "\n"
               << "llamacpp:slot_restore_seconds_sum " << prompt_cache_stats.restore_time_us / 1.e6 << "\n"
               << "llamacpp:slot_restore_seconds_count " << prompt_cache_stats.restores << "\n";

    // labeled counter: one time series per draft position
    if (!metrics.n_accepted_per_pos.empty()) {
        prometheus << "# HELP llamacpp:spec_decode_num_accepted_tokens_per_pos_total"
                      " Accepted tokens per draft position\n"
                   << "# TYPE llamacpp:spec_decode_num_accepted_tokens_per_pos_total counter\n";
        for (size_t i = 0; i < metrics.n_accepted_per_pos.size(); i++) {
            prometheus << "llamacpp:spec_decode_num_accepted_tokens_per_pos_total{position=\""
                       << i << "\"} " << metrics.n_accepted_per_pos[i] << "\n";
        }
    }

    return prometheus.str();
}

//
// server_task_result_slot_save_load
//
json server_task_result_slot_save_load::to_json() {
    if (is_save) {
        return json {
            { "id_slot",   id_slot },
            { "filename",  filename },
            { "n_saved",   n_tokens },
            { "n_written", n_bytes },
            { "timings", {
                { "save_ms", t_ms }
            }},
        };
    }

    return json {
        { "id_slot",    id_slot },
        { "filename",   filename },
        { "n_restored", n_tokens },
        { "n_read",     n_bytes },
        { "timings", {
            { "restore_ms", t_ms }
        }},
    };
}

//
// server_task_result_slot_erase
//
json server_task_result_slot_erase::to_json() {
    return json {
        { "id_slot",  id_slot },
        { "n_erased", n_erased },
    };
}

//
// server_task_result_get_lora
//

json server_task_result_get_lora::to_json() {
    json result = json::array();
    for (size_t i = 0; i < loras.size(); ++i) {
        auto & lora = loras[i];
        json entry = {
            {"id",            i},
            {"path",          lora.info.path},
            {"scale",         lora.info.scale},
            {"task_name",     lora.info.task_name},
            {"prompt_prefix", lora.info.prompt_prefix},
        };
        if (!lora.alora_invocation_tokens.empty()) {
            entry["alora_invocation_string"] = lora.alora_invocation_string;
            entry["alora_invocation_tokens"] = lora.alora_invocation_tokens;
        }
        result.push_back(std::move(entry));
    }
    return result;
}

//
// server_task_result_apply_lora
//

json server_task_result_apply_lora::to_json() {
    return json {{ "success", true }};
}

//
// server_prompt_cache
//
json server_prompt_cache_state::pin_json() const {
    return {{ "id", pin_id }, { "tokens", prompt.n_tokens() }, { "bytes", size() }, { "hits", pin_hits }};
}

server_prompt_cache::state_iterator server_prompt_cache::oldest_pin(const server_prompt_cache_state * protect) {
    return std::find_if(states.begin(), states.end(), [&](const auto & state) {
        return state.pin_id && &state != protect;
    });
}

void server_prompt_cache::drop_pin(state_iterator it, const char * reason) {
    SRV_INF("prefix_pin action=drop id=%" PRIu64 " tokens=%d bytes=%zu reason=%s\n",
            it->pin_id, it->prompt.n_tokens(), it->size(), reason);
    erase_state(it);
}

bool server_prompt_cache::drop_pin(uint64_t id) {
    const auto it = std::find_if(states.begin(), states.end(), [id](const auto & state) { return state.pin_id == id; });
    if (id == 0 || it == states.end()) {
        return false;
    }
    drop_pin(it, "request");
    return true;
}

server_prompt_cache_state * server_prompt_cache::find_pin(uint64_t id) {
    const auto it = std::find_if(states.begin(), states.end(), [id](const auto & state) { return state.pin_id == id; });
    return id && it != states.end() ? &*it : nullptr;
}

static bool same_pin(const server_prompt_cache_state & state, const server_prompt & prompt) {
    return state.pin_id && state.prompt.tokens.size() == prompt.tokens.size() &&
        are_lora_equal(state.prompt.lora, prompt.lora) &&
        state.prompt.tokens.get_common_prefix(prompt.tokens) == prompt.tokens.size();
}

server_prompt_cache_state * server_prompt_cache::find_pin(const server_prompt & prompt, bool touch) {
    const auto it = std::find_if(states.begin(), states.end(), [&](const auto & state) { return same_pin(state, prompt); });
    if (it == states.end()) {
        return nullptr;
    }
    if (touch) {
        states.splice(states.end(), states, it);
    }
    return &*it;
}

void server_prompt_cache::touch_pins(const server_prompt & prompt, size_t reused) {
    if (!total_pins || reused == 0) {
        return;
    }
    auto it = states.begin();
    for (size_t left = states.size(); left > 0; --left) {
        const auto cur = it++;
        const size_t n = cur->prompt.tokens.size();
        if (cur->pin_id && n <= reused && are_lora_equal(cur->prompt.lora, prompt.lora) &&
                cur->prompt.tokens.get_common_prefix(prompt.tokens) == n) {
            states.splice(states.end(), states, cur);
        }
    }
}

json server_prompt_cache::list_pins() const {
    json pins = json::array();
    for (const auto & state : states) {
        if (state.pin_id) {
            pins.push_back(state.pin_json());
        }
    }
    return {{ "pins", std::move(pins) }};
}

void server_prompt_cache::checkpoint_budget::add(size_t payload, const server_prompt & prompt) {
    bytes += payload;
    for (const auto & checkpoint : prompt.checkpoints) {
        if (refs[checkpoint.get()]++ == 0) {
            bytes += checkpoint->size();
        }
    }
}

void server_prompt_cache::checkpoint_budget::remove(size_t payload, const server_prompt & prompt) {
    bytes -= payload;
    for (const auto & checkpoint : prompt.checkpoints) {
        const auto it = refs.find(checkpoint.get());
        GGML_ASSERT(it != refs.end() && it->second > 0);
        if (--it->second == 0) {
            bytes -= checkpoint->size();
            refs.erase(it);
        }
    }
}

bool server_prompt_cache::checkpoint_budget::fits(size_t limit, size_t payload, const server_prompt & prompt) const {
    if (bytes > limit || payload > limit - bytes) {
        return false;
    }
    size_t room = limit - bytes - payload;
    for (const auto & checkpoint : prompt.checkpoints) {
        if (refs.count(checkpoint.get()) == 0) {
            if (checkpoint->size() > room) {
                return false;
            }
            room -= checkpoint->size();
        }
    }
    return true;
}

void server_prompt_cache::insert_state(server_prompt_cache_state && state) {
    state.freeze_size();
    states.push_back(std::move(state));
    const auto & saved = states.back();
    published_bytes.add(saved.data->size(), saved.prompt);
    reserved_bytes.add(saved.data->size(), saved.prompt);
    total_tokens += saved.prompt.n_tokens();
    if (saved.pin_id) {
        ++total_pins;
        pinned_bytes.add(saved.data->size(), saved.prompt);
        total_pin_tokens += saved.prompt.n_tokens();
    }
    ++revision;
}

server_prompt_cache::state_iterator server_prompt_cache::erase_state(state_iterator it, bool for_space, server_prompt * consume) {
    GGML_ASSERT(total_tokens >= (size_t) it->prompt.n_tokens());
    published_bytes.remove(it->data->size(), it->prompt);
    reserved_bytes.remove(it->data->size(), it->prompt);
    total_tokens -= it->prompt.n_tokens();
    ++revision;
    stats.evictions += for_space;
    if (it->pin_id) {
        --total_pins;
        pinned_bytes.remove(it->data->size(), it->prompt);
        total_pin_tokens -= it->prompt.n_tokens();
    }
    if (consume) {
        *consume = std::move(it->prompt);
    }
    return states.erase(it);
}

size_t server_prompt_cache::size() const {
    return published_bytes.bytes;
}

size_t server_prompt_cache::n_tokens() const {
    return total_tokens;
}

template <typename List>
static auto snapshot_entry(List & states, const std::weak_ptr<const server_prompt_data> & snapshot) {
    const auto data = snapshot.lock();
    return data ? std::find_if(states.begin(), states.end(), [&](const auto & state) { return state.data == data; }) : states.end();
}

const server_prompt_cache_state * server_prompt_cache::find_snapshot(const std::weak_ptr<const server_prompt_data> & snapshot) const {
    const auto it = snapshot_entry(states, snapshot);
    return it != states.end() ? &*it : nullptr;
}

std::shared_ptr<const server_prompt_cache_claim> server_prompt_cache::claim_snapshot(
        const std::weak_ptr<const server_prompt_data> & snapshot) {
    const auto it = snapshot_entry(states, snapshot);
    if (it == states.end()) {
        return {};
    }
    if (!it->claim) {
        it->claim = std::make_shared<server_prompt_cache_claim>(server_prompt_cache_claim{ snapshot });
    }
    return it->claim;
}

int server_prompt_cache::erase_snapshot_claim(std::shared_ptr<const server_prompt_cache_claim> & claim) {
    if (!claim) {
        return 0;
    }
    const auto it = snapshot_entry(states, claim->snapshot);
    claim.reset();
    if (it == states.end()) {
        return 0;
    }
    const int n_tokens = it->prompt.n_tokens();
    if (!it->pin_id && !it->has_other_claims()) {
        erase_state(it);
    }
    return n_tokens;
}

const char * server_prompt_cache_reason_name(server_prompt_cache_reason reason) {
    switch (reason) {
        case server_prompt_cache_reason::exchange: return "exchange";
        case server_prompt_cache_reason::idle:     return "idle";
        case server_prompt_cache_reason::pressure: return "pressure";
        case server_prompt_cache_reason::pin:      return "pin";
    }
    GGML_ABORT("invalid prompt cache reason");
}

const char * server_prompt_cache_result_name(server_prompt_cache_result result) {
    switch (result) {
        case server_prompt_cache_result::saved:          return "saved";
        case server_prompt_cache_result::already_cached: return "already_cached";
        case server_prompt_cache_result::saving:         return "saving";
        case server_prompt_cache_result::busy:           return "deferred_credit";
        case server_prompt_cache_result::empty:          return "empty";
        case server_prompt_cache_result::too_large:      return "too_large";
        case server_prompt_cache_result::no_space:       return "no_space";
        case server_prompt_cache_result::failed:         return "failed";
    }
    return "unknown";
}

server_prompt_cache_result server_prompt_cache::save_idle(const server_prompt & prompt,
        llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot,
        server_prompt_cache_refusal & refusal) {
    if (refusal.cache == this && refusal.revision == revision &&
            refusal.limit_size == limit_size && refusal.limit_tokens == limit_tokens &&
            (refusal.result == server_prompt_cache_result::too_large || refusal.result == server_prompt_cache_result::no_space)) {
        SRV_TRC("cache_save reason=unchanged_refusal slot=%d result=%s\n", id_slot, server_prompt_cache_result_name(refusal.result));
        return refusal.result;
    }

    const auto result = save(prompt, ctx_tgt, ctx_dft, spec, id_slot, nullptr, false);
    refusal = { this, revision, limit_size, limit_tokens, result };
    return result;
}

// the tensor ranges the last save or restore of the two contexts copied, for the cache_save and cache_restore lines
static size_t state_copies(const llama_context * ctx_tgt, const llama_context * ctx_dft) {
    return llama_state_seq_n_copies(ctx_tgt) + (ctx_dft ? llama_state_seq_n_copies(ctx_dft) : 0);
}

// LLAMA_STATE_SAVE_ASYNC=1: a slot's state saved for a task that can come back for the slot returns once its layout is written, and a thread of the context copies its rows to the snapshot while the other slots decode (llama_state_seq_get_data_async)
const server_prompt_cache_state * server_prompt_cache::pending_snapshot(int32_t id_slot, server_save_key * key) const {
    for (const auto & cur : saving) {
        if (cur.key.slot_id == id_slot) {
            if (key) {
                *key = cur.key;
            }
            return &cur.state;
        }
    }
    return nullptr;
}

std::optional<server_save_key> server_prompt_cache::saving_key(int32_t id_slot) const {
    server_save_key key;
    return pending_snapshot(id_slot, &key) ? std::optional{key} : std::nullopt;
}

bool server_prompt_cache::has_save_refusal(int32_t id_slot, size_t n_tokens) const {
    const auto it = saving_refused.find(id_slot);
    return it != saving_refused.end() && it->second.first == n_tokens;
}

std::vector<server_prompt_cache_save> server_prompt_cache::take_saved_slots() {
    return std::exchange(saved_completions, {});
}

std::vector<int32_t> server_prompt_cache::take_restored_slots() {
    return std::exchange(restored_slots, {});
}

bool server_prompt_cache::is_cached(const server_prompt & prompt, llama_pos pos_min, const llama_context * ctx_dft) const {
    return find_cached(prompt, pos_min, ctx_dft) != states.end();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_cached(
        const server_prompt & prompt, llama_pos pos_min, const llama_context * ctx_dft) const {
    if (prompt.tokens.empty() || pos_min < 0) {
        return states.end();
    }
    // Only deduplicate an exact state with at least the same checkpoint coverage.
    for (auto it = states.begin(); it != states.end(); ++it) {
        const auto & state = *it;
        if (state.data->main.empty() || (ctx_dft && state.data->drft.empty()) ||
                state.prompt.tokens.size() != prompt.tokens.size() || !are_lora_equal(state.prompt.lora, prompt.lora) ||
                state.prompt.tokens.get_common_prefix(prompt.tokens) != prompt.tokens.size() || state.pos_min > pos_min) {
            continue;
        }
        bool covered = true;
        for (const auto & checkpoint : prompt.checkpoints) {
            covered = covered && std::any_of(state.prompt.checkpoints.begin(), state.prompt.checkpoints.end(),
                [&](const std::shared_ptr<const common_prompt_checkpoint> & saved) {
                    return saved->n_tokens == checkpoint->n_tokens && saved->pos_min == checkpoint->pos_min &&
                           saved->pos_max == checkpoint->pos_max;
                });
        }
        if (covered) {
            return it;
        }
    }
    return states.end();
}

bool server_prompt_cache::has_save_credit() const {
    static const size_t save_limit = ggml_env_int("LLAMA_STATE_SAVE_CONCURRENCY");
    return saving.size() < save_limit;
}

static bool state_save_async() {
    static const bool async = ggml_env_switch("LLAMA_STATE_SAVE_ASYNC");
    return async;
}

server_prompt_cache_result server_prompt_cache::save(const server_prompt & prompt,
        llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot,
        const server_prompt_cache_state * protect, bool allow_evict, bool async,
        server_prompt_cache_reason reason, server_prompt_cache_save * info) {
    const int64_t t_start = ggml_time_us();
    if (prompt.tokens.empty()) {
        return server_prompt_cache_result::empty;
    }
    const bool pin = reason == server_prompt_cache_reason::pin;
    async = async && (reason == server_prompt_cache_reason::idle || pin || state_save_async());

    // A save of the slot that still copies. The slot takes no part in a step meanwhile, so it is this prompt's: a caller
    // that can come back does, and another waits for the copy here and finds it cached below.
    reap(false, protect);
    if (pin) {
        if (auto * previous = find_pin(prompt, true)) {
            if (info) {
                *info = { id_slot, reason, server_prompt_cache_result::already_cached, prompt.n_tokens(),
                          previous->size(), ggml_time_us() - t_start, previous->data };
            }
            return server_prompt_cache_result::already_cached;
        }
        for (const auto & cur : saving) {
            if (same_pin(cur.state, prompt)) {
                return server_prompt_cache_result::saving;
            }
        }
    }
    if (const auto it = saving_refused.find(id_slot); it != saving_refused.end()) {
        const auto refused = it->second;
        saving_refused.erase(it);
        if (!pin && async && refused.first == prompt.tokens.size()) {
            return refused.second;
        }
    }
    for (const auto & cur : saving) {
        if (cur.key.slot_id == id_slot && cur.ctx_tgt == ctx_tgt) {
            if (!pin && !cur.state.pin_id && async && cur.state.prompt.tokens.size() == prompt.tokens.size()) {
                return server_prompt_cache_result::saving;
            }
            llama_state_seq_async_wait(cur.ctx_tgt, id_slot);
            if (cur.ctx_dft) {
                llama_state_seq_async_wait(cur.ctx_dft, id_slot);
            }
            reap(false, protect);
            break;
        }
    }
    // the snapshots other slots' saves still copy to
    size_t tokens_saving = 0;
    size_t pins_saving = 0;
    for (const auto & cur : saving) {
        tokens_saving += cur.state.prompt.tokens.size();
        pins_saving += !!cur.state.pin_id;
    }

    const llama_pos pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), id_slot);
    if (const auto cached = pin ? states.end() : find_cached(prompt, pos_min, ctx_dft); cached != states.end()) {
        if (!cached->pin_id) {
            states.splice(states.end(), states, cached);
        }
        const auto result = server_prompt_cache_result::already_cached;
        if (!cached->pin_id && reason != server_prompt_cache_reason::exchange) {
            const_cast<server_prompt_cache_state &>(*cached).reason = reason;
        }
        if (info) {
            *info = { id_slot, reason, result, prompt.n_tokens(), cached->size(), ggml_time_us() - t_start, cached->data };
        }
        return result;
    }

    if (async && !has_save_credit()) {
        return server_prompt_cache_result::busy;
    }
    const server_save_key key = { context_epoch, id_slot, async ? next_save_gen++ : 0 };

    try {
        // Token-only rejection does not need either model's serialized state size.
        if (!allow_evict && limit_size == 0 && limit_tokens > 0 &&
                ((size_t) prompt.n_tokens() > limit_tokens || n_tokens() > limit_tokens - prompt.n_tokens())) {
            return server_prompt_cache_result::no_space;
        }
        if (limit_size == 0 && limit_tokens > 0 && (size_t) prompt.n_tokens() > limit_tokens) {
            return server_prompt_cache_result::too_large;
        }
        if (protect && limit_size == 0 && limit_tokens > 0 &&
                (size_t) protect->prompt.n_tokens() + (size_t) prompt.n_tokens() > limit_tokens) {
            SRV_TRC("cache_save reason=no_space slot=%d tokens=%d protected=%d limit=%zu\n",
                    id_slot, prompt.n_tokens(), protect->prompt.n_tokens(), limit_tokens);
            return server_prompt_cache_result::no_space;
        }

        server_prompt_cache_state pending;
        pending.pos_min = pos_min;
        pending.reason = reason;
        // Serialize the small implementation-specific row before admission, so it
        // is included in the budget rather than appended to an already full cache.
        // It settles the drafter, which can decode: the plans are made after it.
        common_speculative_get_state(spec, id_slot, pending.data->spec);
        // one walk of each context's cells for the exact size and the copy
        const llama_state_seq_plan_ptr plan_tgt(llama_state_seq_plan_init(ctx_tgt, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE));
        const llama_state_seq_plan_ptr plan_dft(ctx_dft ? llama_state_seq_plan_init(ctx_dft, id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) : nullptr);
        const size_t size_tgt = llama_state_seq_plan_size(plan_tgt.get());
        const size_t size_dft = llama_state_seq_plan_size(plan_dft.get());
        size_t size_new = pending.data->spec.size();
        const auto add_size = [&](size_t value) {
            if (value > SIZE_MAX - size_new) {
                return false;
            }
            size_new += value;
            return true;
        };
        const bool sizes_fit = add_size(size_tgt) && add_size(size_dft);
        const size_t payload = size_new;
        const checkpoint_budget empty_budget;
        if (!sizes_fit || (limit_size > 0 && !empty_budget.fits(limit_size, payload, prompt))) {
            SRV_WRN("cache_save reason=too_large: prompt state exceeds cache size limit (payload=%zu, limit=%zu)\n",
                    payload, limit_size);
            return server_prompt_cache_result::too_large;
        }
        if (size_tgt == 0 || pos_min < 0 || (ctx_dft && size_dft == 0)) {
            SRV_WRN("cache_save reason=invalid_state slot=%d\n", id_slot);
            return server_prompt_cache_result::failed;
        }

        auto victim = states.end();
        if (pin) {
            if (total_pins + pins_saving >= pin_limit) {
                victim = oldest_pin(protect);
                if (victim == states.end()) {
                    return server_prompt_cache_result::no_space;
                }
            }
            pending.pin_id = next_pin_id++;
        }
        if (limit_size == 0 && limit_tokens > 0 && pin_limit > 0) {
            const size_t victim_tokens = victim == states.end() ? 0 : victim->prompt.tokens.size();
            const size_t protected_tokens = total_pin_tokens + (protect && !protect->pin_id ? protect->prompt.tokens.size() : 0);
            if (protected_tokens - victim_tokens + tokens_saving > limit_tokens - prompt.tokens.size()) {
                return server_prompt_cache_result::no_space;
            }
        }

        if (limit_size > 0 && !reserved_bytes.fits(limit_size, payload, prompt)) {
            checkpoint_budget kept;
            for (auto it = states.begin(); it != states.end(); ++it) {
                if (&*it == protect || (it->pin_id && it != victim)) {
                    kept.add(it->data->size(), it->prompt);
                }
            }
            if (!allow_evict || !kept.fits(limit_size, payload, prompt)) {
                SRV_TRC("cache_save reason=no_space slot=%d payload=%zu retained=%zu limit=%zu\n",
                        id_slot, payload, kept.bytes, limit_size);
                return server_prompt_cache_result::no_space;
            }
            for (const auto & cur : saving) {
                kept.add(cur.state.data->size(), cur.state.prompt);
            }
            if (!kept.fits(limit_size, payload, prompt)) {
                return async && !pin ? server_prompt_cache_result::busy : server_prompt_cache_result::no_space;
            }
            if (victim != states.end()) {
                drop_pin(victim, "limit");
            }
            for (auto it = states.begin(); !reserved_bytes.fits(limit_size, payload, prompt);) {
                GGML_ASSERT(it != states.end());
                if (&*it == protect || it->pin_id) {
                    ++it;
                    continue;
                }
                SRV_WRN("cache_evict reason=admission tokens=%d bytes=%zu\n", it->prompt.n_tokens(), it->size());
                it = erase_state(it, true);
            }
        }

        pending.prompt = prompt.clone();
        pending.data->main.resize(size_tgt);
        pending.data->drft.resize(size_dft);
        size_new = pending.size();
        if (async) {
            // Reserve the bytes and the job node before handing out the blob addresses.
            std::list<saving_state> submitted;
            const int64_t t_submit = ggml_time_us();
            submitted.push_back({ ctx_tgt, ctx_dft, key, t_start, 0, 0, false, std::move(pending) });
            auto & job = submitted.front();
            reserved_bytes.add(payload, job.state.prompt);
            bool ok = false;
            try {
                // A stale plan returns zero before submission. If only one copy started, keep its blob until reap.
                ok = llama_state_seq_get_data_plan(ctx_tgt, plan_tgt.get(), job.state.data->main.data(), size_tgt, true) == size_tgt &&
                        (!ctx_dft || llama_state_seq_get_data_plan(ctx_dft, plan_dft.get(), job.state.data->drft.data(), size_dft, true) == size_dft);
            } catch (const std::exception & e) {
                SRV_ERR("cache_save reason=exception slot=%d error=%s\n", id_slot, e.what());
            }
            if (!ok) {
                SRV_WRN("cache_save reason=serialization_failed slot=%d bytes=%zu\n", id_slot, size_new);
                if (!llama_state_seq_async_pending(ctx_tgt, id_slot) && !(ctx_dft && llama_state_seq_async_pending(ctx_dft, id_slot))) {
                    reserved_bytes.remove(payload, job.state.prompt);
                    return server_prompt_cache_result::failed;
                }
            }
            SRV_TRC("cache_save reason=saving slot=%d tokens=%d bytes=%zu setup_us=%lld\n", id_slot, prompt.n_tokens(), size_new,
                    (long long) (ggml_time_us() - t_start));
            job.copy_ok = ok;
            job.t_placed = ggml_time_us() - t_submit;
            job.n_copies = state_copies(ctx_tgt, ctx_dft);
            saving.splice(saving.end(), submitted);
            return server_prompt_cache_result::saving;
        }
        if (llama_state_seq_get_data_plan(ctx_tgt, plan_tgt.get(), pending.data->main.data(), size_tgt, false) != size_tgt ||
                (ctx_dft && llama_state_seq_get_data_plan(ctx_dft, plan_dft.get(), pending.data->drft.data(), size_dft, false) != size_dft)) {
            SRV_WRN("cache_save reason=serialization_failed slot=%d bytes=%zu\n", id_slot, size_new);
            return server_prompt_cache_result::failed;
        }

        // Publish only after both model states and the drafter state are complete.
        const std::weak_ptr<const server_prompt_data> snapshot = pending.data;
        const auto result = publish(std::move(pending), protect, id_slot, state_copies(ctx_tgt, ctx_dft), t_start);
        if (info) {
            *info = { id_slot, reason, result, prompt.n_tokens(), size_new, ggml_time_us() - t_start, snapshot };
        }
        return result;
    } catch (const std::exception & e) {
        SRV_ERR("cache_save reason=exception slot=%d error=%s\n", id_slot, e.what());
        return server_prompt_cache_result::failed;
    }
}

server_prompt_cache_result server_prompt_cache::publish(server_prompt_cache_state && state,
        const server_prompt_cache_state * protect, int32_t id_slot, size_t n_copies, int64_t t_start) {
    if (state.pin_id && total_pins >= pin_limit) {
        const auto victim = oldest_pin(protect);
        if (victim == states.end()) {
            return server_prompt_cache_result::no_space;
        }
        drop_pin(victim, "limit");
    }
    insert_state(std::move(state));
    const auto * saved = &states.back();
    const auto & tokens = saved->prompt.tokens;
    for (auto it = states.begin(); &*it != saved;) {
        if (&*it != protect && !it->pin_id && !it->has_other_claims() && it->prompt.tokens.size() == tokens.size() &&
                are_lora_equal(it->prompt.lora, saved->prompt.lora) &&
                it->prompt.tokens.get_common_prefix(tokens) == tokens.size()) {
            it = erase_state(it);
        } else {
            ++it;
        }
    }
    const int    n_tokens = saved->prompt.n_tokens();
    const size_t n_bytes  = saved->size();
    const size_t n_ckpt   = saved->prompt.checkpoints.size();
    const auto reason = saved->reason;
    update(protect);
    if (std::none_of(states.begin(), states.end(),
            [&](const server_prompt_cache_state & cur) { return &cur == saved; })) {
        return server_prompt_cache_result::no_space;
    }
    if (saved->pin_id) {
        SRV_INF("prefix_pin action=create id=%" PRIu64 " tokens=%d bytes=%zu\n", saved->pin_id, n_tokens, n_bytes);
    } else if (reason == server_prompt_cache_reason::exchange) {
        SRV_INF("cache_save reason=saved slot=%d tokens=%d bytes=%zu checkpoints=%zu copies=%zu offload_reason=exchange elapsed_ms=%.2f\n",
                id_slot, n_tokens, n_bytes, n_ckpt, n_copies, (ggml_time_us() - t_start) / 1000.0);
    }
    return server_prompt_cache_result::saved;
}

const common_prompt_checkpoint * server_prompt::checkpoint_before(size_t lcp, size_t n_input, llama_pos pos_next, llama_pos pos_min_thold) const {
    const llama_pos pos_eval = pos_next - (lcp == n_input);
    for (auto it = checkpoints.rbegin(); it != checkpoints.rend(); ++it) {
        const auto & cur = **it;
        if (cur.n_tokens <= 0 || (size_t) cur.n_tokens > lcp || cur.pos_max > pos_next) {
            continue;
        }
        if (cur.pos_min == cur.pos_max) {
            // A recurrent checkpoint reports its last position. Resume after it when the next input can use its saved state.
            if (cur.pos_max < pos_eval && (size_t) cur.n_tokens < n_input && tokens.pos_next(cur.n_tokens) == cur.pos_max + 1) {
                return &cur;
            }
        } else if (cur.pos_min < pos_min_thold || cur.pos_min == 0) {
            return &cur;
        }
    }
    return nullptr;
}

size_t server_prompt_cache::reusable_prefix(const server_prompt & prompt, const server_tokens & tokens_new,
        llama_pos pos_min, int32_t n_swa, std::optional<size_t> lcp) {
    size_t reused = lcp ? *lcp : prompt.tokens.get_common_prefix(tokens_new);
    if (reused == 0 || pos_min < 0) {
        return 0;
    }
    // A full prefix with a new token continues from the saved state without a rollback.
    if (prompt.can_append(reused, tokens_new.size())) {
        return reused;
    }
    auto pos_next = prompt.tokens.pos_next(reused);
    const llama_pos pos_eval = pos_next - (reused == tokens_new.size());
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);
    if (pos_min >= pos_min_thold) {
        // Keep this aligned with checkpoint fallback during prompt preparation.
        const auto * checkpoint = prompt.checkpoint_before(reused, tokens_new.size(), pos_next, pos_min_thold);
        if (!checkpoint) {
            return 0;
        }
        pos_next = std::min(pos_next, std::max(checkpoint->pos_min + 1, checkpoint->pos_max));
        reused = std::min(prompt.tokens.size_up_to_pos(pos_next), (size_t) checkpoint->n_tokens);
    }
    // Each request must still evaluate at least one token for logits.
    return reused == tokens_new.size() ? reused - 1 : reused;
}

server_prompt_cache_state * server_prompt_cache::find_best(const server_prompt & prompt,
        const server_tokens & tokens_new, llama_pos pos_min, int32_t n_swa, std::optional<size_t> resident_reuse,
        const std::vector<common_adapter_lora_info> * lora_new) {
    // a prompt made with another lora config is cleared before the new one starts, so it keeps nothing
    const bool lora_clash = lora_new && lora_should_clear_cache(prompt.lora, *lora_new);
    size_t best_reuse = resident_reuse ? *resident_reuse : lora_clash ? 0 : reusable_prefix(prompt, tokens_new, pos_min, n_swa);
    auto best = states.end();
    for (auto it = states.begin(); it != states.end(); ++it) {
        const auto & state = *it;
        if (state.data->main.empty()) {
            continue;
        }
        if (lora_new && lora_should_clear_cache(state.prompt.lora, *lora_new)) {
            SRV_TRC("cache_candidate tokens=%d skipped, other lora config\n", state.prompt.n_tokens());
            continue;
        }
        const size_t lcp = state.prompt.tokens.get_common_prefix(tokens_new);
        if (state.pin_id && (tokens_new.has_media() || lcp != state.prompt.tokens.size() || lcp == tokens_new.size() ||
                (lora_new && !are_lora_equal(state.prompt.lora, *lora_new)))) {
            continue;
        }
        const size_t reused = reusable_prefix(state.prompt, tokens_new, state.pos_min, n_swa, lcp);
        SRV_TRC("cache_candidate tokens=%d lcp=%zu reusable=%zu bytes=%zu\n", state.prompt.n_tokens(),
                lcp, reused, state.size());
        // Restoring a snapshot to keep under a quarter of it costs a transfer for little saved computation, and the
        // slot then cuts the rest: such a candidate is passed over (main's "don't trash large prompts").
        if (4 * reused < (size_t) state.prompt.n_tokens()) {
            continue;
        }
        // Prefer saved computation; avoid a transfer on a tie with resident KV.
        if (reused > best_reuse || (best != states.end() && reused == best_reuse && state.size() < best->size())) {
            best_reuse = reused;
            best = it;
        }
    }
    if (best == states.end()) {
        return nullptr;
    }
    if (!best->pin_id) {
        states.splice(states.end(), states, best);
    }
    return &*best;
}

// LLAMA_STATE_RESTORE_ASYNC=1: a snapshot restored into a slot returns once its cells are placed, and a thread of the context copies its rows while the other slots decode (llama_state_seq_set_data_async)
static bool state_restore_async() {
    static const bool async = ggml_env_switch("LLAMA_STATE_RESTORE_ASYNC");
    return async;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_prompt_cache_state * selected,
        llama_context * ctx_tgt, llama_context * ctx_dft, common_speculative * spec, int32_t id_slot, bool consume,
        const server_prompt_cache_claim * owner) {
    reap(false, selected);
    if (!selected) {
        return true;
    }
    const auto it = std::find_if(states.begin(), states.end(),
        [&](const server_prompt_cache_state & state) { return &state == selected; });
    GGML_ASSERT(it != states.end());

    // Do not consume any bytes until all restores succeed. A failure leaves a
    // complete snapshot available for retry, never a metadata-only cache hit.
    consume = consume && !it->pin_id;
    const std::shared_ptr<const server_prompt_data> data = it->data;
    const bool async = state_restore_async();
    const int64_t t_start = ggml_time_us();
    const auto set_data = [&](llama_context * ctx, const server_state_bytes & bytes) {
        return async ?
            llama_state_seq_set_data_async(ctx, bytes.data(), bytes.size(), id_slot, LLAMA_STATE_SEQ_FLAGS_NONE) :
            llama_state_seq_set_data_ext  (ctx, bytes.data(), bytes.size(), id_slot, LLAMA_STATE_SEQ_FLAGS_NONE);
    };
    bool restored = false;
    try {
        restored = !data->main.empty() && (!ctx_dft || !data->drft.empty()) &&
                set_data(ctx_tgt, data->main) == data->main.size();
        if (restored && !data->drft.empty()) {
            restored = ctx_dft && set_data(ctx_dft, data->drft) == data->drft.size();
        }
        if (restored) {
            common_speculative_set_state(spec, id_slot, data->spec);
        }
    } catch (const std::exception & e) {
        SRV_ERR("cache_restore reason=exception slot=%d error=%s\n", id_slot, e.what());
        restored = false;
    }
    if (!restored) {
        // Both sequences may have been partially overwritten, including when the
        // target loader itself failed. Clear them together before a fresh prefill.
        // A target restore that still copies writes to the cells removed here.
        llama_state_seq_async_wait(ctx_tgt, id_slot);
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), id_slot, -1, -1);
        if (ctx_dft) {
            llama_state_seq_async_wait(ctx_dft, id_slot);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), id_slot, -1, -1);
        }
        common_speculative_set_state(spec, id_slot, {});
        prompt.clear();
        SRV_WRN("cache_restore reason=restore_failed slot=%d bytes=%zu retained=1\n", id_slot, it->size());
        return false;
    }
    consume = consume && !it->has_other_claims(owner);
    SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
    restoring_state transfer = { ctx_tgt, ctx_dft, id_slot, data, t_start, it->prompt.n_tokens(), it->size(),
                                  it->prompt.checkpoints.size(), state_copies(ctx_tgt, ctx_dft), consume, it->reason };
    if (async && (llama_state_seq_async_pending(ctx_tgt, id_slot) ||
                  (ctx_dft && llama_state_seq_async_pending(ctx_dft, id_slot)))) {
        restoring.push_back(std::move(transfer));
    } else {
        restore_done(transfer, async);
    }
    if (it->pin_id) {
        ++it->pin_hits;
        ++stats.pin_hits;
        SRV_INF("prefix_pin action=hit id=%" PRIu64 " slot=%d tokens=%d bytes=%zu\n",
                it->pin_id, id_slot, it->prompt.n_tokens(), it->size());
    }
    if (consume) {
        erase_state(it, false, &prompt);
    } else {
        // The slot keeps only the shared prefix; the conversation the snapshot belongs to stays recoverable.
        prompt = it->prompt.clone();
        states.splice(states.end(), states, it);
    }
    return true;
}

void server_prompt_cache::restore_done(const restoring_state & state, bool async) {
    const int64_t elapsed_us = ggml_time_us() - state.t_start;
    stats.add_restore(state.n_bytes, elapsed_us);
    SRV_INF("cache_restore reason=restored slot=%d tokens=%d bytes=%zu checkpoints=%zu copies=%zu consumed=%d async=%d offload_reason=%s elapsed_ms=%.2f\n",
            state.id_slot, state.n_tokens, state.n_bytes, state.n_checkpoints, state.n_copies, state.consumed, async,
            server_prompt_cache_reason_name(state.reason), elapsed_us / 1000.0);
}

void server_prompt_cache::reap(bool wait, const server_prompt_cache_state * protect) {
    const auto done = [wait](const llama_context * ctx_tgt, const llama_context * ctx_dft, int32_t id_slot) {
        if (wait) {
            llama_state_seq_async_wait(ctx_tgt, id_slot);
            if (ctx_dft) {
                llama_state_seq_async_wait(ctx_dft, id_slot);
            }
        }
        return !llama_state_seq_async_pending(ctx_tgt, id_slot) &&
            !(ctx_dft && llama_state_seq_async_pending(ctx_dft, id_slot));
    };
    for (auto it = restoring.begin(); it != restoring.end();) {
        if (done(it->ctx_tgt, it->ctx_dft, it->id_slot)) {
            restore_done(*it, true);
            restored_slots.push_back(it->id_slot);
            it = restoring.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = saving.begin(); it != saving.end();) {
        if (!done(it->ctx_tgt, it->ctx_dft, it->key.slot_id)) {
            ++it;
            continue;
        }
        const int32_t id_slot = it->key.slot_id;
        const auto reason = it->state.reason;
        const int n_tokens = it->state.prompt.n_tokens();
        const size_t n_bytes = it->state.size();
        const std::weak_ptr<const server_prompt_data> snapshot = it->state.data;
        reserved_bytes.remove(it->state.data->size(), it->state.prompt);
        const auto result = it->copy_ok ? publish(std::move(it->state), protect, id_slot, it->n_copies, it->t_start)
                                        : server_prompt_cache_result::failed;
        if (result != server_prompt_cache_result::saved && reason == server_prompt_cache_reason::exchange) {
            saving_refused[id_slot] = { n_tokens, result };
        }
        const int64_t elapsed_us = ggml_time_us() - it->t_start;
        SRV_INF("slot %d prompt cache save completed in %.2f ms, %.2f ms submitting, result=%s\n",
                id_slot, elapsed_us / 1000.0, it->t_placed / 1000.0, server_prompt_cache_result_name(result));
        saved_completions.push_back({ id_slot, reason, result, n_tokens, n_bytes, elapsed_us, snapshot, it->key });
        it = saving.erase(it);
    }
}

void server_prompt_cache::update(const server_prompt_cache_state * protect) {
    if (limit_size > 0) {
        for (auto it = states.begin(); size() > limit_size && it != states.end();) {
            if (&*it == protect || it->pin_id) {
                ++it;
                continue;
            }
            SRV_WRN("cache_evict reason=byte_limit tokens=%d bytes=%zu\n", it->prompt.n_tokens(), it->size());
            it = erase_state(it, true);
        }
    }

    // The token cap is a fallback for an unlimited byte budget. With a byte
    // budget, snapshots that fit must stay: a bytes/token estimate can round
    // down and evict an exact-fit entry even during a non-evicting save.
    if (limit_size == 0 && limit_tokens > 0) {
        for (auto it = states.begin(); n_tokens() > limit_tokens && it != states.end();) {
            if (&*it == protect || it->pin_id) {
                ++it;
                continue;
            }
            SRV_WRN("cache_evict reason=token_limit tokens=%d bytes=%zu limit=%zu\n",
                    it->prompt.n_tokens(), it->size(), limit_tokens);
            it = erase_state(it, true);
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_size > 0 ? 0 : limit_tokens);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}
