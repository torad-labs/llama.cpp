#ifdef NDEBUG
#undef NDEBUG
#endif

#include "llama.h"
#include "gguf.h"

#include "../src/llama-grammar.h"
#include "../src/llama-vocab.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <stdexcept>

static void test_tool_grammar_masks() {
    struct piece {
        std::string bytes;
        std::vector<uint32_t> code_points;
        llama_partial_utf8 partial = {};
    };
    std::vector<piece> pieces = {
        {"</s>", {}}, {"", {}}, {std::string(1, '\0'), {}},
        {"\xc3", {0}, {3, 1}}, {"\xa9", {0}, {0, -1}},
        {"\xc3\xa9", {0xe9, 0}}, {"\"}", {'"', '}', 0}},
        {"\\u00", {'\\', 'u', '0', '0', 0}}, {"abc", {'a', 'b', 'c', 0}},
        {"\xc0\x80", {0, 0}}, {"\xf0\x9f\x98", {0}, {2008, 1}},
        {"\xf0\x9f\x98\x80", {0x1f600, 0}}, {"a\xca", {'a', 0}, {10, 1}},
        {"a\x80", {0}, {0, -1}}, {"\xf4\x8f\xbf\xbf", {0x10ffff, 0}},
        {std::string("a\0z", 3), {'a', 0}},
    };
    const llama_token first_ascii = pieces.size();
    for (uint32_t c = 1; c < 128; ++c) {
        pieces.push_back({std::string(1, char(c)), {c, 0}});
    }

    for (const std::string bytes : {"ab", "ac", "ad", "ax", "ay", "aby",
                                    "10", "1\"", "11\"", "2\"", "20", "20\"", "12", "21",
                                    "tool_1", "tool_10", "tool_20", "tool_25"}) {
        piece p{bytes, {}};
        for (unsigned char c : bytes) {
            p.code_points.push_back(c);
        }
        p.code_points.push_back(0);
        pieces.push_back(std::move(p));
    }

    std::vector<std::string> encoded;
    for (const auto & p : pieces) {
        std::string s;
        for (unsigned char c : p.bytes) {
            constexpr char hex[] = "0123456789abcdef";
            s += {'\\', 'x', hex[c >> 4], hex[c & 15]};
        }
        encoded.push_back(s.empty() ? "\\" : s);
    }
    std::vector<const char *> tokens;
    for (const auto & s : encoded) {
        tokens.push_back(s.c_str());
    }
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "llama");
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "rwkv");
    gguf_set_val_u32(gguf, "tokenizer.ggml.eos_token_id", 0);
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    auto params = llama_model_default_params();
    params.vocab_only = true;
    llama_model * model = llama_model_init_from_user(gguf, nullptr, nullptr, params);
    assert(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    auto verify = [&](llama_grammar * grammar, bool carry = false) {
        std::vector<bool> expected(pieces.size(), grammar->awaiting_trigger);
        if (!grammar->awaiting_trigger) {
            llama_grammar_candidates candidates;
            const uint32_t completed[] = {0xe9, 0};
            const uint32_t invalid[] = {0};
            for (size_t i = 0; i < pieces.size(); ++i) {
                const auto & p = pieces[i];
                if (i == 0) {
                    expected[i] = std::any_of(grammar->stacks.begin(), grammar->stacks.end(),
                            [](const llama_grammar_stack & s) { return s.empty(); });
                } else if (!p.bytes.empty() && p.bytes[0] != 0) {
                    candidates.push_back({i, carry ? (i == 4 ? completed : invalid) : p.code_points.data(),
                            carry ? (i == 4 ? llama_partial_utf8{} : llama_partial_utf8{0, -1}) : p.partial,
                            llama_token(i)});
                }
            }
            for (const auto & stack : grammar->stacks) {
                auto rejects = llama_grammar_reject_candidates_for_stack(*grammar->rules, stack, candidates);
                for (const auto & c : candidates) {
                    expected[c.index] = expected[c.index] || std::none_of(rejects.begin(), rejects.end(),
                            [&](const llama_grammar_candidate & r) { return c.index == r.index; });
                }
            }
        }

        std::vector<uint64_t> bits;
        llama_grammar_allowed_mask(*grammar, bits);
        assert(bits.size() == (pieces.size() + 63) / 64);
        std::vector<llama_token_data> row;
        for (size_t i = 0; i < pieces.size(); ++i) {
            assert(bool(bits[i/64] & (1ull << (i%64))) == expected[i]);
            row.push_back({llama_token(i), float(i), 0.25f});
        }
        assert(bits.back() >> (pieces.size()%64) == 0);

        auto check_apply = [&] {
            llama_token_data_array cur_p{row.data(), row.size(), -1, false};
            llama_grammar_apply_impl(*grammar, &cur_p);
            for (auto & t : row) {
                assert(t.logit == (expected[t.id] ? float(t.id) : -INFINITY));
                assert(t.p == 0.25f);
                t.logit = float(t.id);
            }
        };
        check_apply();
        std::reverse(row.begin(), row.end());
        check_apply();
        row = {row.back(), row[1], row[row.size()/2], row[1], row[2]};
        check_apply();
    };

    auto verify_prefix_collisions = [&](llama_grammar * grammar,
            const std::vector<std::pair<std::string, bool>> & checks) {
        std::vector<llama_token_data> row;
        for (const auto & check : checks) {
            const auto it = std::find_if(pieces.begin(), pieces.end(), [&](const piece & p) { return p.bytes == check.first; });
            assert(it != pieces.end());
            row.push_back({llama_token(it - pieces.begin()), 0.0f, 0.0f});
        }
        llama_token_data_array cur_p{row.data(), row.size(), -1, false};
        llama_grammar_apply_impl(*grammar, &cur_p);
        for (size_t i = 0; i < row.size(); ++i) {
            assert(row[i].logit == (checks[i].second ? 0.0f : -INFINITY));
            if (row[i].logit != -INFINITY) {
                auto copy = *grammar;
                llama_grammar_accept_impl(copy, row[i].id);
            }
        }
        verify(grammar);
    };

    auto init = [&](const std::string & source, bool lazy = false) {
        auto * grammar = llama_grammar_init_impl(vocab, source.c_str(), "root", lazy, nullptr, 0, nullptr, 0);
        assert(grammar);
        return grammar;
    };

    auto * grammar = init(R"(root ::= "ab" | "ac")");
    verify_prefix_collisions(grammar, {{"a", true}, {"ab", true}, {"ac", true}, {"ad", false}});
    llama_grammar_free_impl(grammar);

    grammar = init(R"(root ::= A "x" | B "y"
A ::= "a"
B ::= "ab"
)");
    verify_prefix_collisions(grammar, {{"a", true}, {"ax", true}, {"ab", true}, {"aby", true}, {"ay", false}});
    llama_grammar_free_impl(grammar);

    grammar = init(R"(root ::= "1\"" | "10\"" | "11\"" | "2\"" | "20\"")");
    verify_prefix_collisions(grammar, {{"1\"", true}, {"10", true}, {"11\"", true}, {"2\"", true},
                                       {"20", true}, {"20\"", true}, {"12", false}, {"21", false}});
    llama_grammar_free_impl(grammar);

    std::string source = "root ::= ";
    for (int i = 0; i < 25; ++i) {
        source += (i == 0 ? "" : " | ") + std::string("tool-") + std::to_string(i);
    }
    source += '\n';
    for (int i = 0; i < 25; ++i) {
        source += "tool-" + std::to_string(i) + R"( ::= "{\"name\":\"tool_)" + std::to_string(i) +
            R"(\",\"arguments\":{\"text\":" string "}}")" + "\n";
    }
    source += R"(string ::= "\"" ([^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\"")";

    for (int i = 0; i < 25; ++i) {
        auto * grammar = init(source);
        const std::string json = "{\"name\":\"tool_" + std::to_string(i) + "\",\"arguments\":{\"text\":\"a\\u00e9\"}}";
        for (const unsigned char c : json) {
            verify(grammar);
            llama_grammar_accept_impl(*grammar, first_ascii + c - 1);
        }
        verify(grammar);
        llama_grammar_free_impl(grammar);
    }

    grammar = init(source);
    for (unsigned char c : std::string("{\"name\":\"")) {
        llama_grammar_accept_impl(*grammar, first_ascii + c - 1);
    }
    verify_prefix_collisions(grammar, {{"tool_1", true}, {"tool_10", true}, {"tool_20", true}, {"tool_25", false}});
    llama_grammar_free_impl(grammar);

    auto * lazy = init(source, true);
    verify(lazy);
    llama_grammar_free_impl(lazy);

    grammar = init(R"(root ::= "\xe9" | [\U0001f600-\U0001f64f] | [\U0010ffff])");
    verify(grammar);
    llama_grammar_accept_impl(*grammar, 3);
    assert(grammar->partial_utf8.n_remain == 1);
    verify(grammar, true);
    llama_grammar_accept_impl(*grammar, 4);
    verify(grammar);
    llama_grammar_free_impl(grammar);

    grammar = init(R"(root ::= <[8]> | "a" !<[8]> | [a-z] <[11]> | [^a-z] "z")");
    verify(grammar);
    llama_grammar_accept_impl(*grammar, first_ascii + 'a' - 1);
    verify(grammar);
    llama_grammar_free_impl(grammar);

    grammar = init(R"(root ::= ([^"\\] | "\\" ["\\])*)");
    verify(grammar);
    llama_grammar_accept_impl(*grammar, first_ascii + '\\' - 1);
    verify(grammar);
    llama_grammar_accept_impl(*grammar, first_ascii + '"' - 1);
    verify(grammar);
    llama_grammar_free_impl(grammar);

    llama_model_free(model);
    gguf_free(gguf);
}

int main()
{
    test_tool_grammar_masks();
    llama_grammar_parser parsed_grammar;

    std::vector<std::pair<std::string, uint32_t>> expected = {
        {"expr", 2},
        {"expr_6", 6},
        {"expr_7", 7},
        {"ident", 8},
        {"ident_10", 10},
        {"num", 9},
        {"num_11", 11},
        {"root", 0},
        {"root_1", 1},
        {"root_5", 5},
        {"term", 4},
        {"ws", 3},
        {"ws_12", 12},
    };

    std::vector<std::vector<llama_grammar_element>> expected_rules = {
        {{LLAMA_GRETYPE_RULE_REF, 5}, {LLAMA_GRETYPE_END, 0}},
        {
            {LLAMA_GRETYPE_RULE_REF, 2},
            {LLAMA_GRETYPE_CHAR, 61},
            {LLAMA_GRETYPE_RULE_REF, 3},
            {LLAMA_GRETYPE_RULE_REF, 4},
            {LLAMA_GRETYPE_CHAR, 10},
            {LLAMA_GRETYPE_END, 0},
        },
        {{LLAMA_GRETYPE_RULE_REF, 4}, {LLAMA_GRETYPE_RULE_REF, 7}, {LLAMA_GRETYPE_END, 0}},
        {{LLAMA_GRETYPE_RULE_REF, 12}, {LLAMA_GRETYPE_END, 0}},
        {
            {LLAMA_GRETYPE_RULE_REF, 8},
            {LLAMA_GRETYPE_ALT, 0},
            {LLAMA_GRETYPE_RULE_REF, 9},
            {LLAMA_GRETYPE_ALT, 0},
            {LLAMA_GRETYPE_CHAR, 40},
            {LLAMA_GRETYPE_RULE_REF, 3},
            {LLAMA_GRETYPE_RULE_REF, 2},
            {LLAMA_GRETYPE_CHAR, 41},
            {LLAMA_GRETYPE_RULE_REF, 3},
            {LLAMA_GRETYPE_END, 0},
        },
        {{LLAMA_GRETYPE_RULE_REF, 1}, {LLAMA_GRETYPE_RULE_REF, 5}, {LLAMA_GRETYPE_ALT, 0}, {LLAMA_GRETYPE_RULE_REF, 1}, {LLAMA_GRETYPE_END, 0}},
        {
            {LLAMA_GRETYPE_CHAR, 45},
            {LLAMA_GRETYPE_CHAR_ALT, 43},
            {LLAMA_GRETYPE_CHAR_ALT, 42},
            {LLAMA_GRETYPE_CHAR_ALT, 47},
            {LLAMA_GRETYPE_RULE_REF, 4},
            {LLAMA_GRETYPE_END, 0},
        },
        {{LLAMA_GRETYPE_RULE_REF, 6}, {LLAMA_GRETYPE_RULE_REF, 7}, {LLAMA_GRETYPE_ALT, 0}, {LLAMA_GRETYPE_END, 0}},
        {
            {LLAMA_GRETYPE_CHAR, 97},
            {LLAMA_GRETYPE_CHAR_RNG_UPPER, 122},
            {LLAMA_GRETYPE_RULE_REF, 10},
            {LLAMA_GRETYPE_RULE_REF, 3},
            {LLAMA_GRETYPE_END, 0},
        },
        {{LLAMA_GRETYPE_RULE_REF, 11}, {LLAMA_GRETYPE_RULE_REF, 3}, {LLAMA_GRETYPE_END, 0}},
        {
            {LLAMA_GRETYPE_CHAR, 97},
            {LLAMA_GRETYPE_CHAR_RNG_UPPER, 122},
            {LLAMA_GRETYPE_CHAR_ALT, 48},
            {LLAMA_GRETYPE_CHAR_RNG_UPPER, 57},
            {LLAMA_GRETYPE_CHAR_ALT, 95},
            {LLAMA_GRETYPE_RULE_REF, 10},
            {LLAMA_GRETYPE_ALT, 0},
            {LLAMA_GRETYPE_END, 0},
        },
        {
            {LLAMA_GRETYPE_CHAR, 48},
            {LLAMA_GRETYPE_CHAR_RNG_UPPER, 57},
            {LLAMA_GRETYPE_RULE_REF, 11},
            {LLAMA_GRETYPE_ALT, 0},
            {LLAMA_GRETYPE_CHAR, 48},
            {LLAMA_GRETYPE_CHAR_RNG_UPPER, 57},
            {LLAMA_GRETYPE_END, 0},
        },
        {
            {LLAMA_GRETYPE_CHAR, 32},
            {LLAMA_GRETYPE_CHAR_ALT, 9},
            {LLAMA_GRETYPE_CHAR_ALT, 10},
            {LLAMA_GRETYPE_RULE_REF, 12},
            {LLAMA_GRETYPE_ALT, 0},
            {LLAMA_GRETYPE_END, 0},
        },
    };

    for (auto pair : expected)
    {
        parsed_grammar.symbol_ids[pair.first] = pair.second;
    }

    for (auto rule : expected_rules)
    {
        parsed_grammar.rules.emplace_back();
        for (auto element : rule)
        {
            parsed_grammar.rules.back().push_back(element);
        }
    }

    std::vector<const llama_grammar_element *> grammar_rules(parsed_grammar.c_rules());

    llama_grammar * grammar = llama_grammar_init_impl(nullptr, grammar_rules.data(), grammar_rules.size(), parsed_grammar.symbol_ids.at("root"));
    if (grammar == nullptr) {
        throw std::runtime_error("Failed to initialize llama_grammar");
    }

    std::vector<std::vector<llama_grammar_element>> expected_stacks = {
        {
            {LLAMA_GRETYPE_CHAR, 61},
            {LLAMA_GRETYPE_RULE_REF, 7},
            {LLAMA_GRETYPE_CHAR, 40},
        },
        {
            {LLAMA_GRETYPE_CHAR, 61},
            {LLAMA_GRETYPE_RULE_REF, 7},
            {LLAMA_GRETYPE_RULE_REF, 3},
            {LLAMA_GRETYPE_CHAR, 48},
        },
        {
            {LLAMA_GRETYPE_CHAR, 61},
            {LLAMA_GRETYPE_RULE_REF, 7},
            {LLAMA_GRETYPE_RULE_REF, 3},
            {LLAMA_GRETYPE_CHAR, 48},
        },
        {
            {LLAMA_GRETYPE_CHAR, 61},
            {LLAMA_GRETYPE_RULE_REF, 7},
            {LLAMA_GRETYPE_CHAR, 97},
        },
        {
            {LLAMA_GRETYPE_RULE_REF, 5},
            {LLAMA_GRETYPE_CHAR, 61},
            {LLAMA_GRETYPE_RULE_REF, 7},
            {LLAMA_GRETYPE_CHAR, 40},
        },
        {
            {LLAMA_GRETYPE_RULE_REF, 5},
            {LLAMA_GRETYPE_CHAR, 61},
            {LLAMA_GRETYPE_RULE_REF, 7},
            {LLAMA_GRETYPE_RULE_REF, 3},
            {LLAMA_GRETYPE_CHAR, 48},
        },
        {
            {LLAMA_GRETYPE_RULE_REF, 5},
            {LLAMA_GRETYPE_CHAR, 61},
            {LLAMA_GRETYPE_RULE_REF, 7},
            {LLAMA_GRETYPE_RULE_REF, 3},
            {LLAMA_GRETYPE_CHAR, 48},
        },
        {
            {LLAMA_GRETYPE_RULE_REF, 5},
            {LLAMA_GRETYPE_CHAR, 61},
            {LLAMA_GRETYPE_RULE_REF, 7},
            {LLAMA_GRETYPE_CHAR, 97},
        }};

    auto index = 0;
    for (const llama_grammar_stack & stack : llama_grammar_get_stacks(grammar))
    {
        // compare stack to expected_stack
        for (uint32_t i = 0; i < stack.size(); i++)
        {
            const llama_grammar_element * element = stack[i];
            const llama_grammar_element & expected_element = expected_stacks[index][i];

            // pretty print error message before asserting
            if (expected_element.type != element->type || expected_element.value != element->value)
            {
                fprintf(stderr, "index: %d\n", index);
                fprintf(stderr, "expected_element: %d, %u\n", expected_element.type, expected_element.value);
                fprintf(stderr, "actual_element: %d, %u\n", element->type, element->value);
                fprintf(stderr, "expected_element != actual_element\n");
            }

            assert(expected_element.type == element->type && expected_element.value == element->value);
        }
        index++;
    }

    std::vector<llama_grammar_candidate> next_candidates;
    next_candidates.resize(23);

    for (size_t i = 0; i < 23; ++i)
    {
        uint32_t *cp = new uint32_t[2]; // dynamically allocate memory for code_point
        cp[0] = 37 + i;
        cp[1] = 0;
        next_candidates[i] = {i, cp, {}, 0};
    }

    std::vector<std::vector<std::pair<uint32_t, uint16_t>>> expected_reject = {
        {
            {0, 37},
            {1, 38},
            {2, 39},
            {4, 41},
            {5, 42},
            {6, 43},
            {7, 44},
            {8, 45},
            {9, 46},
            {10, 47},
            {11, 48},
            {12, 49},
            {13, 50},
            {14, 51},
            {15, 52},
            {16, 53},
            {17, 54},
            {18, 55},
            {19, 56},
            {20, 57},
            {21, 58},
            {22, 59},
            {23, 60},
        },
        {
            {0, 37},
            {1, 38},
            {2, 39},
            {3, 40},
            {4, 41},
            {5, 42},
            {6, 43},
            {7, 44},
            {8, 45},
            {9, 46},
            {10, 47},
            {21, 58},
            {22, 59},
            {23, 60},
        },
        {
            {0, 37},
            {1, 38},
            {2, 39},
            {3, 40},
            {4, 41},
            {5, 42},
            {6, 43},
            {7, 44},
            {8, 45},
            {9, 46},
            {10, 47},
            {21, 58},
            {22, 59},
            {23, 60},
        },
        {
            {0, 37},
            {1, 38},
            {2, 39},
            {3, 40},
            {4, 41},
            {5, 42},
            {6, 43},
            {7, 44},
            {8, 45},
            {9, 46},
            {10, 47},
            {11, 48},
            {12, 49},
            {13, 50},
            {14, 51},
            {15, 52},
            {16, 53},
            {17, 54},
            {18, 55},
            {19, 56},
            {20, 57},
            {21, 58},
            {22, 59},
        },
        {
            {0, 37},
            {1, 38},
            {2, 39},
            {4, 41},
            {5, 42},
            {6, 43},
            {7, 44},
            {8, 45},
            {9, 46},
            {10, 47},
            {11, 48},
            {12, 49},
            {13, 50},
            {14, 51},
            {15, 52},
            {16, 53},
            {17, 54},
            {18, 55},
            {19, 56},
            {20, 57},
            {21, 58},
            {22, 59},
            {23, 60},
        },
        {
            {0, 37},
            {1, 38},
            {2, 39},
            {3, 40},
            {4, 41},
            {5, 42},
            {6, 43},
            {7, 44},
            {8, 45},
            {9, 46},
            {10, 47},
            {21, 58},
            {22, 59},
            {23, 60},
        },
        {
            {0, 37},
            {1, 38},
            {2, 39},
            {3, 40},
            {4, 41},
            {5, 42},
            {6, 43},
            {7, 44},
            {8, 45},
            {9, 46},
            {10, 47},
            {21, 58},
            {22, 59},
            {23, 60},
        },
        {
            {0, 37},
            {1, 38},
            {2, 39},
            {3, 40},
            {4, 41},
            {5, 42},
            {6, 43},
            {7, 44},
            {8, 45},
            {9, 46},
            {10, 47},
            {11, 48},
            {12, 49},
            {13, 50},
            {14, 51},
            {15, 52},
            {16, 53},
            {17, 54},
            {18, 55},
            {19, 56},
            {20, 57},
            {21, 58},
            {22, 59},
        },
    };

    std::vector<llama_grammar_candidate> rejects = llama_grammar_reject_candidates_for_stack(llama_grammar_get_rules(grammar), llama_grammar_get_stacks(grammar)[0], next_candidates);

    std::vector<std::vector<llama_grammar_candidate>> all_rejects;

    for (std::size_t count = 0; count < llama_grammar_get_stacks(grammar).size(); ++count)
    {
        rejects = llama_grammar_reject_candidates_for_stack(llama_grammar_get_rules(grammar), llama_grammar_get_stacks(grammar)[count], next_candidates);
        all_rejects.push_back(rejects);
    }

    index = 0;
    for (auto rej : all_rejects)
    {
        for (uint32_t i = 0; i < rej.size(); i++)
        {
            auto element = rej[i];
            auto expected_element = expected_reject[index][i];
            assert(element.index == expected_element.first && *element.code_points == expected_element.second);
        }
        index++;
    }

    for (auto &candidate : next_candidates)
    {
        delete[] candidate.code_points;
        candidate.code_points = nullptr;
    }

    llama_grammar_free_impl(grammar);

    return 0;
}
