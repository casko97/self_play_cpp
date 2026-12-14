// The CPU forward pass (policy/policy_host.hpp) against the logits of tests/golden/policy/ (the GPU's, which are
// PyTorch's bit for bit on the golden's GPU model: test_policy_parity), for every design those files hold.
// Measured on 2026-12-14 (i7-8700K): the largest logit difference 0.75 to 1.2 % of the largest logit with bf16 products
// (0.74 to 1.2 % in float32), the most probable class the same in 99 to 100 % of the 96 rows (98 to 100 %): rounding,
// not a different function; the tolerances below sit just above that.
#include "base/float_formats.hpp"
#include "policy/policy_host.hpp"
#include "policy/policy_io.hpp"
#include "tests/policy/golden_file.hpp"

#include <algorithm>
#include <cmath>

namespace {

using namespace spc;

const char *const kGoldenPaths[] = {
    golden::SMALL_PATH,
    golden::SMALL_RELU_PATH,
    golden::SMALL_DESIGN2_PATH,
    golden::SMALL_RELU_BF16_HEADS_PATH,
    golden::SMALL_RELU_BF16_HEADS_UNEQUAL_PATH,
    golden::SMALL_DESIGN2_BF16_HEADS_PATH,
    golden::SMALL_RELU_BF16_HEADS_SHARED_PATH,
    golden::SMALL_DESIGN2_BF16_HEADS_SHARED_PATH,
};

struct Loaded {
    PolicyShape shape;
    ParamLayout layout;
    std::vector<float> params;
    std::vector<float> rows;  // float32 of the file's float16 observations
    int row_count = 0;
    std::vector<float> expected_logits;
};

Loaded load(const char *path) {
    golden::GoldenFile file = golden::open(path);
    Loaded loaded;
    loaded.shape = golden::policy_shape(file);
    loaded.layout = param_layout(loaded.shape);
    auto params = policy_params_from_file(loaded.layout, file.file, "param/");
    if (!params) test::note(params.error());
    REQUIRE(params.has_value());
    loaded.params = std::move(*params);
    loaded.row_count = golden::metadata_int(file, "row_count");
    for (uint16_t bits : golden::tensor<uint16_t>(file, "obs", "F16")) loaded.rows.push_back(f16_bits_to_f32(bits));
    loaded.expected_logits = golden::f32(file, "infer/logits");
    return loaded;
}

std::vector<float> host_logits(const Loaded &loaded, bool bf16_products, int thread_count = 4) {
    const HostPolicy policy = host_policy_create(loaded.shape, loaded.layout, loaded.params, bf16_products);
    std::vector<float> logits(static_cast<size_t>(loaded.row_count) * loaded.shape.sizes.action_count);
    host_policy_actor_logits(policy, loaded.rows.data(), loaded.row_count, logits.data(), thread_count);
    return logits;
}

struct Agreement {
    double max_abs_over_peak = 0.0;  // largest |difference| over the largest |expected|
    double argmax_share = 0.0;       // rows whose most probable class is the same
};

Agreement agreement(const std::vector<float> &actual, const std::vector<float> &expected, int classes) {
    Agreement result;
    double max_abs = 0.0, peak = 0.0;
    for (size_t k = 0; k < expected.size(); ++k) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(actual[k]) - expected[k]));
        peak = std::max(peak, std::fabs(static_cast<double>(expected[k])));
    }
    result.max_abs_over_peak = peak > 0.0 ? max_abs / peak : max_abs;
    const size_t rows = expected.size() / static_cast<size_t>(classes);
    size_t same = 0;
    for (size_t row = 0; row < rows; ++row) {
        const auto first_a = actual.begin() + static_cast<ptrdiff_t>(row * classes);
        const auto first_e = expected.begin() + static_cast<ptrdiff_t>(row * classes);
        same += std::max_element(first_a, first_a + classes) - first_a
                == std::max_element(first_e, first_e + classes) - first_e;
    }
    result.argmax_share = rows == 0 ? 1.0 : static_cast<double>(same) / static_cast<double>(rows);
    return result;
}

}  // namespace

TEST_CASE(the_cpu_logits_are_the_gpu_logits_of_every_design) {
    for (const char *path : kGoldenPaths) {
        const Loaded loaded = load(path);
        const Agreement bf16 = agreement(host_logits(loaded, true), loaded.expected_logits, loaded.shape.sizes.action_count);
        const Agreement f32 = agreement(host_logits(loaded, false), loaded.expected_logits, loaded.shape.sizes.action_count);
        test::note(std::format("{}: bf16 products {:.2e} of the peak, argmax {:.4f}; float32 {:.2e}, argmax {:.4f}", path,
                               bf16.max_abs_over_peak, bf16.argmax_share, f32.max_abs_over_peak, f32.argmax_share));
        CHECK(bf16.max_abs_over_peak < 0.02);
        CHECK(f32.max_abs_over_peak < 0.02);
        CHECK(bf16.argmax_share >= 0.97);
        CHECK(f32.argmax_share >= 0.97);
    }
}

TEST_CASE(the_thread_count_does_not_change_a_bit) {
    const Loaded loaded = load(golden::SMALL_PATH);
    const std::vector<float> one = host_logits(loaded, true, 1);
    for (int threads : {2, 3, 7}) {
        const std::vector<float> many = host_logits(loaded, true, threads);
        bool same = true;
        for (size_t k = 0; k < one.size(); ++k) same = same && f32_bits(one[k]) == f32_bits(many[k]);
        CHECK(same);
    }
}

// A slot at or beyond its block's valid count is not read; a block without a valid slot pools to zeros
TEST_CASE(slots_beyond_the_valid_count_are_not_read) {
    Loaded loaded = load(golden::SMALL_PATH);
    const std::vector<float> before = host_logits(loaded, true);
    const int row_floats = loaded.shape.observation.row_float_count;
    int changed_blocks = 0;
    for (const EncoderShape &encoder : loaded.shape.encoders) {
        const SpcObsBlock &block = encoder.obs;
        if (block.count_column < 0) continue;
        for (int row = 0; row < loaded.row_count; ++row) {
            float *values = loaded.rows.data() + static_cast<size_t>(row) * row_floats;
            const int valid = std::clamp(static_cast<int>(values[block.count_column]), 0, block.slot_count);
            for (int slot = valid; slot < block.slot_count; ++slot) {
                for (int f = 0; f < block.raw_feature_count; ++f) {
                    values[block.column_offset + slot * block.raw_feature_count + f] = 3.0f + 0.5f * static_cast<float>(f % 3);
                }
                changed_blocks += 1;
            }
        }
    }
    REQUIRE(changed_blocks > 0);
    const std::vector<float> after = host_logits(loaded, true);
    bool same = true;
    for (size_t k = 0; k < before.size(); ++k) same = same && f32_bits(before[k]) == f32_bits(after[k]);
    CHECK(same);
    // every count set to 0: the slot blocks pool to zeros, the logits change and stay finite
    Loaded none = loaded;
    for (const EncoderShape &encoder : loaded.shape.encoders) {
        const SpcObsBlock &block = encoder.obs;
        if (block.count_column < 0) continue;
        for (int row = 0; row < loaded.row_count; ++row) {
            none.rows[static_cast<size_t>(row) * row_floats + block.count_column] = 0.0f;
        }
    }
    const std::vector<float> without_slots = host_logits(none, true);
    bool differs = false;
    for (size_t k = 0; k < before.size(); ++k) differs = differs || without_slots[k] != before[k];
    CHECK(differs);
    for (float value : without_slots) CHECK(std::isfinite(value));
}
