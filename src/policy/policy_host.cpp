#include "policy/policy_host.hpp"

#include "base/check.hpp"
#include "base/float_formats.hpp"

#include <algorithm>
#include <cmath>
#include <thread>

namespace spc {

namespace {

constexpr float kNormEpsilon = 1e-5f;  // nn.LayerNorm and the RMSNorm of extensions.encoder_norm
constexpr int kRowBlock = 16;          // rows that share one pass over a weight matrix

float maybe_bf16(float value, bool bf16) { return bf16 ? round_to_bf16(value) : value; }

// PyTorch's [out][in] at params + offset, as [in][out]
std::vector<float> transposed(const std::vector<float> &params, int64_t offset, int out_count, int in_count, bool bf16) {
    std::vector<float> result(static_cast<size_t>(in_count) * out_count);
    for (int out = 0; out < out_count; ++out) {
        for (int in = 0; in < in_count; ++in) {
            result[static_cast<size_t>(in) * out_count + out] =
                maybe_bf16(params[static_cast<size_t>(offset) + static_cast<size_t>(out) * in_count + in], bf16);
        }
    }
    return result;
}

std::vector<float> slice(const std::vector<float> &params, int64_t offset, int count) {
    return {params.begin() + offset, params.begin() + offset + count};
}

// out[r][o] = b[o] + sum_i in[r][i] wt[i][o] for rows [0, row_count): the sum over i in increasing order, so a row's
// result does not depend on the block it is in. bf16: the inputs are rounded first and the results after
void linear(const float *in, int row_count, int in_count, const std::vector<float> &wt, const std::vector<float> &b,
            int out_count, float *out, bool bf16) {
    for (int row = 0; row < row_count; ++row) std::copy(b.begin(), b.end(), out + static_cast<size_t>(row) * out_count);
    for (int first = 0; first < row_count; first += kRowBlock) {
        const int last = std::min(row_count, first + kRowBlock);
        for (int i = 0; i < in_count; ++i) {
            const float *w = wt.data() + static_cast<size_t>(i) * out_count;
            for (int row = first; row < last; ++row) {
                const float x = maybe_bf16(in[static_cast<size_t>(row) * in_count + i], bf16);
                if (x == 0.0f) continue;  // adds +0 or -0 times a finite weight: the sum keeps its value
                float *y = out + static_cast<size_t>(row) * out_count;
                for (int o = 0; o < out_count; ++o) y[o] += x * w[o];
            }
        }
    }
    if (bf16) {
        for (size_t k = 0; k < static_cast<size_t>(row_count) * out_count; ++k) out[k] = round_to_bf16(out[k]);
    }
}

float gelu(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f)); }

void activate(float *values, size_t count, TrunkActivation activation, bool bf16) {
    for (size_t k = 0; k < count; ++k) {
        values[k] = activation == TrunkActivation::relu ? std::max(values[k], 0.0f) : maybe_bf16(gelu(values[k]), bf16);
    }
}

// LayerNorm or RMSNorm of each row in float32, then the encoder's ReLU
void norm_relu(float *values, int row_count, int width, const HostPolicy::Encoder &encoder) {
    for (int row = 0; row < row_count; ++row) {
        float *x = values + static_cast<size_t>(row) * width;
        float mean = 0.0f;
        if (!encoder.beta.empty()) {
            for (int k = 0; k < width; ++k) mean += x[k];
            mean /= static_cast<float>(width);
        }
        float square_sum = 0.0f;
        for (int k = 0; k < width; ++k) square_sum += (x[k] - mean) * (x[k] - mean);
        const float inverse = 1.0f / std::sqrt(square_sum / static_cast<float>(width) + kNormEpsilon);
        for (int k = 0; k < width; ++k) {
            const float normed = (x[k] - mean) * inverse * encoder.gamma[k] + (encoder.beta.empty() ? 0.0f : encoder.beta[k]);
            x[k] = std::max(normed, 0.0f);
        }
    }
}

struct Scratch {
    std::vector<float> features, hidden, encoded, concat, trunk_a, trunk_b, head_hidden;
};

// The encoder's input features of one row's slots: its columns, the traffic controls' type and state as one-hot
void gather_features(const EncoderShape &encoder, const float *row, float *features) {
    const SpcObsBlock &block = encoder.obs;
    for (int slot = 0; slot < block.slot_count; ++slot) {
        const float *raw = row + block.column_offset + slot * block.raw_feature_count;
        float *out = features + static_cast<size_t>(slot) * block.feature_count;
        if (block.one_hot_type_count == 0) {
            std::copy(raw, raw + block.raw_feature_count, out);
            continue;
        }
        const int continuous = block.raw_feature_count - 2;
        std::copy(raw, raw + continuous, out);
        std::fill(out + continuous, out + block.feature_count, 0.0f);
        const int type = static_cast<int>(raw[continuous]);  // .long(): toward zero
        const int state = static_cast<int>(raw[continuous + 1]);
        if (type >= 0 && type < block.one_hot_type_count) out[continuous + type] = 1.0f;
        if (state >= 0 && state < block.one_hot_state_count) out[continuous + block.one_hot_type_count + state] = 1.0f;
    }
}

void forward_rows(const HostPolicy &policy, const float *rows, int row_count, float *logits, Scratch &scratch) {
    const PolicyShape &shape = policy.shape;
    const bool bf16 = policy.bf16_products;
    const int row_floats = shape.observation.row_float_count;
    const int concat_width = shape.concat_width;
    scratch.concat.assign(static_cast<size_t>(row_count) * concat_width, 0.0f);
    for (size_t e = 0; e < shape.encoders.size(); ++e) {
        const EncoderShape &encoder = shape.encoders[e];
        const HostPolicy::Encoder &weights = policy.encoders[e];
        const SpcObsBlock &block = encoder.obs;
        const int slot_rows = row_count * block.slot_count;
        scratch.features.resize(static_cast<size_t>(slot_rows) * block.feature_count);
        for (int row = 0; row < row_count; ++row) {
            gather_features(encoder, rows + static_cast<size_t>(row) * row_floats,
                            scratch.features.data() + static_cast<size_t>(row) * block.slot_count * block.feature_count);
        }
        scratch.hidden.resize(static_cast<size_t>(slot_rows) * encoder.width);
        scratch.encoded.resize(static_cast<size_t>(slot_rows) * encoder.width);
        linear(scratch.features.data(), slot_rows, block.feature_count, weights.w1t, weights.b1, encoder.width,
               scratch.hidden.data(), bf16);
        norm_relu(scratch.hidden.data(), slot_rows, encoder.width, weights);
        linear(scratch.hidden.data(), slot_rows, encoder.width, weights.w2t, weights.b2, encoder.width,
               scratch.encoded.data(), bf16);
        for (int row = 0; row < row_count; ++row) {
            int valid = block.slot_count;
            if (block.count_column >= 0) {
                const float count = rows[static_cast<size_t>(row) * row_floats + block.count_column];
                valid = std::clamp(static_cast<int>(count), 0, block.slot_count);
            }
            float *out = scratch.concat.data() + static_cast<size_t>(row) * concat_width + encoder.concat_offset;
            if (valid == 0) continue;  // zeros
            const float *first = scratch.encoded.data() + static_cast<size_t>(row) * block.slot_count * encoder.width;
            std::copy(first, first + encoder.width, out);
            for (int slot = 1; slot < valid; ++slot) {
                const float *values = first + static_cast<size_t>(slot) * encoder.width;
                for (int k = 0; k < encoder.width; ++k) out[k] = std::max(out[k], values[k]);
            }
        }
    }
    const TrunkActivation activation = shape.design.trunk_activation;
    const int hidden_width = shape.sizes.hidden_width;
    activate(scratch.concat.data(), scratch.concat.size(), activation, bf16);
    const float *trunk_in = scratch.concat.data();
    int in_width = concat_width;
    for (size_t layer = 0; layer < policy.trunk_wt.size(); ++layer) {
        std::vector<float> &out = layer % 2 == 0 ? scratch.trunk_a : scratch.trunk_b;
        out.resize(static_cast<size_t>(row_count) * hidden_width);
        linear(trunk_in, row_count, in_width, policy.trunk_wt[layer], policy.trunk_b[layer], hidden_width, out.data(),
               bf16);
        activate(out.data(), out.size(), activation, bf16);
        trunk_in = out.data();
        in_width = hidden_width;
    }
    const bool head_bf16 = bf16 && !shape.design.fp32_heads;
    const int head_width = shape.sizes.actor_head_width;
    scratch.head_hidden.resize(static_cast<size_t>(row_count) * head_width);
    linear(trunk_in, row_count, in_width, policy.head_w1t, policy.head_b1, head_width, scratch.head_hidden.data(),
           head_bf16);
    for (float &value : scratch.head_hidden) value = std::max(value, 0.0f);
    linear(scratch.head_hidden.data(), row_count, head_width, policy.head_w2t, policy.head_b2, shape.sizes.action_count,
           logits, head_bf16);
}

}  // namespace

HostPolicy host_policy_create(const PolicyShape &shape, const ParamLayout &layout, const std::vector<float> &params,
                              bool bf16_products) {
    SPC_CHECK(static_cast<int64_t>(params.size()) == layout.total_count, "{} parameters for a layout of {}",
              params.size(), layout.total_count);
    HostPolicy policy;
    policy.shape = shape;
    policy.bf16_products = bf16_products;
    const NetworkParamOffsets &actor = layout.networks[static_cast<int>(Network::actor)];
    SPC_CHECK(actor.encoders.size() == shape.encoders.size(), "{} encoder offsets for {} encoders",
              actor.encoders.size(), shape.encoders.size());
    for (size_t e = 0; e < shape.encoders.size(); ++e) {
        const EncoderShape &encoder = shape.encoders[e];
        const EncoderParamOffsets &offsets = actor.encoders[e];
        HostPolicy::Encoder weights;
        weights.w1t = transposed(params, offsets.w1, encoder.width, encoder.obs.feature_count, bf16_products);
        weights.b1 = slice(params, offsets.b1, encoder.width);
        weights.gamma = slice(params, offsets.gamma, encoder.width);
        if (offsets.beta >= 0) weights.beta = slice(params, offsets.beta, encoder.width);
        weights.w2t = transposed(params, offsets.w2, encoder.width, encoder.width, bf16_products);
        weights.b2 = slice(params, offsets.b2, encoder.width);
        policy.encoders.push_back(std::move(weights));
    }
    int in_width = shape.concat_width;
    for (size_t layer = 0; layer < actor.trunk_weight.size(); ++layer) {
        policy.trunk_wt.push_back(
            transposed(params, actor.trunk_weight[layer], shape.sizes.hidden_width, in_width, bf16_products));
        policy.trunk_b.push_back(slice(params, actor.trunk_bias[layer], shape.sizes.hidden_width));
        in_width = shape.sizes.hidden_width;
    }
    const bool head_bf16 = bf16_products && !shape.design.fp32_heads;
    const int head_width = shape.sizes.actor_head_width;
    policy.head_w1t = transposed(params, actor.head_w1, head_width, in_width, head_bf16);
    policy.head_b1 = slice(params, actor.head_b1, head_width);
    policy.head_w2t = transposed(params, actor.head_w2, shape.sizes.action_count, head_width, head_bf16);
    policy.head_b2 = slice(params, actor.head_b2, shape.sizes.action_count);
    return policy;
}

void host_policy_actor_logits(const HostPolicy &policy, const float *rows, int row_count, float *logits,
                              int thread_count) {
    const int row_floats = policy.shape.observation.row_float_count;
    const int actions = policy.shape.sizes.action_count;
    thread_count = std::clamp(thread_count, 1, std::max(1, row_count));
    const int rows_per_thread = (row_count + thread_count - 1) / thread_count;
    auto run = [&](int first) {
        Scratch scratch;
        const int last = std::min(row_count, first + rows_per_thread);
        for (int begin = first; begin < last; begin += kRowBlock * 4) {
            const int count = std::min(kRowBlock * 4, last - begin);
            forward_rows(policy, rows + static_cast<size_t>(begin) * row_floats, count,
                         logits + static_cast<size_t>(begin) * actions, scratch);
        }
    };
    std::vector<std::thread> threads;
    for (int t = 1; t < thread_count; ++t) threads.emplace_back(run, t * rows_per_thread);
    run(0);
    for (std::thread &thread : threads) thread.join();
}

}  // namespace spc
