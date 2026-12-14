// The actor's forward pass on the CPU, in float32: for tools that run a trained policy where no GPU of the kernels'
// architecture is (spc_render_types on a desktop without a Blackwell card). Not on any training or evaluation path.
//
// What it computes is the reference's DriveBackbone.forward and actor head (opengigaflow/ocean/torch.py) for every
// design of policy.hpp: each encoder Linear -> norm (LayerNorm or RMSNorm, eps 1e-5) -> ReLU -> Linear, the slot
// encoders max-pooled over their valid slots (count column truncated and clamped to [0, slots]; no valid slot gives
// zeros), the traffic controls' type and state as one-hot columns, the encoders concatenated in PolicyShape order, the
// trunk act -> (Linear -> act) x layers, the actor head Linear -> ReLU -> Linear, its logits. A shared network reads the
// actor's tensors as the layout gives them. The value head is not computed.
//
// bf16_products: the products of the backbone (and of bf16 heads) read bfloat16 operands and write bfloat16 results,
// as the reference's autocast does (norms in float32, GELU of bf16 values rounded to bf16, float32 heads on the
// trunk's bf16 output); false: float32 throughout. Either way the sums run in float32 in this code's order, so the
// logits are close to the GPU's, not bit-identical (tests/policy/test_policy_host.cpp measures how close).
// FP8 emulation and the NVFP4 trunk are not emulated: a model trained with them runs here with bf16 products.
#pragma once

#include "policy/policy.hpp"

#include <vector>

namespace spc {

struct HostPolicy {
    PolicyShape shape;
    bool bf16_products = true;
    // per encoder (shape order): first layer [feature_count][width], second [width][width], both transposed to
    // [in][out] (rounded to bf16 with bf16_products); biases and norm weights as in the layout (beta empty for RMSNorm)
    struct Encoder {
        std::vector<float> w1t, b1, gamma, beta, w2t, b2;
    };
    std::vector<Encoder> encoders;
    std::vector<std::vector<float>> trunk_wt, trunk_b;  // [layers]: [in][hidden], [hidden]
    std::vector<float> head_w1t, head_b1, head_w2t, head_b2;  // [hidden][head], [head], [head][actions], [actions]
};

// params: the flat buffer of layout (policy_params_from_file, checkpoint_load_model).
HostPolicy host_policy_create(const PolicyShape &shape, const ParamLayout &layout, const std::vector<float> &params,
                              bool bf16_products = true);

// rows: float32 [row_count][shape.observation.row_float_count]; logits: [row_count][shape.sizes.action_count].
// thread_count threads split the rows (each row's result does not depend on the others or on thread_count).
void host_policy_actor_logits(const HostPolicy &policy, const float *rows, int row_count, float *logits,
                              int thread_count = 1);

}  // namespace spc
