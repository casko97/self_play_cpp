// spc_eval_select_actions (src/gpu/kernels/eval_actions.cu) against PyTorch: the actions the reference's evaluation
// gives (pytorch.py sample_logits, action_selection mean and mode, under bf16 autocast, eager and torch.compile'd
// alike) for 3,072 rows of logits of a float32 head and of a bf16 head, bit for bit
// (tests/golden/eval/eval_actions.safetensors; the committed file is PyTorch's, from tools/export_eval_goldens.py
// actions, removed 2026-11-25, git history); and against the plain C++ model
// (src/gpu/reference/eval_actions_reference.hpp), equal up to one bf16 step of the mean.
// spc_eval_policy_outputs against the replay capture's values for the same logits (eval_replay.py capture_frame):
// the class probabilities bit for bit, the argmax class exactly, the entropy within a tolerance (PyTorch's eager and
// compiled entropies differ from each other by as much).
// Golden update mode (SPC_UPDATE_GOLDENS=1, tools/regenerate_goldens.sh): the first test case writes the file anew
// (update_golden_once): the inputs as they are, every output from these kernels.
#include "base/float_formats.hpp"
#include "gpu/device.hpp"
#include "gpu/reference/eval_actions_reference.hpp"
#include "io/safetensors.hpp"
#include "tests/harness/test_harness.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <map>
#include <print>
#include <string>
#include <vector>

namespace {

using namespace spc;

constexpr int CLASSES = SPC_EVAL_ACTION_CLASSES;

struct Golden {
    SafetensorsFile file;
    int rows = 0;

    std::vector<float> floats(const std::string &name) const {
        const TensorEntry *entry = file.find(name);
        SPC_CHECK(entry != nullptr, "golden tensor {} missing", name);
        std::span<const float> values = tensor_entry_as_span<float>(*entry, "F32");
        return {values.begin(), values.end()};
    }
};

const std::string GOLDEN_PATH = std::string(SPC_REPO_ROOT) + "/tests/golden/eval/eval_actions.safetensors";

Golden load_golden() {
    auto file = safetensors_read(GOLDEN_PATH);
    SPC_CHECK(file.has_value(), "{} (tests/golden/README.md)", file.error());
    Golden golden{.file = std::move(*file), .rows = 0};
    golden.rows = (int) golden.file.find("logits_f32")->shape[0];
    return golden;
}

// The logits of a head ("f32" or "bf16") as float32 values.
std::vector<float> head_logits(const Golden &golden, const std::string &head) {
    if (head == "f32") return golden.floats("logits_f32");
    std::vector<float> logits;
    std::span<const int16_t> bits = tensor_entry_as_span<int16_t>(*golden.file.find("logits_bf16_bits"), "I16");
    for (int16_t value : bits) logits.push_back(bf16_bits_to_f32((uint16_t) value));
    return logits;
}

// The table as ocean/torch.py builds it from the physical jerks, in float32.
SpcEvalActionTable table_from(const std::vector<float> &physical) {
    SpcEvalActionTable table{};
    table.class_count = CLASSES;
    float long_min = physical[0], long_max = physical[0], lat_max = physical[1];
    for (int k = 0; k < CLASSES; ++k) {
        table.physical[k][0] = physical[2 * k];
        table.physical[k][1] = physical[2 * k + 1];
        long_min = std::min(long_min, physical[2 * k]);
        long_max = std::max(long_max, physical[2 * k]);
        lat_max = std::max(lat_max, physical[2 * k + 1]);
    }
    table.long_negative_scale = -long_min;
    table.long_positive_scale = long_max;
    table.lateral_scale = lat_max;
    for (int k = 0; k < CLASSES; ++k) {
        const float jerk = table.physical[k][0];
        table.normalized[k][0] = jerk < 0.0f ? jerk / -long_min : jerk / long_max;
        table.normalized[k][1] = table.physical[k][1] / lat_max;
    }
    return table;
}

std::vector<float> run_kernel(gpu::Device &device, const std::vector<float> &logits, int rows, int selection,
                              const SpcEvalActionTable &table) {
    const size_t logit_count = (size_t) rows * (size_t) table.class_count;
    float *device_logits = gpu::device_alloc<float>(device, logit_count, "logits");
    float *device_actions = gpu::device_alloc<float>(device, (size_t) rows * 2, "actions");
    gpu::device_upload(device, device_logits, std::span<const float>(logits.data(), logit_count));
    SPC_CUDA(spc_eval_select_actions(device.stream, device_logits, rows, selection, table, device_actions));
    return gpu::device_download(device, device_actions, (size_t) rows * 2);
}

// How many values are further than one bf16 step of the expected value from it (2^-8 at 1, 2^-9 below 0.5, ...), or
// than 1e-6 from an expected 0: the bound the plain model meets (check_head)
int beyond_one_bf16_step(const std::vector<float> &actual, const std::vector<float> &expected, size_t count) {
    int beyond = 0;
    for (size_t index = 0; index < count; ++index) {
        const float step = std::ldexp(1.0f, std::ilogb(std::max(std::fabs(expected[index]), 1e-30f)) - 7);
        const float difference = std::fabs(actual[index] - expected[index]);
        beyond += difference <= step || (expected[index] == 0.0f && difference <= 1e-6f) ? 0 : 1;
    }
    return beyond;
}

int bit_mismatches(const std::vector<float> &actual, const std::vector<float> &expected, size_t count) {
    int mismatches = 0;
    for (size_t index = 0; index < count; ++index) {
        mismatches += std::bit_cast<uint32_t>(actual[index]) != std::bit_cast<uint32_t>(expected[index]) ? 1 : 0;
    }
    return mismatches;
}

struct PolicyOutputs {
    std::vector<float> probs, entropy, classes;
};

PolicyOutputs run_policy_outputs(gpu::Device &device, const std::vector<float> &logits, int rows, bool bf16,
                                 int class_count = CLASSES) {
    float *device_logits = gpu::device_alloc<float>(device, logits.size(), "logits");
    float *device_probs = gpu::device_alloc<float>(device, logits.size(), "probs");
    float *device_entropy = gpu::device_alloc<float>(device, (size_t) rows, "entropy");
    float *device_classes = gpu::device_alloc<float>(device, (size_t) rows, "classes");
    gpu::device_upload(device, device_logits, std::span<const float>(logits));
    SPC_CUDA(spc_eval_policy_outputs(device.stream, device_logits, rows, class_count, bf16 ? 1 : 0, device_probs,
                                     device_entropy, device_classes));
    return {gpu::device_download(device, device_probs, (size_t) rows * (size_t) class_count),
            gpu::device_download(device, device_entropy, (size_t) rows),
            gpu::device_download(device, device_classes, (size_t) rows)};
}

// Golden update mode: writes eval_actions.safetensors anew, once per process: the inputs (logits_f32,
// logits_bf16_bits, action_table_physical) as they are, every output of these kernels for all rows in the file's
// tensor order, under both of PyTorch's names (eager and compiled; the kernels have one result), and as metadata the
// writer and the GPU.
void update_golden_once() {
    static bool written = false;
    if (written) return;
    written = true;
    const Golden golden = load_golden();
    const SpcEvalActionTable table = table_from(golden.floats("action_table_physical"));
    gpu::Device device;
    gpu::device_open(device, 0);
    SPC_CHECK(gpu::device_has_sm120_instructions(device),
              "the golden holds an RTX 5090's outputs (sm_120); {} would write other bits for some means", device.name);
    std::map<std::string, std::vector<float>> outputs;
    for (const std::string head : {"f32", "bf16"}) {
        const std::vector<float> logits = head_logits(golden, head);
        for (int selection : {(int) SPC_EVAL_ACTION_MEAN, (int) SPC_EVAL_ACTION_MODE}) {
            const std::string name = std::string(selection == SPC_EVAL_ACTION_MEAN ? "mean_" : "mode_") + head;
            const std::vector<float> actions = run_kernel(device, logits, golden.rows, selection, table);
            outputs[name + "_eager"] = actions;
            outputs[name + "_compiled"] = actions;
        }
        const PolicyOutputs policy = run_policy_outputs(device, logits, golden.rows, head == "bf16");
        outputs["probs_" + head] = policy.probs;
        for (const char *kind : {"eager", "compiled"}) {
            outputs[std::format("class_{}_{}", head, kind)] = policy.classes;
            outputs[std::format("entropy_{}_{}", head, kind)] = policy.entropy;
        }
    }
    const std::string gpu_name = device.name;
    gpu::device_close(device);
    std::vector<TensorEntry> tensors;
    size_t replaced = 0;
    for (const TensorEntry &entry : golden.file.tensors) {
        TensorEntry written_entry = entry;
        const auto output = outputs.find(entry.name);
        if (output != outputs.end()) {
            SPC_CHECK(entry.dtype == "F32" && output->second.size() * sizeof(float) == entry.byte_count,
                      "golden tensor {}: our output has another size", entry.name);
            written_entry.data = output->second.data();
            ++replaced;
        }
        tensors.push_back(written_entry);
    }
    SPC_CHECK(replaced == outputs.size(), "the golden lacks {} of our outputs", outputs.size() - replaced);
    const std::vector<std::pair<std::string, std::string>> metadata = {
        {"written_by", "test_eval_actions in its golden update mode (tools/regenerate_goldens.sh)"}, {"gpu", gpu_name}};
    const std::string header = safetensors_build_header(tensors, metadata);
    std::string bytes(8, '\0');
    const uint64_t header_bytes = header.size();
    for (int byte = 0; byte < 8; ++byte) bytes[(size_t) byte] = (char) ((header_bytes >> (8 * byte)) & 0xFFu);
    bytes += header;
    for (const TensorEntry &entry : tensors) bytes.append(static_cast<const char *>(entry.data), entry.byte_count);
    test::write_golden_file(GOLDEN_PATH, bytes);
}

void check_head(const char *head) {
    if (test::updating_goldens()) update_golden_once();
    const Golden golden = load_golden();
    const SpcEvalActionTable table = table_from(golden.floats("action_table_physical"));
    const std::vector<float> logits = head_logits(golden, head);
    gpu::Device device;
    gpu::device_open(device, 0);
    // the golden's outputs are PyTorch's on an RTX 5090 (sm_120); the kernel matches them bit for bit there
    const bool golden_gpu = gpu::device_has_sm120_instructions(device);
    for (int selection : {(int) SPC_EVAL_ACTION_MEAN, (int) SPC_EVAL_ACTION_MODE}) {
        const std::string name = std::string(selection == SPC_EVAL_ACTION_MEAN ? "mean_" : "mode_") + head;
        const std::vector<float> eager = golden.floats(name + "_eager");
        CHECK_EQ(bit_mismatches(eager, golden.floats(name + "_compiled"), eager.size()), 0);
        // every row, then a count that leaves a partial warp and a single row
        for (int rows : {golden.rows, golden.rows - 5, 1}) {
            const std::vector<float> actions = run_kernel(device, logits, rows, selection, table);
            const int mismatches = bit_mismatches(actions, eager, (size_t) rows * 2);
            if (golden_gpu) {
                CHECK_EQ(mismatches, 0);
                if (mismatches != 0) std::print(stderr, "  {} with {} rows: {} values differ\n", name, rows, mismatches);
            } else {
                // another GPU's tensor cores add the products of the mean in another way (an A100: 24 of 6,144 means
                // differed, job 18704964): there the bound of the plain model below holds
                CHECK_EQ(beyond_one_bf16_step(actions, eager, (size_t) rows * 2), 0);
                if (selection == SPC_EVAL_ACTION_MODE) CHECK_EQ(mismatches, 0);
                test::note(std::format("{} with {} rows on {}: {} values differ from the RTX 5090's PyTorch golden",
                                       name, rows, device.name, mismatches));
            }
        }
        // the plain model: mode exactly, mean within one bf16 step (2^-8 at 1, 2^-9 below 0.5, ...), or within 1e-6
        // of the tensor core's exact 0 where it drops products far below the largest (the rows with two equal
        // maxima of opposite lateral jerk)
        std::vector<float> modelled((size_t) golden.rows * 2);
        reference::eval_select_actions(logits.data(), golden.rows, selection, table, modelled.data());
        int exact = 0;
        for (size_t index = 0; index < modelled.size(); ++index) {
            exact += modelled[index] == eager[index] ? 1 : 0;
            const float step = std::ldexp(1.0f, std::ilogb(std::max(std::fabs(eager[index]), 1e-30f)) - 7);
            const float difference = std::fabs(modelled[index] - eager[index]);
            CHECK(difference <= step || (eager[index] == 0.0f && difference <= 1e-6f));
        }
        if (selection == SPC_EVAL_ACTION_MODE) CHECK_EQ(exact, (int) modelled.size());
        CHECK(exact >= (int) modelled.size() * 99 / 100);
    }
    gpu::device_close(device);
}

}  // namespace

// The replay outputs for one head's logits: probs bit for bit, classes exactly, entropy to within
// 2e-6 + tolerance * |entropy| of both of PyTorch's (eager and compiled).
void check_policy_outputs(const char *head, float tolerance) {
    if (test::updating_goldens()) update_golden_once();
    const Golden golden = load_golden();
    const bool bf16 = std::string(head) == "bf16";
    const std::vector<float> logits = head_logits(golden, head);
    const std::vector<float> probs = golden.floats(std::string("probs_") + head);
    gpu::Device device;
    gpu::device_open(device, 0);
    float *device_logits = gpu::device_alloc<float>(device, logits.size(), "logits");
    float *device_probs = gpu::device_alloc<float>(device, logits.size(), "probs");
    float *device_entropy = gpu::device_alloc<float>(device, (size_t) golden.rows, "entropy");
    float *device_classes = gpu::device_alloc<float>(device, (size_t) golden.rows, "classes");
    gpu::device_upload(device, device_logits, std::span<const float>(logits));
    for (int rows : {golden.rows, golden.rows - 5, 1}) {
        SPC_CUDA(spc_eval_policy_outputs(device.stream, device_logits, rows, CLASSES, bf16 ? 1 : 0, device_probs,
                                         device_entropy, device_classes));
        const std::vector<float> actual_probs = gpu::device_download(device, device_probs, (size_t) rows * CLASSES);
        const std::vector<float> entropy = gpu::device_download(device, device_entropy, (size_t) rows);
        const std::vector<float> classes = gpu::device_download(device, device_classes, (size_t) rows);
        CHECK_EQ(bit_mismatches(actual_probs, probs, (size_t) rows * CLASSES), 0);
        for (const char *kind : {"eager", "compiled"}) {
            const std::vector<float> expected_classes = golden.floats(std::format("class_{}_{}", head, kind));
            const std::vector<float> expected_entropy = golden.floats(std::format("entropy_{}_{}", head, kind));
            CHECK_EQ(bit_mismatches(classes, expected_classes, (size_t) rows), 0);
            float worst = 0.0f;
            int outside = 0;
            for (int row = 0; row < rows; ++row) {
                const float difference = std::fabs(entropy[row] - expected_entropy[row]);
                worst = std::max(worst, difference / std::max(std::fabs(expected_entropy[row]), 1e-6f));
                outside += difference > 2e-6f + tolerance * std::fabs(expected_entropy[row]) ? 1 : 0;
            }
            CHECK_EQ(outside, 0);
            if (rows == golden.rows) std::print("  entropy {} vs {}: largest relative difference {:.3g}\n", head, kind, worst);
        }
    }
    gpu::device_close(device);
}

TEST_CASE(float32_head_actions_match_pytorch) { check_head("f32"); }
TEST_CASE(bf16_head_actions_match_pytorch) { check_head("bf16"); }

TEST_CASE(float32_head_replay_outputs_match_pytorch) { check_policy_outputs("f32", 1e-4f); }
TEST_CASE(bf16_head_replay_outputs_match_pytorch) { check_policy_outputs("bf16", 1e-4f); }

// 16 classes (env.swerve_jerk_mps3, ours), which PyTorch recorded nothing for. A policy that never swerves (its four
// more logits at -infinity) gives the bits of the 12 classes, in every output; with swerves the actions agree with the
// plain model to one bf16 step, and the probabilities and the entropy with theirs in double precision.
TEST_CASE(sixteen_classes_extend_the_twelve) {
    const Golden golden = load_golden();
    const SpcEvalActionTable twelve = table_from(golden.floats("action_table_physical"));
    SpcEvalActionTable sixteen = twelve;
    sixteen.class_count = SPC_EVAL_ACTION_CLASSES_MAX;
    const float swerves[4][2] = {{-15.0f, -15.0f}, {-15.0f, 15.0f}, {0.0f, -15.0f}, {0.0f, 15.0f}};
    for (int k = 0; k < 4; ++k) {
        sixteen.physical[CLASSES + k][0] = swerves[k][0];
        sixteen.physical[CLASSES + k][1] = swerves[k][1];
        sixteen.normalized[CLASSES + k][0] = swerves[k][0] / 15.0f;
        sixteen.normalized[CLASSES + k][1] = swerves[k][1] / 15.0f;
    }
    const std::vector<float> logits = head_logits(golden, "bf16");
    const size_t rows = (size_t) golden.rows;
    std::vector<float> without_swerves, with_swerves;
    for (size_t row = 0; row < rows; ++row) {
        for (int k = 0; k < SPC_EVAL_ACTION_CLASSES_MAX; ++k) {
            without_swerves.push_back(k < CLASSES ? logits[row * CLASSES + k] : -std::numeric_limits<float>::infinity());
            // the swerves' logits: another row's, so that they win as often as the others
            with_swerves.push_back(k < CLASSES ? logits[row * CLASSES + k]
                                               : logits[((row * 7 + 3) % rows) * CLASSES + (size_t) (k - CLASSES)]);
        }
    }
    gpu::Device device;
    gpu::device_open(device, 0);
    for (int selection : {(int) SPC_EVAL_ACTION_MEAN, (int) SPC_EVAL_ACTION_MODE}) {
        const std::vector<float> expected = run_kernel(device, logits, golden.rows, selection, twelve);
        CHECK_EQ(bit_mismatches(run_kernel(device, without_swerves, golden.rows, selection, sixteen), expected,
                                expected.size()), 0);
        SpcEvalActionTable scaled = sixteen;  // as a run's: a lateral 1 is the swerve
        scaled.lateral_scale = 15.0f;
        for (int k = 0; k < CLASSES; ++k) scaled.normalized[k][1] = scaled.physical[k][1] / 15.0f;
        const std::vector<float> actions = run_kernel(device, with_swerves, golden.rows, selection, scaled);
        std::vector<float> modelled(rows * 2);
        reference::eval_select_actions(with_swerves.data(), golden.rows, selection, scaled, modelled.data());
        int exact = 0, beyond_the_twelve = 0;
        for (size_t index = 0; index < modelled.size(); ++index) {
            exact += modelled[index] == actions[index] ? 1 : 0;
            beyond_the_twelve += index % 2 == 1 && std::fabs(actions[index]) > 4.0f / 15.0f ? 1 : 0;
            const float step = std::ldexp(1.0f, std::ilogb(std::max(std::fabs(actions[index]), 1e-30f)) - 7);
            // 1e-6: where jerks to both sides cancel, what is left is the tensor core's rounding (4e-9 at most seen)
            CHECK(std::fabs(modelled[index] - actions[index]) <= std::max(step, 1e-6f));
        }
        if (selection == SPC_EVAL_ACTION_MODE) CHECK_EQ(exact, (int) modelled.size());
        CHECK(exact >= (int) modelled.size() * 99 / 100);
        CHECK(beyond_the_twelve > 0);  // some rows do swerve
    }
    const PolicyOutputs plain = run_policy_outputs(device, logits, golden.rows, true);
    const PolicyOutputs padded = run_policy_outputs(device, without_swerves, golden.rows, true, SPC_EVAL_ACTION_CLASSES_MAX);
    const PolicyOutputs swerving = run_policy_outputs(device, with_swerves, golden.rows, false, SPC_EVAL_ACTION_CLASSES_MAX);
    gpu::device_close(device);
    CHECK_EQ(bit_mismatches(padded.classes, plain.classes, rows), 0);
    for (size_t row = 0; row < rows; ++row) {
        for (int k = 0; k < SPC_EVAL_ACTION_CLASSES_MAX; ++k) {
            CHECK_EQ(padded.probs[row * SPC_EVAL_ACTION_CLASSES_MAX + k], k < CLASSES ? plain.probs[row * CLASSES + k] : 0.0f);
        }
        const float *row_logits = &with_swerves[row * SPC_EVAL_ACTION_CLASSES_MAX];
        double sum = 0.0, entropy = 0.0;
        const double largest = *std::max_element(row_logits, row_logits + SPC_EVAL_ACTION_CLASSES_MAX);
        for (int k = 0; k < SPC_EVAL_ACTION_CLASSES_MAX; ++k) sum += std::exp(row_logits[k] - largest);
        for (int k = 0; k < SPC_EVAL_ACTION_CLASSES_MAX; ++k) {
            const double probability = std::exp(row_logits[k] - largest) / sum;
            if (probability > 0.0) entropy -= probability * std::log(probability);
            CHECK(std::fabs(swerving.probs[row * SPC_EVAL_ACTION_CLASSES_MAX + k] - probability) < 1e-6);
        }
        // each term is a logit minus the logsumexp in float32, which rounds to 6e-8 of the logits (512 among these rows)
        CHECK(std::fabs(swerving.entropy[row] - entropy) < 1e-5 + 2e-7 * std::fabs(largest));
    }
}

TEST_CASE(bad_arguments_are_rejected) {
    gpu::Device device;
    gpu::device_open(device, 0);
    float *buffer = gpu::device_alloc<float>(device, 64, "buffer");
    SpcEvalActionTable table{};
    table.class_count = CLASSES;
    CHECK(spc_eval_select_actions(device.stream, buffer, 0, SPC_EVAL_ACTION_MEAN, table, buffer) != 0);
    CHECK(spc_eval_select_actions(device.stream, buffer, 1, 7, table, buffer) != 0);
    CHECK(spc_eval_select_actions(device.stream, nullptr, 1, SPC_EVAL_ACTION_MODE, table, buffer) != 0);
    table.class_count = 13;
    CHECK(spc_eval_select_actions(device.stream, buffer, 1, SPC_EVAL_ACTION_MODE, table, buffer) != 0);
    CHECK(spc_eval_policy_outputs(device.stream, buffer, 1, 13, 0, buffer, buffer, buffer) != 0);
    gpu::device_close(device);
}
