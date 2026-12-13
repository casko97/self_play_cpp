// PPO kernels that have no network in them: advantages (against the reference's compute_puff_advantage op), the
// rollout step (action sampling and bookkeeping), the statistics over valid transitions, and the selection and
// permutation of transitions for the update.
#include "base/float_formats.hpp"
#include "base/philox.h"
#include "gpu/device.hpp"
#include "tests/policy/golden_file.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <set>
#include <utility>

namespace {

using namespace spc;

template <class Element>
Element *upload(gpu::Device &device, const std::vector<Element> &host, const char *name) {
    Element *pointer = gpu::device_alloc<Element>(device, host.size(), name);
    gpu::device_upload(device, pointer, host);
    return pointer;
}

// [rows][columns] -> [columns][rows]: the golden rollout arrays are agent-major, the kernels' are time-major.
template <class Element>
std::vector<Element> transposed(const std::vector<Element> &values, int rows, int columns) {
    std::vector<Element> result(values.size());
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) result[(size_t) column * rows + row] = values[(size_t) row * columns + column];
    }
    return result;
}

// The reference's advantage computation on the host (custom_gae.cu and rl.py _compute_advantages), time-major.
std::vector<float> host_advantages(const std::vector<float> &values, const std::vector<float> &rewards,
                                   const std::vector<uint8_t> &terminals, const std::vector<uint8_t> &masks,
                                   int horizon, int agents, float gamma, float gae_lambda) {
    std::vector<float> advantages(values.size(), 0.0f);
    for (int agent = 0; agent < agents; ++agent) {
        float last = 0.0f;
        for (int step = horizon - 2; step >= 0; --step) {
            size_t here = (size_t) step * agents + agent, next = here + agents;
            float next_nonterminal = (terminals[next] != 0 || masks[next] == 0) ? 0.0f : 1.0f;
            float delta = rewards[next] + gamma * values[next] * next_nonterminal - values[here];
            last = delta + gamma * gae_lambda * last * next_nonterminal;
            advantages[here] = masks[here] != 0 ? last : 0.0f;
        }
    }
    return advantages;
}

}  // namespace

TEST_CASE(advantages_match_the_reference_op) {
    golden::GoldenFile file = golden::open(golden::SMALL_PATH);
    const int agents = golden::metadata_int(file, "gae_segments");
    const int horizon = golden::metadata_int(file, "gae_horizon");
    const float gamma = (float) golden::metadata_double(file, "train.gamma");
    const float gae_lambda = (float) golden::metadata_double(file, "train.gae_lambda");
    std::vector<float> values = transposed(golden::f32(file, "gae/values"), agents, horizon);
    std::vector<float> rewards = transposed(golden::f32(file, "gae/rewards"), agents, horizon);
    std::vector<uint8_t> terminals = transposed(golden::tensor<uint8_t>(file, "gae/terminals", "U8"), agents, horizon);
    std::vector<uint8_t> masks = transposed(golden::tensor<uint8_t>(file, "gae/masks", "U8"), agents, horizon);
    std::vector<float> expected = transposed(golden::f32(file, "gae/advantages"), agents, horizon);

    gpu::Device device;
    gpu::device_open(device, 0);
    float *advantages = gpu::device_alloc<float>(device, values.size(), "advantages");
    SPC_CUDA(spc_compute_advantages(device.stream, upload(device, values, "values"), upload(device, rewards, "rewards"),
                                    upload(device, terminals, "terminals"), upload(device, masks, "masks"), advantages,
                                    horizon, agents, gamma, gae_lambda));
    std::vector<float> actual = gpu::device_download(device, advantages, values.size());
    if (test::updating_goldens()) {  // golden update mode: the advantages anew, agent-major as the file holds them
        golden::write_outputs(golden::SMALL_PATH, {golden::f32_output("gae/advantages", transposed(actual, horizon, agents))},
                              device.name);
        expected = transposed(golden::f32(golden::open(golden::SMALL_PATH), "gae/advantages"), agents, horizon);
    }
    CHECK_ARRAY_NEAR(actual, expected, (test::Tolerance{.abs = 2e-6, .rel = 2e-6}));
    // the golden data has masked transitions and episode ends inside the segments
    CHECK(std::count(masks.begin(), masks.end(), (uint8_t) 0) > 20);
    CHECK(std::count(terminals.begin(), terminals.end(), (uint8_t) 1) > 20);
    gpu::device_close(device);
}

TEST_CASE(advantages_match_the_host_formula_on_edge_shapes) {
    std::mt19937 rng(11);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    gpu::Device device;
    gpu::device_open(device, 0);
    for (auto [horizon, agents] : {std::pair{1, 5}, std::pair{2, 1}, std::pair{64, 300}, std::pair{3, 1025}}) {
        size_t count = (size_t) horizon * agents;
        std::vector<float> values(count), rewards(count);
        std::vector<uint8_t> terminals(count), masks(count);
        for (size_t index = 0; index < count; ++index) {
            values[index] = normal(rng);
            rewards[index] = 0.1f * normal(rng);
            terminals[index] = rng() % 10 == 0;
            masks[index] = rng() % 8 != 0;
        }
        float *advantages = gpu::device_alloc<float>(device, count, "advantages");
        SPC_CUDA(spc_compute_advantages(device.stream, upload(device, values, "values"),
                                        upload(device, rewards, "rewards"), upload(device, terminals, "terminals"),
                                        upload(device, masks, "masks"), advantages, horizon, agents, 0.999f, 0.95f));
        std::vector<float> expected = host_advantages(values, rewards, terminals, masks, horizon, agents, 0.999f, 0.95f);
        CHECK_ARRAY_NEAR(gpu::device_download(device, advantages, count), expected,
                         (test::Tolerance{.abs = 2e-6, .rel = 2e-6}));
        // the last step never has an advantage
        std::vector<float> actual = gpu::device_download(device, advantages, count);
        for (int agent = 0; agent < agents; ++agent) CHECK_EQ(actual[(size_t) (horizon - 1) * agents + agent], 0.0f);
    }
    gpu::device_close(device);
}

TEST_CASE(valid_statistics_and_sum_of_squares_match_float64_sums) {
    std::mt19937 rng(12);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const int64_t n = 100003;
    std::vector<float> advantages(n), values(n);
    std::vector<uint8_t> masks(n);
    double expected[5] = {0, 0, 0, 0, 0}, expected_squares = 0.0;
    for (int64_t index = 0; index < n; ++index) {
        advantages[index] = normal(rng);
        values[index] = 3.0f * normal(rng);
        masks[index] = rng() % 5 != 0;
        expected_squares += (double) values[index] * values[index];
        if (!masks[index]) continue;
        double ret = (double) advantages[index] + values[index];
        expected[0] += 1.0;
        expected[1] += ret;
        expected[2] += ret * ret;
        expected[3] += advantages[index];
        expected[4] += (double) advantages[index] * advantages[index];
    }
    gpu::Device device;
    gpu::device_open(device, 0);
    double *scratch = gpu::device_alloc<double>(device, spc_reduce_partial_count(n) * 5, "scratch");
    double *sums = gpu::device_alloc<double>(device, 6, "sums");
    float *device_values = upload(device, values, "values");
    SPC_CUDA(spc_valid_statistics(device.stream, upload(device, advantages, "advantages"), device_values,
                                  upload(device, masks, "masks"), n, scratch, sums));
    SPC_CUDA(spc_sum_squares(device.stream, device_values, n, scratch, sums + 5));
    std::vector<double> actual = gpu::device_download(device, sums, 6);
    for (int stat = 0; stat < 5; ++stat) CHECK_NEAR(actual[stat], expected[stat], 1e-9 * (1.0 + std::abs(expected[stat])));
    CHECK_NEAR(actual[5], expected_squares, 1e-9 * expected_squares);

    // the result is the same on every run (fixed reduction order)
    SPC_CUDA(spc_sum_squares(device.stream, device_values, n, scratch, sums));
    CHECK_EQ(gpu::device_download(device, sums, 1)[0], actual[5]);
    SPC_CUDA(spc_zero_f32(device.stream, device_values, n));
    SPC_CUDA(spc_sum_squares(device.stream, device_values, n, scratch, sums));
    CHECK_EQ(gpu::device_download(device, sums, 1)[0], 0.0);
    gpu::device_close(device);
}

namespace {

// Device buffers and arguments of one rollout step over `rows` rows that all see the same logits.
struct StepProblem {
    int rows, action_count;
    std::vector<float> logits, values, raw_rewards, action_table;
    std::vector<uint8_t> raw_terminals, raw_truncations, raw_masks;
    SpcRolloutStep step{};
    int32_t *actions;
    float *logprobs, *rewards, *values_out, *continuous;
    uint8_t *terminals, *masks;
};

StepProblem make_step(gpu::Device &device, int rows, const std::vector<float> &row_logits, uint32_t data_seed) {
    StepProblem problem;
    problem.rows = rows;
    problem.action_count = (int) row_logits.size();
    std::mt19937 rng(data_seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int row = 0; row < rows; ++row) {
        problem.logits.insert(problem.logits.end(), row_logits.begin(), row_logits.end());
        problem.values.push_back(normal(rng));
        problem.raw_rewards.push_back(normal(rng));
        problem.raw_terminals.push_back(rng() % 4 == 0);
        problem.raw_truncations.push_back(rng() % 3 == 0);
        problem.raw_masks.push_back(rng() % 5 != 0);
    }
    for (int action = 0; action < problem.action_count; ++action) {
        problem.action_table.push_back(-1.0f + 0.1f * (float) action);
        problem.action_table.push_back(1.0f - 0.2f * (float) action);
    }
    problem.actions = gpu::device_alloc<int32_t>(device, rows, "actions");
    problem.logprobs = gpu::device_alloc<float>(device, rows, "logprobs");
    problem.rewards = gpu::device_alloc<float>(device, rows, "rewards");
    problem.values_out = gpu::device_alloc<float>(device, rows, "values_out");
    problem.continuous = gpu::device_alloc<float>(device, (size_t) rows * 2, "continuous");
    problem.terminals = gpu::device_alloc<uint8_t>(device, rows, "terminals");
    problem.masks = gpu::device_alloc<uint8_t>(device, rows, "masks");
    problem.step = SpcRolloutStep{
        .logits = upload(device, problem.logits, "logits"),
        .values = upload(device, problem.values, "values"),
        .raw_rewards = upload(device, problem.raw_rewards, "raw_rewards"),
        .raw_terminals = upload(device, problem.raw_terminals, "raw_terminals"),
        .raw_truncations = upload(device, problem.raw_truncations, "raw_truncations"),
        .raw_masks = upload(device, problem.raw_masks, "raw_masks"),
        .action_table = upload(device, problem.action_table, "action_table"),
        .actions_out = problem.actions,
        .logprobs_out = problem.logprobs,
        .rewards_out = problem.rewards,
        .values_out = problem.values_out,
        .terminals_out = problem.terminals,
        .masks_out = problem.masks,
        .continuous_actions_out = problem.continuous,
        .row_count = rows,
        .action_count = problem.action_count,
        .first_agent_row = 0,
        .use_value_bootstrapping = 1,
        .normalize_rewards = 0,
        .gamma = 0.999f,
        .truncation_value_max = 0.0f,
        .seed = 0x123456789abcdef0ull,
        .rollout_step = 77,
    };
    return problem;
}

void check_rollout_step(const std::vector<float> &row_logits) {
    gpu::Device device;
    gpu::device_open(device, 0);
    const int rows = 200000;
    StepProblem problem = make_step(device, rows, row_logits, 31);
    SPC_CUDA(spc_rollout_step(device.stream, &problem.step));

    std::vector<int32_t> actions = gpu::device_download(device, problem.actions, rows);
    std::vector<float> logprobs = gpu::device_download(device, problem.logprobs, rows);
    std::vector<float> rewards = gpu::device_download(device, problem.rewards, rows);
    std::vector<float> values = gpu::device_download(device, problem.values_out, rows);
    std::vector<float> continuous = gpu::device_download(device, problem.continuous, (size_t) rows * 2);
    std::vector<uint8_t> terminals = gpu::device_download(device, problem.terminals, rows);
    std::vector<uint8_t> masks = gpu::device_download(device, problem.masks, rows);

    // empirical action frequencies follow softmax(logits): each within 5 standard errors
    const int action_count = (int) row_logits.size();
    std::vector<double> probabilities(action_count);
    double sum = 0.0;
    for (int action = 0; action < action_count; ++action) sum += std::exp((double) row_logits[action]);
    for (int action = 0; action < action_count; ++action) probabilities[action] = std::exp((double) row_logits[action]) / sum;
    std::vector<int> counts(action_count, 0);
    bool actions_in_range = true;
    for (int32_t action : actions) {
        if (action < 0 || action >= action_count) {
            actions_in_range = false;
            continue;
        }
        ++counts[action];
    }
    REQUIRE(actions_in_range);
    for (int action = 0; action < action_count; ++action) {
        double expected = probabilities[action] * rows;
        double standard_error = std::sqrt(rows * probabilities[action] * (1.0 - probabilities[action]));
        CHECK_NEAR(counts[action], expected, 5.0 * standard_error);
    }

    bool bookkeeping_ok = true;
    for (int row = 0; row < rows; ++row) {
        int action = actions[row];
        bool terminal = problem.raw_terminals[row], truncation = problem.raw_truncations[row];
        float expected_reward = problem.raw_rewards[row] + ((truncation && !terminal) ? 0.999f * problem.values[row] : 0.0f);
        bookkeeping_ok &= std::abs(logprobs[row] - (float) std::log(probabilities[action])) < 2e-6f;
        bookkeeping_ok &= std::abs(rewards[row] - expected_reward) < 1e-6f;
        bookkeeping_ok &= values[row] == problem.values[row];
        bookkeeping_ok &= terminals[row] == (uint8_t) (terminal || truncation);
        bookkeeping_ok &= masks[row] == problem.raw_masks[row];
        bookkeeping_ok &= continuous[row * 2] == problem.action_table[action * 2];
        bookkeeping_ok &= continuous[row * 2 + 1] == problem.action_table[action * 2 + 1];
    }
    CHECK(bookkeeping_ok);

    // the draw of an agent depends on (seed, agent row, rollout step) only: a batch that starts at agent 1000
    // reproduces the tail of the first batch, a different step or seed gives different draws
    SpcRolloutStep shifted = problem.step;
    shifted.first_agent_row = 1000;
    shifted.row_count = rows - 1000;
    SPC_CUDA(spc_rollout_step(device.stream, &shifted));
    std::vector<int32_t> shifted_actions = gpu::device_download(device, problem.actions, rows - 1000);
    CHECK(std::equal(shifted_actions.begin(), shifted_actions.end(), actions.begin() + 1000));
    for (auto change : {0, 1}) {
        SpcRolloutStep other = problem.step;
        if (change == 0) other.rollout_step += 1;
        if (change == 1) other.seed += 1;
        SPC_CUDA(spc_rollout_step(device.stream, &other));
        std::vector<int32_t> other_actions = gpu::device_download(device, problem.actions, rows);
        size_t equal_count = 0;
        for (int row = 0; row < rows; ++row) equal_count += other_actions[row] == actions[row];
        CHECK(equal_count < (size_t) rows * 6 / 10);  // independent draws agree on about a quarter of the rows here
    }

    // truncation_value_max (extensions.truncation_value_max): a truncated step that is not terminal pays at most
    // that much of its value. Every other row has the reward of the step without a bound to the bit, and the stored
    // value stays the critic's.
    SpcRolloutStep bounded = problem.step;
    bounded.truncation_value_max = 0.25f;
    SPC_CUDA(spc_rollout_step(device.stream, &bounded));
    std::vector<float> bounded_rewards = gpu::device_download(device, problem.rewards, rows);
    std::vector<float> bounded_values = gpu::device_download(device, problem.values_out, rows);
    bool bounded_ok = true;
    int bound_rows = 0;
    for (int row = 0; row < rows; ++row) {
        bool pays = problem.raw_truncations[row] && !problem.raw_terminals[row];
        bool bound = pays && problem.values[row] > 0.25f;
        bound_rows += bound;
        if (bound) {
            bounded_ok &= std::abs(bounded_rewards[row] - (problem.raw_rewards[row] + 0.999f * 0.25f)) < 1e-6f;
        } else {
            bounded_ok &= bounded_rewards[row] == rewards[row];
        }
        bounded_ok &= bounded_values[row] == problem.values[row];
    }
    CHECK(bounded_ok);
    CHECK(bound_rows > rows / 20);  // a quarter of the rows pay a value, and 40 % of the values are above the bound
    // a bound that no value reaches changes no bit
    bounded.truncation_value_max = 1.0e6f;
    SPC_CUDA(spc_rollout_step(device.stream, &bounded));
    CHECK(gpu::device_download(device, problem.rewards, rows) == rewards);

    // without bootstrapping and with reward normalisation (a bound bounds nothing then)
    SpcRolloutStep variant = problem.step;
    variant.truncation_value_max = 0.25f;
    variant.use_value_bootstrapping = 0;
    variant.normalize_rewards = 1;
    SPC_CUDA(spc_rollout_step(device.stream, &variant));
    std::vector<float> normalized = gpu::device_download(device, problem.rewards, rows);
    bool normalized_ok = true;
    for (int row = 0; row < rows; ++row) {
        float raw = problem.raw_rewards[row];
        normalized_ok &= std::abs(normalized[row] - std::copysign(std::log1p(std::abs(raw)), raw)) < 1e-6f;
    }
    CHECK(normalized_ok);
    gpu::device_close(device);
}

}  // namespace

// The reference's 12 classes, the 16 of a policy with env.swerve_jerk_mps3, and a count without a kernel of its own
TEST_CASE(rollout_step_samples_from_the_softmax_and_stores_the_step) {
    const std::vector<float> row_logits = {0.5f,  -1.0f, 2.0f,  0.0f, -3.0f, 1.0f, 0.25f, -0.5f,
                                           1.5f, -2.0f, 0.75f, 0.1f, 1.25f, 0.3f, -1.5f, 0.6f};
    for (size_t classes : {size_t{12}, size_t{16}, size_t{9}}) {
        check_rollout_step(std::vector<float>(row_logits.begin(), row_logits.begin() + (std::ptrdiff_t) classes));
    }
}

// The policy loss against its formulas in double precision (gpu_api.h, SpcPolicyLoss): the gradient of every logit and
// the four sums, for the class counts that have a kernel of their own (12 and 16) and one that has none.
TEST_CASE(policy_loss_follows_its_formulas_for_every_class_count) {
    gpu::Device device;
    gpu::device_open(device, 0);
    const int rows = 3001, transitions = 5000;
    const double clip = 0.2, ent_coef = 0.01, mean_scale = 1.0 / rows, grad_weight = 0.5;
    for (int classes : {12, 16, 9}) {
        std::mt19937 rng((uint32_t) classes);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<float> logits((size_t) rows * classes), old_logprobs(transitions), advantages(transitions);
        std::vector<int32_t> row_index(rows), actions(transitions);
        for (float &value : logits) value = 1.5f * normal(rng);
        for (int t = 0; t < transitions; ++t) {
            actions[t] = (int32_t) (rng() % (uint32_t) classes);
            old_logprobs[t] = -2.5f + 0.5f * normal(rng);
            advantages[t] = normal(rng);
        }
        for (int row = 0; row < rows; ++row) row_index[row] = (row * 3 + 1) % transitions;
        const std::vector<float> advantage_stats = {0.1f, 1.2f};
        float *grad = gpu::device_alloc<float>(device, logits.size(), "grad_logits");
        double *sums = gpu::device_alloc<double>(device, 4, "stat_sums");
        gpu::device_upload(device, sums, std::vector<double>(4, 0.0));
        const SpcPolicyLoss loss{
            .logits = upload(device, logits, "logits"), .row_index = upload(device, row_index, "row_index"),
            .actions = upload(device, actions, "actions"), .old_logprobs = upload(device, old_logprobs, "old_logprobs"),
            .advantages = upload(device, advantages, "advantages"),
            .advantage_stats = upload(device, advantage_stats, "advantage_stats"), .grad_logits_out = grad,
            .partial_scratch = gpu::device_alloc<double>(device, (size_t) spc_reduce_partial_count(rows) * 4, "scratch"),
            .stat_sums = sums, .row_count = rows, .action_count = classes, .clip_coef = (float) clip,
            .ent_coef = (float) ent_coef, .mean_scale = (float) mean_scale, .grad_weight = (float) grad_weight};
        SPC_CUDA(spc_ppo_policy_loss(device.stream, &loss));
        const std::vector<float> actual = gpu::device_download(device, grad, logits.size());
        const std::vector<double> actual_sums = gpu::device_download(device, sums, 4);

        std::vector<double> expected_sums(4, 0.0), log_p(classes);
        double worst = 0.0;
        for (int row = 0; row < rows; ++row) {
            const float *row_logits = &logits[(size_t) row * classes];
            const int t = row_index[row], action = actions[t];
            double total = 0.0, entropy = 0.0;
            for (int k = 0; k < classes; ++k) total += std::exp((double) row_logits[k]);
            for (int k = 0; k < classes; ++k) {
                log_p[k] = row_logits[k] - std::log(total);
                entropy -= std::exp(log_p[k]) * log_p[k];
            }
            const double advantage = ((double) advantages[t] - advantage_stats[0]) / ((double) advantage_stats[1] + 1e-8);
            const double log_ratio = log_p[action] - old_logprobs[t], ratio = std::exp(log_ratio);
            const double unclipped = -advantage * ratio, clipped = -advantage * std::clamp(ratio, 1.0 - clip, 1.0 + clip);
            const bool inside = ratio >= 1.0 - clip && ratio <= 1.0 + clip;
            const double grad_logprob = unclipped > clipped || inside ? -advantage * ratio : 0.0;
            for (int k = 0; k < classes; ++k) {
                const double p = std::exp(log_p[k]);
                const double expected = mean_scale * grad_weight
                                        * (grad_logprob * ((k == action ? 1.0 : 0.0) - p) + ent_coef * p * (log_p[k] + entropy));
                worst = std::max(worst, std::abs(actual[(size_t) row * classes + k] - expected) / (mean_scale * grad_weight));
            }
            expected_sums[0] += std::max(unclipped, clipped) * mean_scale;
            expected_sums[1] += entropy * mean_scale;
            expected_sums[2] += (ratio - 1.0 - log_ratio) * mean_scale;
            expected_sums[3] += std::abs(ratio - 1.0) > clip ? mean_scale : 0.0;
        }
        CHECK(worst < 2e-4);  // against gradients of up to about 60 at ratios of 20
        for (int stat = 0; stat < 4; ++stat) CHECK_NEAR(actual_sums[stat], expected_sums[stat], 1e-5);
    }
    gpu::device_close(device);
}

TEST_CASE(rollout_step_handles_peaked_distributions) {
    gpu::Device device;
    gpu::device_open(device, 0);
    // one class carries essentially all the probability, as with the released checkpoint's largest logits
    std::vector<float> row_logits(12, -80.0f);
    row_logits[7] = 109.0f;
    StepProblem problem = make_step(device, 4096, row_logits, 32);
    SPC_CUDA(spc_rollout_step(device.stream, &problem.step));
    std::vector<int32_t> actions = gpu::device_download(device, problem.actions, 4096);
    std::vector<float> logprobs = gpu::device_download(device, problem.logprobs, 4096);
    CHECK(std::all_of(actions.begin(), actions.end(), [](int32_t action) { return action == 7; }));
    CHECK(std::all_of(logprobs.begin(), logprobs.end(), [](float logprob) { return logprob == 0.0f; }));
    gpu::device_close(device);
}

// The extreme draws: the agent rows whose uniform is the smallest and the largest value (found on the host) take
// neither the first nor the last action when those have a probability of about 1e-27 (nonzero in float32) and the
// others share the rest, as torch.multinomial never would. A uniform in [0, 1) with ">" took the first action on the
// smallest draw; ">" with a draw of 1 would fall through to the last.
TEST_CASE(rollout_step_never_takes_an_action_of_negligible_probability) {
    std::vector<float> row_logits(12, 0.0f);
    row_logits.front() = -60.0f;
    row_logits.back() = -60.0f;
    gpu::Device device;
    gpu::device_open(device, 0);
    StepProblem problem = make_step(device, 1, row_logits, 33);
    const uint64_t seed = problem.step.seed, rollout_step = problem.step.rollout_step;
    int32_t smallest_row = -1, largest_row = -1;
    for (uint32_t row = 0; row < (1u << 28) && (smallest_row < 0 || largest_row < 0); ++row) {
        const PhiloxOutput random = philox4x32((uint32_t) seed, (uint32_t) (seed >> 32), row, (uint32_t) rollout_step,
                                               (uint32_t) (rollout_step >> 32), PHILOX_STREAM_ACTION_SAMPLING);
        if (random.v[0] >> 8 == 0u && smallest_row < 0) smallest_row = (int32_t) row;
        if (random.v[0] >> 8 == 0xffffffu && largest_row < 0) largest_row = (int32_t) row;
    }
    REQUIRE(smallest_row >= 0 && largest_row >= 0);
    for (auto [agent_row, expected] : {std::pair{smallest_row, 1}, std::pair{largest_row, 10}}) {
        problem.step.first_agent_row = agent_row;
        SPC_CUDA(spc_rollout_step(device.stream, &problem.step));
        CHECK_EQ(gpu::device_download(device, problem.actions, 1)[0], expected);
        CHECK(gpu::device_download(device, problem.logprobs, 1)[0] > -3.0f);  // log(1/10)
    }
    gpu::device_close(device);
}

TEST_CASE(selection_keeps_valid_transitions_sorted_by_absolute_advantage) {
    std::mt19937 rng(13);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    const int64_t n = 50021;
    std::vector<float> advantages(n);
    std::vector<uint8_t> masks(n);
    std::vector<int32_t> expected_valid;
    for (int64_t index = 0; index < n; ++index) {
        advantages[index] = normal(rng);
        masks[index] = rng() % 6 != 0;
        if (masks[index]) expected_valid.push_back((int32_t) index);
    }
    gpu::Device device;
    gpu::device_open(device, 0);
    float *device_advantages = upload(device, advantages, "advantages");
    uint8_t *device_masks = upload(device, masks, "masks");
    int32_t *index_out = gpu::device_alloc<int32_t>(device, n, "index");
    float *abs_out = gpu::device_alloc<float>(device, n, "abs");

    int64_t valid_count = -1;
    SPC_CUDA(spc_select_valid(device.stream, device_advantages, device_masks, n, 0, index_out, abs_out, &valid_count));
    REQUIRE(valid_count == (int64_t) expected_valid.size());
    CHECK_ARRAY_EQ(gpu::device_download(device, index_out, valid_count), expected_valid);  // unsorted: index order

    SPC_CUDA(spc_select_valid(device.stream, device_advantages, device_masks, n, 1, index_out, abs_out, &valid_count));
    REQUIRE(valid_count == (int64_t) expected_valid.size());
    std::vector<int32_t> sorted_index = gpu::device_download(device, index_out, valid_count);
    std::vector<float> sorted_abs = gpu::device_download(device, abs_out, valid_count);
    CHECK(std::is_sorted(sorted_abs.begin(), sorted_abs.end(), std::greater<float>()));
    bool pairs_match = true;
    for (int64_t position = 0; position < valid_count; ++position) {
        pairs_match &= sorted_abs[position] == std::abs(advantages[sorted_index[position]]);
    }
    CHECK(pairs_match);
    std::vector<int32_t> as_set = sorted_index;
    std::sort(as_set.begin(), as_set.end());
    CHECK_ARRAY_EQ(as_set, expected_valid);

    // the kept count of the threshold filter
    for (float threshold : {0.0f, 0.5f, 1.7f, 100.0f}) {
        int64_t count = -1;
        SPC_CUDA(spc_count_at_least(device.stream, abs_out, valid_count, threshold, &count));
        int64_t expected_count = std::count_if(sorted_abs.begin(), sorted_abs.end(), [&](float value) { return value >= threshold; });
        CHECK_EQ(count, expected_count);
    }

    // the rows of the env batches' tails among the first transitions of the sorted list (the log-replay rows that the
    // filter kept, ppo_epoch.cpp): batches of 100 rows whose last 25 are the tail, of 7 with a tail of 7 and of 0
    const std::pair<int32_t, int32_t> tails[] = {{100, 75}, {7, 0}, {7, 7}, {50021, 50020}};  // rows, first tail row
    for (auto [batch_rows, tail_first] : tails) {
        for (int64_t count_of : {int64_t{0}, int64_t{1}, valid_count / 3, valid_count}) {
            int64_t count = -1;
            SPC_CUDA(spc_count_batch_tail_rows(device.stream, index_out, count_of, batch_rows, tail_first, &count));
            const auto in_tail = [&](int32_t index) { return index % batch_rows >= tail_first; };
            const int64_t expected_count = std::count_if(sorted_index.begin(), sorted_index.begin() + count_of, in_tail);
            CHECK_EQ(count, expected_count);
        }
    }
    {
        int64_t count = -1;
        CHECK(spc_count_batch_tail_rows(device.stream, index_out, valid_count, 100, 101, &count) != 0);
        CHECK(spc_count_batch_tail_rows(device.stream, index_out, valid_count, 0, 0, &count) != 0);
        CHECK(spc_count_batch_tail_rows(device.stream, index_out, -1, 100, 75, &count) != 0);
        CHECK_EQ(count, -1);
    }

    // permutations: every element once, reproducible, different for another permutation number or seed
    uint64_t *keys = gpu::device_alloc<uint64_t>(device, n, "keys");
    int32_t *permutation = gpu::device_alloc<int32_t>(device, n, "permutation");
    const int64_t kept = valid_count / 2;
    SPC_CUDA(spc_random_permutation(device.stream, index_out, kept, 99, 5, keys, permutation));
    std::vector<int32_t> first = gpu::device_download(device, permutation, kept);
    std::vector<int32_t> first_sorted = first, kept_sorted(sorted_index.begin(), sorted_index.begin() + kept);
    std::sort(first_sorted.begin(), first_sorted.end());
    std::sort(kept_sorted.begin(), kept_sorted.end());
    CHECK_ARRAY_EQ(first_sorted, kept_sorted);
    CHECK(!std::equal(first.begin(), first.end(), sorted_index.begin()));
    SPC_CUDA(spc_random_permutation(device.stream, index_out, kept, 99, 5, keys, permutation));
    CHECK_ARRAY_EQ(gpu::device_download(device, permutation, kept), first);
    SPC_CUDA(spc_random_permutation(device.stream, index_out, kept, 99, 6, keys, permutation));
    CHECK(gpu::device_download(device, permutation, kept) != first);
    SPC_CUDA(spc_random_permutation(device.stream, index_out, kept, 100, 5, keys, permutation));
    CHECK(gpu::device_download(device, permutation, kept) != first);

    // an element's position is uniform: the mean position of the first element over many permutations
    double position_sum = 0.0;
    const int trials = 300;
    const int64_t small = 101;
    for (int trial = 0; trial < trials; ++trial) {
        SPC_CUDA(spc_random_permutation(device.stream, index_out, small, 7, (uint64_t) trial, keys, permutation));
        std::vector<int32_t> result = gpu::device_download(device, permutation, small);
        position_sum += (double) (std::find(result.begin(), result.end(), sorted_index[0]) - result.begin());
    }
    CHECK_NEAR(position_sum / trials, (small - 1) / 2.0, 5.0 * std::sqrt((small * small - 1) / 12.0 / trials));
    gpu::device_close(device);
}
