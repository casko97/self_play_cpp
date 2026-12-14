// spc_render_cpu: a trained model drives the training environment on the CPU and every sub-environment's rollout
// becomes a replay page (the viewer of spc_eval's failure pages). For looking at what the simulator does with the
// training distribution's options (vehicle types, rigs, the drawn limits) where no GPU of the kernels' architecture
// is. Not an evaluation: training mode, no metrics file, the value column is 0.
//
//   spc_render_cpu <run_dir> <output_dir> [steps=<n>] [seed=<n>] [threads=<n>] [model=<file>] [dump=<file>]
//                  [section.key=value]...
//
// run_dir: the run's settings (config_full.yaml, else config.yaml; config_load_run_settings) and, unless model= names
// another file, its final_model.safetensors. section.key=value: overrides of those settings (env.map_dir,
// env.num_agents, env.vehicle_weight_truck=1, ...). steps (default 300) must stay below env.scenario_length, so that
// every page is one episode. The actions are the evaluation's default selection (eval.action_selection: mean): the
// mean of the class distribution in jerk units, normalised and clipped as spc_eval_select_actions does. The policy runs
// as policy/policy_host.hpp computes it (bf16 products), its logits about 1 % of their peak from the GPU's.
// Writes <output_dir>/<map stem>__seed_<seed>__episode_<env>.html and index.html, and prints the log of the rollout
// (sim_vec_env_log: the per-type and trailer keys among them). dump=<file>: the first step's observation rows and
// their logits as safetensors (F32 "obs" [rows][row floats], "logits" [rows][classes]), to compare the CPU pass with
// another implementation of the policy.
#include "config/trainer_config.hpp"
#include "env/drive_worker.hpp"
#include "env/env_config.hpp"
#include "eval/eval_replay.hpp"
#include "policy/policy_host.hpp"
#include "io/safetensors.hpp"
#include "ppo/checkpoint.hpp"
#include "ppo/policy_config.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace spc;

[[noreturn]] void fail(const std::string &message) {
    std::println(stderr, "spc_render_cpu: {}", message);
    std::exit(1);
}

int64_t parse_integer(std::string_view key, std::string_view text) {
    int64_t value = 0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size() || value < 0) {
        fail(std::format("{}={}: not a non-negative integer", key, text));
    }
    return value;
}

// spc_eval_select_actions with SPC_EVAL_ACTION_MEAN (src/gpu/kernels/eval_actions.cu, torch.py
// discrete_probs_to_continuous_mean), and the replay's class, entropy and probabilities
struct ActionTable {
    int class_count = 0;
    std::vector<float> physical;  // [classes][2]
    float long_negative_scale = 1.0f, long_positive_scale = 1.0f, lateral_scale = 1.0f;
};

ActionTable action_table(const SimEnvConfig &env) {
    ActionTable table;
    table.class_count = sim_discrete_action_count(&env);
    table.physical.resize(static_cast<size_t>(table.class_count) * 2);
    sim_discrete_action_jerks(&env, table.physical.data());
    int long_count = 0;
    const float *jerk_long = sim_jerk_long_values(&long_count);
    table.long_negative_scale = -jerk_long[0];
    table.long_positive_scale = jerk_long[long_count - 1];
    table.lateral_scale = sim_jerk_lat_scale(&env);
    return table;
}

struct RowOutput {
    float action[2];
    float best_class;
    float entropy;
};

RowOutput select_action(const ActionTable &table, const float *logits, float *probs) {
    const int classes = table.class_count;
    const float peak = *std::max_element(logits, logits + classes);
    float sum = 0.0f;
    for (int k = 0; k < classes; ++k) sum += probs[k] = std::exp(logits[k] - peak);
    RowOutput out{};
    float mean_long = 0.0f, mean_lat = 0.0f;
    int best = 0;
    for (int k = 0; k < classes; ++k) {
        probs[k] /= sum;
        mean_long += probs[k] * table.physical[static_cast<size_t>(k) * 2];
        mean_lat += probs[k] * table.physical[static_cast<size_t>(k) * 2 + 1];
        if (probs[k] > 0.0f) out.entropy -= probs[k] * std::log(probs[k]);
        if (logits[k] > logits[best]) best = k;
    }
    const float long_normed = mean_long < 0.0f ? mean_long / table.long_negative_scale : mean_long / table.long_positive_scale;
    out.action[0] = std::clamp(long_normed, -1.0f, 1.0f);
    out.action[1] = std::clamp(mean_lat / table.lateral_scale, -1.0f, 1.0f);
    out.best_class = static_cast<float>(best);
    return out;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        fail("usage: spc_render_cpu <run_dir> <output_dir> [steps=<n>] [seed=<n>] [threads=<n>] [model=<file>] "
             "[dump=<file>] [section.key=value]...");
    }
    const std::string run_dir = argv[1];
    const std::filesystem::path output_dir = argv[2];
    int steps = 300;
    uint64_t seed = 1;
    int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    std::string model_path = run_dir + "/final_model.safetensors";
    std::string dump_path;
    std::expected<RunSettings, std::string> settings = config_load_run_settings(run_dir);
    if (!settings) fail(settings.error());
    TrainerConfig config = std::move(settings->config);
    for (int arg = 3; arg < argc; ++arg) {
        const std::string_view assignment = argv[arg];
        const size_t equals = assignment.find('=');
        const std::string_view key = assignment.substr(0, equals), value = assignment.substr(equals + 1);
        if (equals == std::string_view::npos) fail(std::format("{}: expected key=value", assignment));
        if (key == "steps") {
            steps = static_cast<int>(parse_integer(key, value));
        } else if (key == "seed") {
            seed = static_cast<uint64_t>(parse_integer(key, value));
        } else if (key == "threads") {
            threads = std::max(1, static_cast<int>(parse_integer(key, value)));
        } else if (key == "model") {
            model_path = std::string(value);
        } else if (key == "dump") {
            dump_path = std::string(value);
        } else if (ConfigResult applied = config_apply_override(config, assignment); !applied) {
            fail(applied.error());
        }
    }
    SimEnvConfig env = config.env;
    if (const std::string error = env_config_error(env); !error.empty()) fail(error);
    if (steps <= 0 || steps >= env.scenario_length) {
        fail(std::format("steps={} must be in [1, env.scenario_length = {}): a page is one episode", steps,
                         env.scenario_length));
    }

    std::error_code made;
    std::filesystem::create_directories(output_dir, made);
    if (made) fail(std::format("{}: {}", output_dir.string(), made.message()));
    const ObservationLayout layout = observation_layout(env);
    const PolicyShape shape = trainer_policy_shape(config, layout);
    const ParamLayout params_layout = param_layout(shape);
    std::expected<std::vector<float>, std::string> params = checkpoint_load_model(model_path, params_layout);
    if (!params) fail(std::format("model {}: {}", model_path, params.error()));
    const HostPolicy policy = host_policy_create(shape, params_layout, *params, true);
    const ActionTable table = action_table(env);
    if (table.class_count != shape.sizes.action_count) {
        fail(std::format("the env has {} action classes, the model {}", table.class_count, shape.sizes.action_count));
    }

    const size_t rows = static_cast<size_t>(env.num_agents);
    const size_t row_floats = static_cast<size_t>(layout.row_float_count);
    std::vector<float> observations(rows * row_floats), actions(rows * 2), rewards(rows);
    std::vector<unsigned char> terminals(rows), truncations(rows), masks(rows);
    const SimAgentBuffers buffers{observations.data(), actions.data(), rewards.data(), terminals.data(),
                                  truncations.data(), masks.data()};
    const std::vector<std::string> map_files = list_map_files(env);
    DriveWorker *worker = nullptr;
    try {
        worker = drive_worker_create(env, map_files, seed, std::nullopt, buffers);
        drive_worker_reset(*worker, seed);
    } catch (const std::exception &error) {
        fail(error.what());
    }
    SimVecEnv *vec = worker->vec_env;
    const int env_count = worker->env_count;
    std::println("spc_render_cpu: {} sub-environments, {} rows, {} steps, {} threads, model {}", env_count, rows, steps,
                 threads, model_path);

    std::vector<EvalReplayCapture> captures(static_cast<size_t>(env_count));
    std::vector<EvalReplayPolicy> replays(static_cast<size_t>(env_count));
    for (int e = 0; e < env_count; ++e) {
        EvalReplayCapture &capture = captures[static_cast<size_t>(e)];
        capture.scenario = eval_replay_scenario_of(vec, e);
        capture.agent_capacity = capture.scenario.num_total_agents;
        capture.traffic_capacity = std::max(static_cast<int>(capture.scenario.traffic.size()), 1);
        capture.goal_slots = env.num_goals;
        capture.active_agent_offset = worker->agent_offsets[static_cast<size_t>(e)];
        EvalReplayPolicy &replay = replays[static_cast<size_t>(e)];
        replay.agent_count = static_cast<int>(capture.scenario.active_agent_indices.size());
        replay.class_count = table.class_count;
        replay.obs_dim = static_cast<int>(row_floats);
    }
    const int classes = table.class_count;
    std::vector<float> logits(rows * static_cast<size_t>(classes)), probs(rows * static_cast<size_t>(classes));
    std::vector<RowOutput> outputs(rows);
    const auto started = std::chrono::steady_clock::now();
    for (int step = 0; step < steps; ++step) {
        for (int e = 0; e < env_count; ++e) eval_replay_append_frame(vec, e, captures[static_cast<size_t>(e)]);
        host_policy_actor_logits(policy, observations.data(), static_cast<int>(rows), logits.data(), threads);
        if (step == 0 && !dump_path.empty()) {
            const std::vector<TensorEntry> tensors = {
                {"obs", "F32", {static_cast<int64_t>(rows), static_cast<int64_t>(row_floats)}, observations.data(),
                 observations.size() * sizeof(float)},
                {"logits", "F32", {static_cast<int64_t>(rows), classes}, logits.data(), logits.size() * sizeof(float)}};
            if (auto written = safetensors_write(dump_path, tensors, {}); !written) fail(written.error());
        }
        for (size_t row = 0; row < rows; ++row) {
            outputs[row] = select_action(table, logits.data() + row * classes, probs.data() + row * classes);
            actions[row * 2] = outputs[row].action[0];
            actions[row * 2 + 1] = outputs[row].action[1];
        }
        for (int e = 0; e < env_count; ++e) {
            EvalReplayPolicy &replay = replays[static_cast<size_t>(e)];
            const size_t first = static_cast<size_t>(captures[static_cast<size_t>(e)].active_agent_offset);
            for (size_t row = first; row < first + static_cast<size_t>(replay.agent_count); ++row) {
                replay.raw_action.push_back(outputs[row].best_class);
                replay.clipped_action.insert(replay.clipped_action.end(), outputs[row].action, outputs[row].action + 2);
                replay.value.push_back(0.0f);
                replay.entropy.push_back(outputs[row].entropy);
                replay.policy_probs.insert(replay.policy_probs.end(), probs.begin() + static_cast<ptrdiff_t>(row * classes),
                                           probs.begin() + static_cast<ptrdiff_t>((row + 1) * classes));
            }
            replay.frame_count += 1;
        }
        sim_vec_env_step(vec);
        if ((step + 1) % 50 == 0 || step + 1 == steps) {
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            std::println("  step {} of {}, {:.1f} s", step + 1, steps, seconds);
            std::fflush(stdout);
        }
    }

    std::vector<EvalGalleryPage> pages;
    for (int e = 0; e < env_count; ++e) {
        const EvalReplayCapture &capture = captures[static_cast<size_t>(e)];
        const std::string map = capture.scenario.map_name.value_or("map");
        const std::string file_name = eval_replay_stem(map, worker->env_seeds[static_cast<size_t>(e)], e) + ".html";
        const std::vector<uint8_t> payload = eval_replay_compressed(capture, replays[static_cast<size_t>(e)], env);
        if (auto written = eval_write_replay_page((output_dir / file_name).string(), payload); !written) {
            fail(written.error());
        }
        pages.push_back({file_name, {}});
    }
    if (auto index = eval_write_gallery_index(output_dir.string(), pages); !index) fail(index.error());
    std::println("spc_render_cpu: {} pages in {}", pages.size(), output_dir.string());

    SimLogValues log{};
    if (sim_vec_env_log(vec, 0.0f, &log) == 1) {
        std::println("the rollout's log (agents' finished episodes; keys without a value are left out):");
        for (int key = 0; key < log.count; ++key) {
            if (!std::isnan(log.values[key])) std::println("  {} {}", sim_log_key_name(key), log.values[key]);
        }
    }
    drive_worker_destroy(worker);
    return 0;
}
