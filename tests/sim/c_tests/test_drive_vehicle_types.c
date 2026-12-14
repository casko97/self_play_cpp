#include "include/drive_fixture.h"
#include "include/test.h"

// Vehicle types and the limits per agent (sim/README.md "Vehicle types and articulated rigs")

#define TYPES_TEST_AGENTS 48
#define TYPES_TEST_RESETS 4

// The training's keys of the told limits (trainer_config.hpp's defaults)
static void set_training_limit_keys(Drive *env) {
    env->brake_limit_random_max_mps2 = 11.0f;
    env->steer_limit_random_max_rad = 0.85f;
    env->lateral_limit_random_max_mps2 = 8.0f;
    env->accel_scale_random_max = 3.0f;
}

// A training env with the given weights (generic first) and spread; built, reset and ready to step
static Drive make_types_env(int num_agents, const float *weights, float spread, int keys_on) {
    Drive env = drive_test_env_config(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, num_agents, 0);
    env.reward_randomization = 1;
    for (int t = 0; t < NUM_VEHICLE_TYPES; t++) {
        env.vehicle_type_weight[t] = weights[t];
    }
    env.control_limit_scale_spread = spread;
    env.max_articulation_angle_rad = 1.22f;
    if (keys_on) {
        set_training_limit_keys(&env);
    }
    init_vehicle_types(&env);
    allocate(&env);
    c_reset(&env);
    return env;
}

static int rng_equal(const Rng *a, const Rng *b) {
    return memcmp(a->s, b->s, sizeof(a->s)) == 0;
}

static int test_defaults_turn_nothing_on_and_draw_nothing(void) {
    static const float none[NUM_VEHICLE_TYPES] = {0};
    static const float generic_only[NUM_VEHICLE_TYPES] = {1.0f, 0, 0, 0, 0, 0};
    srand(11);
    Drive bare = make_types_env(8, none, 1.0f, 1);
    srand(11);
    Drive generic = make_types_env(8, generic_only, 1.0f, 1);
    EXPECT_EQ_INT(generic.vehicle_types_on, 0);
    EXPECT_EQ_INT(generic.vehicle_limits_active, 0);
    EXPECT_EQ_INT(generic.rigs_active, 0);
    EXPECT_EQ_INT(generic.trailer_slots, 0);
    EXPECT_TRUE(rng_equal(&bare.rng_state, &generic.rng_state));
    for (int i = 0; i < generic.active_agent_count; i++) {
        const Agent *a = &bare.agents[bare.active_agent_indices[i]];
        const Agent *b = &generic.agents[generic.active_agent_indices[i]];
        EXPECT_EQ_INT(b->vehicle_type_idx, VEHICLE_TYPE_GENERIC);
        EXPECT_TRUE(a->sim_x == b->sim_x && a->sim_y == b->sim_y && a->sim_length == b->sim_length);
        EXPECT_TRUE(a->brake_limit_mps2 == b->brake_limit_mps2 && a->steer_limit_rad == b->steer_limit_rad);
        EXPECT_NEAR(b->jerk_brake_mps3, 0.0f, 0.0f); // never written while off
    }
    free_allocated(&bare);
    free_allocated(&generic);
    return 0;
}

static int test_init_derives_where_the_types_act(void) {
    Drive env = drive_test_env_config(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    free(env.map_name);
    env.vehicle_type_weight[VEHICLE_TYPE_GENERIC] = 1.0f;
    env.control_limit_scale_spread = 1.0f;

    env.control_limit_scale_spread = 1.5f;
    init_vehicle_types(&env);
    EXPECT_EQ_INT(env.vehicle_types_on, 0);
    EXPECT_EQ_INT(env.vehicle_limits_active, 1);
    env.control_limit_scale_spread = 1.0f;

    env.vehicle_type_weight[VEHICLE_TYPE_TRUCK] = 1.0f;
    env.vehicle_type_weight[VEHICLE_TYPE_TRACTOR_TRAILER] = 1.0f;
    init_vehicle_types(&env);
    EXPECT_EQ_INT(env.vehicle_types_on, 1);
    EXPECT_EQ_INT(env.vehicle_limits_active, 1);
    EXPECT_EQ_INT(env.rigs_active, 1);
    // the told ranges run over the weighted types' factors: generic 1, truck 0.8 / 1 / 0.5, tractor 0.7 / 1 / 0.375;
    // the braking column's top is a limit, the key (0 here) times the factor, capped by the type
    EXPECT_NEAR(env.brake_factor_min, 0.7f, 1e-6f);
    EXPECT_NEAR(env.brake_obs_top_mps2, 0.0f, 0.0f);
    EXPECT_NEAR(env.lateral_factor_min, 0.375f, 1e-6f);
    EXPECT_NEAR(env.steer_factor_max, 1.0f, 1e-6f);

    env.non_sdc_controller = CONTROLLER_IDM;
    init_vehicle_types(&env);
    EXPECT_EQ_INT(env.vehicle_limits_active, 1);
    EXPECT_EQ_INT(env.rigs_active, 0);
    env.non_sdc_controller = CONTROLLER_POLICY;

    env.eval_mode = 1;
    init_vehicle_types(&env);
    EXPECT_EQ_INT(env.vehicle_types_on, 1); // the ranges stay those the policy was trained with
    EXPECT_EQ_INT(env.vehicle_limits_active, 0);
    EXPECT_EQ_INT(env.rigs_active, 0);
    env.eval_training_render = 1;
    init_vehicle_types(&env);
    EXPECT_EQ_INT(env.vehicle_limits_active, 1);
    env.eval_mode = 0;
    env.eval_training_render = 0;

    env.cosim_eval_semantics = 1;
    init_vehicle_types(&env);
    EXPECT_EQ_INT(env.vehicle_limits_active, 0);
    env.cosim_eval_semantics = 0;

    env.simulation_mode = SIMULATION_MODE_REPLAY;
    init_vehicle_types(&env);
    EXPECT_EQ_INT(env.vehicle_limits_active, 0);

    env.vehicle_type_weight[VEHICLE_TYPE_BUS] = 1.0f;
    env.simulation_mode = SIMULATION_MODE_GIGAFLOW;
    init_vehicle_types(&env);
    EXPECT_NEAR(env.steer_factor_max, 0.6f / 0.55f, 1e-6f);
    return 0;
}

static int in_range(float value, VehicleRange range) {
    return value >= range.min_val && value <= range.max_val;
}

static int test_types_by_weight_with_their_sizes(void) {
    static const float weights[NUM_VEHICLE_TYPES] = {0.0f, 1.0f, 0.0f, 1.0f, 2.0f, 0.0f};
    srand(13);
    Drive env = make_types_env(TYPES_TEST_AGENTS, weights, 1.0f, 1);
    int counts[NUM_VEHICLE_TYPES] = {0};
    int total = 0;
    for (int reset = 0; reset < TYPES_TEST_RESETS; reset++) {
        if (reset > 0) {
            c_reset(&env);
        }
        for (int i = 0; i < env.active_agent_count; i++) {
            const Agent *agent = &env.agents[env.active_agent_indices[i]];
            if (agent->removed) {
                continue;
            }
            int t = agent->vehicle_type_idx;
            const VehicleType *type = &VEHICLE_TYPES[t];
            EXPECT_TRUE(weights[t] > 0.0f);
            EXPECT_TRUE(in_range(agent->sim_length, type->length_m));
            EXPECT_TRUE(agent->sim_width >= type->width_m.min_val && agent->sim_width <= type->width_m.max_val);
            EXPECT_TRUE(in_range(agent->sim_height, type->height_m));
            EXPECT_EQ_INT(agent->rig_role, RIG_ROLE_NONE);
            counts[t]++;
            total++;
        }
    }
    EXPECT_TRUE(total > 100);
    float bus_share = (float) counts[VEHICLE_TYPE_BUS] / (float) total;
    EXPECT_TRUE(bus_share > 0.35f && bus_share < 0.65f);
    EXPECT_TRUE(counts[VEHICLE_TYPE_CAR] > 0 && counts[VEHICLE_TYPE_TRUCK] > 0);
    free_allocated(&env);
    return 0;
}

static int test_limits_are_the_type_factor_times_the_draw(void) {
    static const float truck_only[NUM_VEHICLE_TYPES] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    srand(17);
    Drive env = make_types_env(16, truck_only, 1.0f, 1);
    const VehicleType *truck = &VEHICLE_TYPES[VEHICLE_TYPE_TRUCK];
    int brakes_differ = 0, brakes_at_top = 0;
    float first_brake = -1.0f;
    for (int i = 0; i < env.active_agent_count; i++) {
        const Agent *agent = &env.agents[env.active_agent_indices[i]];
        if (agent->removed) {
            continue;
        }
        EXPECT_EQ_INT(agent->vehicle_type_idx, VEHICLE_TYPE_TRUCK);
        // 0.8 x U(5, 11), capped at the truck's 7 m/s^2
        EXPECT_TRUE(agent->brake_limit_mps2 >= 0.8f * 5.0f - 1e-5f && agent->brake_limit_mps2 <= truck->brake_top_mps2);
        brakes_at_top += agent->brake_limit_mps2 == truck->brake_top_mps2;
        EXPECT_TRUE(agent->steer_limit_rad >= 0.5f - 1e-6f && agent->steer_limit_rad <= 0.85f + 1e-6f);
        EXPECT_TRUE(agent->lateral_limit_mps2 >= 2.0f - 1e-6f && agent->lateral_limit_mps2 <= 4.0f + 1e-6f);
        EXPECT_NEAR(agent->accel_nominal_mps2, truck->max_accel_mps2, 0.0f);
        // spread 1: the nominal values, without a draw
        EXPECT_NEAR(agent->steer_rate_limit_radps, truck->max_steering_rate_radps, 0.0f);
        EXPECT_NEAR(agent->jerk_accel_mps3, truck->max_jerk_accel_mps3, 0.0f);
        EXPECT_NEAR(agent->jerk_brake_mps3, truck->max_jerk_brake_mps3, 0.0f);
        EXPECT_NEAR(agent->jerk_lat_mps3, truck->max_jerk_lat_mps3, 0.0f);
        // what move_dynamics reads
        EXPECT_NEAR(accel_long_floor(&env, agent), -agent->brake_limit_mps2, 0.0f);
        EXPECT_NEAR(steer_limit_rad(&env, agent), agent->steer_limit_rad, 0.0f);
        EXPECT_NEAR(lateral_limit_mps2(&env, agent), agent->lateral_limit_mps2, 0.0f);
        EXPECT_NEAR(accel_cap_mps2(&env, agent, 1.0f), truck->max_accel_mps2, 1e-6f);
        EXPECT_NEAR(accel_cap_mps2(&env, agent, 2.0f), 1.5f * truck->max_accel_mps2, 1e-6f); // 2.4 capped at 1.8
        if (first_brake < 0.0f) {
            first_brake = agent->brake_limit_mps2;
        } else if (agent->brake_limit_mps2 != first_brake) {
            brakes_differ = 1;
        }
    }
    EXPECT_TRUE(brakes_differ);
    EXPECT_TRUE(brakes_at_top > 0); // 0.8 x 11 = 8.8 reaches over the top: about 3 draws in 8
    free_allocated(&env);

    // keys off: the factor times the reference's constants
    srand(17);
    env = make_types_env(8, truck_only, 1.0f, 0);
    for (int i = 0; i < env.active_agent_count; i++) {
        const Agent *agent = &env.agents[env.active_agent_indices[i]];
        if (agent->removed) {
            continue;
        }
        EXPECT_NEAR(agent->brake_limit_mps2, 0.8f * 5.0f, 1e-6f);
        EXPECT_NEAR(agent->steer_limit_rad, 1.0f * MAX_STEERING_ANGLE_RAD, 1e-6f);
        EXPECT_NEAR(agent->lateral_limit_mps2, 0.5f * 4.0f, 1e-6f);
    }
    free_allocated(&env);
    return 0;
}

static int test_spread_draws_around_the_nominal_values(void) {
    static const float generic_only[NUM_VEHICLE_TYPES] = {1.0f, 0, 0, 0, 0, 0};
    const float spread = 2.0f;
    srand(19);
    Drive env = make_types_env(TYPES_TEST_AGENTS, generic_only, spread, 1);
    EXPECT_EQ_INT(env.vehicle_types_on, 0);
    EXPECT_EQ_INT(env.vehicle_limits_active, 1);
    const VehicleType *generic = &VEHICLE_TYPES[VEHICLE_TYPE_GENERIC];
    int below = 0, above = 0;
    for (int i = 0; i < env.active_agent_count; i++) {
        const Agent *agent = &env.agents[env.active_agent_indices[i]];
        if (agent->removed) {
            continue;
        }
        EXPECT_EQ_INT(agent->vehicle_type_idx, VEHICLE_TYPE_GENERIC);
        // generic's sizes stay the reference's draw
        EXPECT_TRUE(agent->sim_length >= TRAIN_SPAWN_LENGTH_MIN_M && agent->sim_length <= TRAIN_SPAWN_LENGTH_MAX_M);
        float rate = agent->steer_rate_limit_radps / generic->max_steering_rate_radps;
        float jerk = agent->jerk_brake_mps3 / generic->max_jerk_brake_mps3;
        EXPECT_TRUE(rate >= 1.0f / spread - 1e-5f && rate <= spread + 1e-5f);
        EXPECT_TRUE(jerk >= 1.0f / spread - 1e-5f && jerk <= spread + 1e-5f);
        below += rate < 1.0f;
        above += rate > 1.0f;
        // the group A limits are generic's draws (factor 1)
        EXPECT_TRUE(agent->brake_limit_mps2 >= 5.0f && agent->brake_limit_mps2 <= 11.0f);
    }
    EXPECT_TRUE(below > 0 && above > 0);
    free_allocated(&env);
    return 0;
}

// One agent on the map, stepped by move_dynamics with the vehicle limits off, or on with the agent's own
static Drive dynamics_env(int limits_active) {
    srand(31);
    Drive env = drive_test_make_env(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 1, 0);
    env.vehicle_limits_active = limits_active;
    Agent *agent = &env.agents[env.active_agent_indices[0]];
    agent->reward_coefs[REWARD_COEF_THROTTLE] = 1.0f;
    agent->reward_coefs[REWARD_COEF_STEER] = 1.0f;
    agent->reward_coefs[REWARD_COEF_ACC] = 1.0f;
    agent->reward_coefs[REWARD_COEF_SPEED] = 1.0f;
    agent->sim_vx = 8.0f * agent->cos_heading;
    agent->sim_vy = 8.0f * agent->sin_heading;
    update_agent_speed(agent);
    return env;
}

static Agent *dynamics_agent(Drive *env) {
    return &env->agents[env->active_agent_indices[0]];
}

static void set_actions(Drive *env, float longitudinal, float lateral) {
    env->actions[0] = longitudinal;
    env->actions[1] = lateral;
}

static void set_nominal_limits(Agent *agent, int type_idx) {
    const VehicleType *type = &VEHICLE_TYPES[type_idx];
    agent->vehicle_type_idx = type_idx;
    agent->brake_limit_mps2 = type->max_brake_mps2;
    agent->steer_limit_rad = type->max_steering_angle_rad;
    agent->lateral_limit_mps2 = type->max_lat_accel_mps2;
    agent->accel_nominal_mps2 = type->max_accel_mps2;
    agent->accel_cap_top_mps2 = type->accel_cap_top_mps2;
    agent->steer_rate_limit_radps = type->max_steering_rate_radps;
    agent->jerk_accel_mps3 = type->max_jerk_accel_mps3;
    agent->jerk_brake_mps3 = type->max_jerk_brake_mps3;
    agent->jerk_lat_mps3 = type->max_jerk_lat_mps3;
}

static int test_generic_nominal_limits_drive_the_reference_path(void) {
    Drive env_off = dynamics_env(0);
    Drive env_on = dynamics_env(1);
    Agent *off = dynamics_agent(&env_off);
    Agent *on = dynamics_agent(&env_on);
    set_nominal_limits(on, VEHICLE_TYPE_GENERIC);
    for (int step = 0; step < 80; step++) {
        set_actions(&env_off, sinf(0.37f * (float) step), cosf(0.23f * (float) step));
        set_actions(&env_on, sinf(0.37f * (float) step), cosf(0.23f * (float) step));
        move_dynamics(&env_off, 0, env_off.active_agent_indices[0]);
        move_dynamics(&env_on, 0, env_on.active_agent_indices[0]);
        EXPECT_TRUE(off->sim_x == on->sim_x && off->sim_y == on->sim_y && off->sim_heading == on->sim_heading);
        EXPECT_TRUE(off->accel_long == on->accel_long && off->accel_lat == on->accel_lat);
        EXPECT_TRUE(off->steering_angle == on->steering_angle);
    }
    free_allocated(&env_off);
    free_allocated(&env_on);
    return 0;
}

static int test_jerks_scale_with_the_agent(void) {
    Drive env = dynamics_env(1);
    Agent *truck = dynamics_agent(&env);
    int idx = env.active_agent_indices[0];
    set_nominal_limits(truck, VEHICLE_TYPE_TRUCK);
    truck->jerk_brake_mps3 = 6.0f;
    set_actions(&env, -1.0f, 0.0f);
    move_dynamics(&env, 0, idx);
    EXPECT_NEAR(truck->accel_long, -6.0f * env.dt, 1e-6f);
    free_allocated(&env);

    env = dynamics_env(1);
    truck = dynamics_agent(&env);
    set_nominal_limits(truck, VEHICLE_TYPE_TRUCK);
    truck->jerk_accel_mps3 = 3.0f;
    set_actions(&env, 1.0f, 0.0f);
    move_dynamics(&env, 0, idx);
    EXPECT_NEAR(truck->accel_long, 3.0f * env.dt, 1e-6f);
    // the cap: the type's nominal accel times C_acc
    for (int step = 0; step < 30; step++) {
        move_dynamics(&env, 0, idx);
    }
    EXPECT_TRUE(truck->accel_long <= VEHICLE_TYPES[VEHICLE_TYPE_TRUCK].max_accel_mps2 + 1e-6f);

    // the lateral jerk: JERK_LAT's 4 times jerk_lat / 4, or the swerve's times the same
    truck->jerk_lat_mps3 = 2.0f;
    EXPECT_NEAR(jerk_lat_mps3(&env, truck), 2.0f, 1e-6f);
    env.swerve_jerk_mps3 = 15.0f;
    EXPECT_NEAR(jerk_lat_mps3(&env, truck), 7.5f, 1e-6f);
    env.vehicle_limits_active = 0;
    EXPECT_NEAR(jerk_lat_mps3(&env, truck), 15.0f, 0.0f);
    EXPECT_NEAR(jerk_brake_mps3(&env, truck), 15.0f, 0.0f);
    EXPECT_NEAR(steer_rate_limit_radps(&env, truck), MAX_STEERING_RATE_RADPS, 0.0f);
    free_allocated(&env);
    return 0;
}

static int test_steering_rate_is_the_agent_limit(void) {
    Drive env = dynamics_env(1);
    Agent *slow = dynamics_agent(&env);
    set_nominal_limits(slow, VEHICLE_TYPE_GENERIC);
    slow->steer_rate_limit_radps = 0.05f;
    slow->steering_angle = 0.0f;
    slow->accel_lat = 3.9f; // asks for a large angle at once
    set_actions(&env, 0.0f, 1.0f);
    move_dynamics(&env, 0, env.active_agent_indices[0]);
    EXPECT_NEAR(fabsf(slow->steering_angle), 0.05f * env.dt, 1e-6f);
    free_allocated(&env);
    return 0;
}

// The tops (ours): every type but generic stops its accel cap at 1.5 x nominal; truck, bus and the tractor-trailer stop
// their braking at 7, 7 and 6.5 m/s^2. Generic has neither, so its limits are the product and the draw unchanged
static int test_type_tops_cap_the_accel_and_the_braking(void) {
    Drive env = {0};
    env.vehicle_limits_active = 1;
    for (int t = 0; t < NUM_VEHICLE_TYPES; t++) {
        const VehicleType *type = &VEHICLE_TYPES[t];
        Agent agent = {0};
        set_nominal_limits(&agent, t);
        float low = accel_cap_mps2(&env, &agent, 1.0f), high = accel_cap_mps2(&env, &agent, 3.0f);
        EXPECT_NEAR(low, type->max_accel_mps2, 0.0f);
        if (t == VEHICLE_TYPE_GENERIC) {
            EXPECT_TRUE(isinf(type->accel_cap_top_mps2) && isinf(type->brake_top_mps2));
            EXPECT_NEAR(high, 3.0f * ACCEL_LONG_LIMIT[1], 0.0f); // 7.5 m/s^2, as without types
        } else {
            EXPECT_NEAR(high, 1.5f * type->max_accel_mps2, 1e-6f);
        }
    }
    EXPECT_NEAR(VEHICLE_TYPES[VEHICLE_TYPE_TRUCK].brake_top_mps2, 7.0f, 0.0f);
    EXPECT_NEAR(VEHICLE_TYPES[VEHICLE_TYPE_BUS].brake_top_mps2, 7.0f, 0.0f);
    EXPECT_NEAR(VEHICLE_TYPES[VEHICLE_TYPE_TRACTOR_TRAILER].brake_top_mps2, 6.5f, 0.0f);
    EXPECT_TRUE(isinf(VEHICLE_TYPES[VEHICLE_TYPE_CAR].brake_top_mps2) && isinf(VEHICLE_TYPES[VEHICLE_TYPE_VAN].brake_top_mps2));
    return 0;
}

static int test_told_columns_span_the_weighted_types(void) {
    Drive env = {0};
    set_training_limit_keys(&env);
    env.simulation_mode = SIMULATION_MODE_GIGAFLOW;
    env.vehicle_type_weight[VEHICLE_TYPE_GENERIC] = 1.0f;
    env.vehicle_type_weight[VEHICLE_TYPE_TRACTOR_TRAILER] = 1.0f;
    env.sdc_controller = CONTROLLER_POLICY;
    env.non_sdc_controller = CONTROLLER_POLICY;
    env.control_limit_scale_spread = 1.0f;
    init_vehicle_types(&env);
    Agent agent = {0};
    agent.brake_limit_mps2 = 0.7f * 5.0f;
    agent.steer_limit_rad = STEER_LIMIT_RANDOM_MIN_RAD;
    agent.lateral_limit_mps2 = 0.375f * 4.0f;
    float obs[3];
    EXPECT_EQ_INT(write_limit_obs(&env, &agent, obs, 0), 3);
    EXPECT_NEAR(obs[0], -1.0f, 1e-5f);
    EXPECT_NEAR(obs[1], -1.0f, 1e-5f);
    EXPECT_NEAR(obs[2], -1.0f, 1e-5f);
    agent.brake_limit_mps2 = 11.0f;
    agent.steer_limit_rad = 0.85f;
    agent.lateral_limit_mps2 = 8.0f;
    write_limit_obs(&env, &agent, obs, 0);
    EXPECT_NEAR(obs[0], 1.0f, 1e-5f);
    EXPECT_NEAR(obs[1], 1.0f, 1e-5f);
    EXPECT_NEAR(obs[2], 1.0f, 1e-5f);
    // the tractor-trailer alone: its braking top of 6.5 m/s^2 is the column's +1 (0.7 x 11 = 7.7 would never be drawn)
    env.vehicle_type_weight[VEHICLE_TYPE_GENERIC] = 0.0f;
    init_vehicle_types(&env);
    EXPECT_NEAR(env.brake_obs_top_mps2, 6.5f, 0.0f);
    agent.brake_limit_mps2 = 6.5f;
    write_limit_obs(&env, &agent, obs, 0);
    EXPECT_NEAR(obs[0], 1.0f, 1e-5f);
    env.vehicle_type_weight[VEHICLE_TYPE_GENERIC] = 1.0f;
    // without the types the ranges are the keys' own
    env.vehicle_type_weight[VEHICLE_TYPE_TRACTOR_TRAILER] = 0.0f;
    init_vehicle_types(&env);
    agent.brake_limit_mps2 = 5.0f;
    write_limit_obs(&env, &agent, obs, 0);
    EXPECT_NEAR(obs[0], -1.0f, 1e-5f);
    return 0;
}

static int test_extended_ego_columns(void) {
    static const float generic_only[NUM_VEHICLE_TYPES] = {1.0f, 0, 0, 0, 0, 0};
    srand(23);
    Drive env = drive_test_env_config(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 2, 0);
    env.reward_randomization = 1;
    for (int t = 0; t < NUM_VEHICLE_TYPES; t++) {
        env.vehicle_type_weight[t] = generic_only[t];
    }
    env.control_limit_scale_spread = 1.0f;
    env.max_articulation_angle_rad = 1.22f;
    env.obs_ego_extended = 1;
    set_training_limit_keys(&env);
    init_vehicle_types(&env);
    allocate(&env);
    c_reset(&env);
    int obs_size = compute_observation_size(&env);
    EXPECT_EQ_INT(ego_obs_count(&env), EGO_FEATURES + EGO_EXTENDED_FEATURES);
    for (int i = 0; i < env.active_agent_count; i++) {
        const Agent *agent = &env.agents[env.active_agent_indices[i]];
        const float *ext = &env.observations[i * obs_size + EGO_FEATURES];
        float c_acc = agent->reward_coefs[REWARD_COEF_ACC];
        EXPECT_NEAR(ext[0], fminf(1.0f, ACCEL_LONG_LIMIT[1] * c_acc / (ACCEL_LONG_LIMIT[1] * 3.0f)), 1e-6f);
        // the limits off: generic's nominal values, half the scale
        for (int k = 1; k < EGO_LIMIT_FEATURES; k++) {
            EXPECT_NEAR(ext[k], 0.5f, 1e-6f);
        }
        for (int k = 0; k < EGO_TRAILER_FEATURES; k++) {
            EXPECT_NEAR(ext[EGO_LIMIT_FEATURES + k], 0.0f, 0.0f);
        }
    }
    free_allocated(&env);
    return 0;
}

static int test_log_sums_per_type(void) {
    static const float weights[NUM_VEHICLE_TYPES] = {0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    srand(29);
    Drive env = make_types_env(8, weights, 1.0f, 1);
    memset(&env.log, 0, sizeof(env.log));
    int expected_count[NUM_VEHICLE_TYPES] = {0};
    int expected_collisions[NUM_VEHICLE_TYPES] = {0};
    for (int i = 0; i < env.active_agent_count; i++) {
        const Agent *agent = &env.agents[env.active_agent_indices[i]];
        env.logs[i].collision_rate = (float) (i % 2);
        env.logs[i].episode_return = 1.0f;
        expected_count[agent->vehicle_type_idx]++;
        expected_collisions[agent->vehicle_type_idx] += i % 2;
    }
    add_log(&env);
    for (int t = 0; t < NUM_VEHICLE_TYPES; t++) {
        EXPECT_NEAR(env.log.vehicle_type_count[t], (float) expected_count[t], 0.0f);
        EXPECT_NEAR(env.log.vehicle_type_collision[t], (float) expected_collisions[t], 0.0f);
        EXPECT_NEAR(env.log.vehicle_type_episode_return[t], (float) expected_count[t], 0.0f);
    }
    EXPECT_NEAR(env.log.vehicle_type_count[VEHICLE_TYPE_GENERIC], 0.0f, 0.0f);
    free_allocated(&env);
    return 0;
}

int main(void) {
    int failures = 0;
    RUN_TEST(test_defaults_turn_nothing_on_and_draw_nothing);
    RUN_TEST(test_init_derives_where_the_types_act);
    RUN_TEST(test_types_by_weight_with_their_sizes);
    RUN_TEST(test_limits_are_the_type_factor_times_the_draw);
    RUN_TEST(test_spread_draws_around_the_nominal_values);
    RUN_TEST(test_generic_nominal_limits_drive_the_reference_path);
    RUN_TEST(test_jerks_scale_with_the_agent);
    RUN_TEST(test_steering_rate_is_the_agent_limit);
    RUN_TEST(test_type_tops_cap_the_accel_and_the_braking);
    RUN_TEST(test_told_columns_span_the_weighted_types);
    RUN_TEST(test_extended_ego_columns);
    RUN_TEST(test_log_sums_per_type);
    return test_summary(failures);
}
