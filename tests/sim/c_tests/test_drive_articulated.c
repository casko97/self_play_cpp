#include "include/drive_fixture.h"
#include "include/test.h"

// Articulated tractor-trailer rigs (sim/drive/articulated.h), ported from OpenGigaflow's branch articulated-vehicle
// (tests/drive/test_drive_articulated.c at 9a85196), and the rig's infractions charged to its tractor

#define RIG_HITCH_OFFSET_M 2.0f
#define RIG_TRAILER_LENGTH_M 12.0f
#define RIG_HITCH_TO_AXLE_M 8.0f
#define RIG_DT_S 0.1f
#define RIG_SPEED_MPS 5.0f
#define RIG_MAX_ARTICULATION_RAD 1.22f
#define FAILED_SPAWN_RIGS 400 // more 20 m rigs than Town01 holds

typedef struct {
    Drive env;
    Agent agents[3]; // 0: tractor, 1: other car, 2: the tractor's trailer
    int active_indices[2];
    int static_indices[1];
} RigScene;

static void rig_scene_init(RigScene *scene) {
    memset(scene, 0, sizeof(*scene));
    scene->agents[0] = drive_test_agent(0.0f, 0.0f, 0.0f);
    scene->agents[0].sim_length = 6.5f;
    scene->agents[0].sim_width = 2.5f;
    scene->agents[0].hitch_offset_m = RIG_HITCH_OFFSET_M;
    update_agent_radius(&scene->agents[0]);
    scene->agents[1] = drive_test_agent(100.0f, 100.0f, 0.0f);
    Agent trailer_template = {0};
    trailer_template.sim_length = RIG_TRAILER_LENGTH_M;
    trailer_template.sim_width = 2.5f;
    trailer_template.sim_height = 1.5f;
    trailer_template.hitch_to_axle_m = RIG_HITCH_TO_AXLE_M;
    trailer_template.hitch_to_center_m = 0.5f * RIG_TRAILER_LENGTH_M - TRAILER_KINGPIN_FROM_FRONT_M;

    Drive *env = &scene->env;
    env->agents = scene->agents;
    env->dt = RIG_DT_S;
    env->max_articulation_angle_rad = RIG_MAX_ARTICULATION_RAD;
    env->first_trailer_slot_idx = 2;
    env->trailer_slots = 1;
    scene->active_indices[0] = 0;
    scene->active_indices[1] = 1;
    scene->static_indices[0] = 2;
    env->active_agent_indices = scene->active_indices;
    env->static_agent_indices = scene->static_indices;
    env->active_agent_count = 2;
    env->static_agent_count = 1;
    env->num_agents = 3;
    env->num_total_agents = 3;
    attach_trailer(env, 0, &trailer_template);
}

static void set_tractor_pose(Agent *tractor, float x, float y, float heading) {
    copy_pose_to_prev(tractor);
    tractor->sim_x = x;
    tractor->sim_y = y;
    tractor->sim_heading = normalize_heading(heading);
    tractor->cos_heading = cosf(tractor->sim_heading);
    tractor->sin_heading = sinf(tractor->sim_heading);
}

static float hitch_to_axle_distance(const Agent *tractor, const Agent *trailer) {
    float hitch[2];
    compute_hitch_point(tractor, tractor->cos_heading, tractor->sin_heading, tractor->sim_x, tractor->sim_y, hitch);
    float center_to_axle_m = trailer->hitch_to_axle_m - trailer->hitch_to_center_m;
    float axle_x = trailer->sim_x - center_to_axle_m * trailer->cos_heading;
    float axle_y = trailer->sim_y - center_to_axle_m * trailer->sin_heading;
    return compute_euclidean_distance(hitch[0], hitch[1], axle_x, axle_y);
}

static float articulation_rad(const Agent *tractor, const Agent *trailer) {
    return normalize_heading(trailer->sim_heading - tractor->sim_heading);
}

static int test_attached_trailer_is_aligned_behind_hitch(void) {
    RigScene scene;
    rig_scene_init(&scene);
    Agent *tractor = &scene.agents[0];
    Agent *trailer = &scene.agents[2];
    EXPECT_EQ_INT(tractor->rig_role, RIG_ROLE_TRACTOR);
    EXPECT_EQ_INT(tractor->rig_partner_idx, 2);
    EXPECT_EQ_INT(trailer->rig_role, RIG_ROLE_TRAILER);
    EXPECT_EQ_INT(trailer->rig_partner_idx, 0);
    EXPECT_NEAR(trailer->sim_heading, 0.0f, 1e-6f);
    EXPECT_NEAR(trailer->sim_x, -RIG_HITCH_OFFSET_M - trailer->hitch_to_center_m, 1e-5f);
    EXPECT_NEAR(trailer->sim_y, 0.0f, 1e-6f);
    EXPECT_NEAR(hitch_to_axle_distance(tractor, trailer), RIG_HITCH_TO_AXLE_M, 1e-4f);
    return 0;
}

static int test_straight_driving_keeps_trailer_aligned(void) {
    RigScene scene;
    rig_scene_init(&scene);
    Agent *tractor = &scene.agents[0];
    Agent *trailer = &scene.agents[2];
    for (int step = 1; step <= 50; step++) {
        set_tractor_pose(tractor, step * RIG_SPEED_MPS * RIG_DT_S, 0.0f, 0.0f);
        move_trailer(&scene.env, 0);
        EXPECT_NEAR(trailer->sim_heading, 0.0f, 1e-5f);
        EXPECT_NEAR(hitch_to_axle_distance(tractor, trailer), RIG_HITCH_TO_AXLE_M, 1e-3f);
    }
    EXPECT_NEAR(trailer->sim_speed, RIG_SPEED_MPS, 1e-3f);
    EXPECT_TRUE(trailer->sim_speed_signed > 0.0f);
    return 0;
}

static int test_reverse_straight_keeps_trailer_aligned(void) {
    RigScene scene;
    rig_scene_init(&scene);
    Agent *tractor = &scene.agents[0];
    Agent *trailer = &scene.agents[2];
    for (int step = 1; step <= 50; step++) {
        set_tractor_pose(tractor, -step * RIG_SPEED_MPS * RIG_DT_S, 0.0f, 0.0f);
        move_trailer(&scene.env, 0);
    }
    EXPECT_NEAR(trailer->sim_heading, 0.0f, 1e-5f);
    EXPECT_TRUE(trailer->sim_speed_signed < 0.0f);
    EXPECT_NEAR(hitch_to_axle_distance(tractor, trailer), RIG_HITCH_TO_AXLE_M, 1e-3f);
    return 0;
}

// left turn of radius R: steady trailer lag is atan(a/R) + asin(b/hypot(R, a))
static int test_steady_turn_converges_to_analytic_articulation(void) {
    RigScene scene;
    rig_scene_init(&scene);
    Agent *tractor = &scene.agents[0];
    Agent *trailer = &scene.agents[2];
    const float turn_radius_m = 20.0f;
    const float yaw_step_rad = RIG_SPEED_MPS * RIG_DT_S / turn_radius_m;
    for (int step = 1; step <= 800; step++) {
        float yaw = step * yaw_step_rad;
        set_tractor_pose(tractor, turn_radius_m * sinf(yaw), turn_radius_m * (1.0f - cosf(yaw)), yaw);
        move_trailer(&scene.env, 0);
        EXPECT_NEAR(hitch_to_axle_distance(tractor, trailer), RIG_HITCH_TO_AXLE_M, 1e-3f);
    }
    float hitch_radius_m = hypotf(turn_radius_m, RIG_HITCH_OFFSET_M);
    float expected_rad = -(atanf(RIG_HITCH_OFFSET_M / turn_radius_m) + asinf(RIG_HITCH_TO_AXLE_M / hitch_radius_m));
    EXPECT_NEAR(articulation_rad(tractor, trailer), expected_rad, 0.01f);
    EXPECT_EQ_INT(trailer->articulation_clamped, 0);
    return 0;
}

static int test_tight_turn_is_clamped_at_the_articulation_limit(void) {
    RigScene scene;
    rig_scene_init(&scene);
    Agent *tractor = &scene.agents[0];
    Agent *trailer = &scene.agents[2];
    const float turn_radius_m = 3.0f;
    const float yaw_step_rad = RIG_SPEED_MPS * RIG_DT_S / turn_radius_m;
    int clamped_steps = 0;
    for (int step = 1; step <= 200; step++) {
        float yaw = step * yaw_step_rad;
        set_tractor_pose(tractor, turn_radius_m * sinf(yaw), turn_radius_m * (1.0f - cosf(yaw)), yaw);
        move_trailer(&scene.env, 0);
        EXPECT_TRUE(fabsf(articulation_rad(tractor, trailer)) <= RIG_MAX_ARTICULATION_RAD + 1e-4f);
        clamped_steps += trailer->articulation_clamped;
    }
    EXPECT_TRUE(clamped_steps > 0);
    return 0;
}

static int test_invalid_tractor_invalidates_trailer(void) {
    RigScene scene;
    rig_scene_init(&scene);
    invalidate_agent(&scene.agents[0]);
    move_trailer(&scene.env, 0);
    EXPECT_EQ_INT(scene.agents[2].sim_valid, 0);
    EXPECT_NEAR(scene.agents[2].sim_x, INVALID_POSITION, 1e-3f);
    return 0;
}

static int test_own_trailer_never_collides_but_others_hit_it(void) {
    RigScene scene;
    rig_scene_init(&scene);
    Agent *trailer = &scene.agents[2];
    Agent *other = &scene.agents[1];
    EXPECT_TRUE(check_obb_collision(&scene.agents[0], trailer));
    EXPECT_EQ_INT(collision_check(&scene.env, 0), -1);
    EXPECT_EQ_INT(collision_check(&scene.env, 2), -1);

    other->sim_x = trailer->sim_x;
    other->sim_y = trailer->sim_y + 1.0f;
    copy_pose_to_prev(other);
    EXPECT_EQ_INT(collision_check(&scene.env, 1), 2);
    EXPECT_EQ_INT(collision_check(&scene.env, 2), 1);
    EXPECT_EQ_INT(collision_check(&scene.env, 0), -1);
    return 0;
}

// A training env whose spawns are tractor-trailers by the given weights (generic, tractor_trailer)
static Drive make_rig_env_weighted(int num_agents, float generic_weight, float rig_weight, int ego_extended) {
    Drive env = drive_test_env_config(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, num_agents, 0);
    env.vehicle_type_weight[VEHICLE_TYPE_GENERIC] = generic_weight;
    env.vehicle_type_weight[VEHICLE_TYPE_TRACTOR_TRAILER] = rig_weight;
    env.control_limit_scale_spread = 1.0f;
    env.max_articulation_angle_rad = RIG_MAX_ARTICULATION_RAD;
    env.obs_ego_extended = ego_extended;
    init_vehicle_types(&env);
    allocate(&env);
    c_reset(&env);
    return env;
}

// generic weight 0 makes every spawn a rig when rig_weight > 0
static Drive make_rig_env(int num_agents, float rig_weight) {
    return make_rig_env_weighted(num_agents, rig_weight > 0.0f ? 0.0f : 1.0f, rig_weight, 0);
}

static int test_spawned_rigs_are_clear_of_other_agents(void) {
    srand(41);
    Drive env = make_rig_env(8, 1.0f);
    EXPECT_EQ_INT(env.trailer_slots, 8);
    EXPECT_EQ_INT(env.num_agents, 16);
    int rig_count = 0;
    for (int i = 0; i < env.active_agent_count; i++) {
        Agent *tractor = &env.agents[env.active_agent_indices[i]];
        if (tractor->removed) {
            continue;
        }
        EXPECT_EQ_INT(tractor->rig_role, RIG_ROLE_TRACTOR);
        Agent *trailer = &env.agents[tractor->rig_partner_idx];
        EXPECT_EQ_INT(trailer->sim_valid, 1);
        EXPECT_NEAR(hitch_to_axle_distance(tractor, trailer), trailer->hitch_to_axle_m, 1e-3f);
        for (int j = 0; j < env.num_total_agents; j++) {
            Agent *other = &env.agents[j];
            if (j == env.active_agent_indices[i] || other == trailer || other->sim_valid != 1) {
                continue;
            }
            EXPECT_FALSE(check_obb_collision(trailer, other));
        }
        rig_count++;
    }
    EXPECT_TRUE(rig_count > 0);
    free_allocated(&env);
    return 0;
}

static int test_rig_hides_own_trailer_from_partner_obs(void) {
    srand(43);
    Drive env = make_rig_env(1, 1.0f);
    Agent *tractor = &env.agents[env.active_agent_indices[0]];
    EXPECT_EQ_INT(tractor->rig_role, RIG_ROLE_TRACTOR);
    int obs_size = compute_observation_size(&env);
    float partner_count = env.observations[obs_size - OBS_VALID_COUNT_FEATURES + 2];
    EXPECT_NEAR(partner_count, 0.0f, 0.0f);
    free_allocated(&env);
    return 0;
}

static int test_rig_trailer_follows_through_c_step(void) {
    srand(47);
    Drive env = make_rig_env(4, 1.0f);
    float (*actions)[2] = (float (*)[2]) env.actions;
    for (int i = 0; i < env.active_agent_count; i++) {
        actions[i][0] = 1.0f;
        actions[i][1] = 0.3f;
    }
    for (int step = 0; step < 30; step++) {
        c_step(&env);
    }
    for (int i = 0; i < env.active_agent_count; i++) {
        Agent *tractor = &env.agents[env.active_agent_indices[i]];
        if (tractor->removed || tractor->rig_role != RIG_ROLE_TRACTOR) {
            continue;
        }
        Agent *trailer = &env.agents[tractor->rig_partner_idx];
        EXPECT_NEAR(hitch_to_axle_distance(tractor, trailer), trailer->hitch_to_axle_m, 1e-2f);
        EXPECT_TRUE(fabsf(articulation_rad(tractor, trailer)) <= env.max_articulation_angle_rad + 1e-4f);
    }
    free_allocated(&env);
    return 0;
}

// 128 rigs with 29 m trailers do not all fit on the map, so some spawns fail
// More rigs than the map holds: a tractor whose spawn fails leaves its trailer slot invalid and unlisted
static int test_failed_rig_spawn_leaves_trailer_invalid(void) {
    srand(53);
    Drive env = make_rig_env(FAILED_SPAWN_RIGS, 1.0f);
    int removed_count = 0;
    for (int i = 0; i < env.active_agent_count; i++) {
        Agent *tractor = &env.agents[env.active_agent_indices[i]];
        if (!tractor->removed) {
            continue;
        }
        removed_count++;
        EXPECT_EQ_INT(tractor->rig_role, RIG_ROLE_NONE);
        EXPECT_EQ_INT(env.agents[env.first_trailer_slot_idx + i].sim_valid, 0);
    }
    EXPECT_TRUE(removed_count > 0);
    EXPECT_EQ_INT(env.static_agent_count, env.active_agent_count - removed_count);
    free_allocated(&env);
    return 0;
}

static int test_no_rigs_when_rig_weight_is_zero(void) {
    srand(59);
    Drive env = make_rig_env(4, 0.0f);
    EXPECT_EQ_INT(env.trailer_slots, 0);
    EXPECT_EQ_INT(env.num_agents, 4);
    for (int i = 0; i < env.active_agent_count; i++) {
        EXPECT_EQ_INT(env.agents[env.active_agent_indices[i]].rig_role, RIG_ROLE_NONE);
    }
    free_allocated(&env);
    return 0;
}

static int expect_static_list_holds_attached_trailers(const Drive *env) {
    int attached_count = 0;
    for (int k = 0; k < env->trailer_slots; k++) {
        const Agent *trailer = &env->agents[env->first_trailer_slot_idx + k];
        if (trailer->rig_role != RIG_ROLE_TRAILER) {
            continue;
        }
        EXPECT_NEAR(trailer->seconds_stopped, 0.0f, 0.0f);
        attached_count++;
    }
    EXPECT_TRUE(attached_count > 0 && attached_count < env->trailer_slots);
    EXPECT_EQ_INT(env->static_agent_count, attached_count);
    EXPECT_EQ_INT(env->num_agents, env->active_agent_count + attached_count);
    int previous_trailer_idx = -1;
    for (int listed = 0; listed < env->static_agent_count; listed++) {
        int trailer_idx = env->static_agent_indices[listed];
        EXPECT_EQ_INT(env->agents[trailer_idx].rig_role, RIG_ROLE_TRAILER);
        EXPECT_TRUE(trailer_idx > previous_trailer_idx);
        previous_trailer_idx = trailer_idx;
    }
    return 0;
}

static int test_static_list_holds_only_attached_trailers(void) {
    srand(61);
    Drive env = make_rig_env_weighted(16, 0.5f, 0.5f, 0);
    EXPECT_EQ_INT(expect_static_list_holds_attached_trailers(&env), 0);
    c_step(&env);
    for (int k = 0; k < env.trailer_slots; k++) {
        env.agents[env.first_trailer_slot_idx + k].seconds_stopped = 100.0f;
    }
    c_reset(&env);
    EXPECT_EQ_INT(expect_static_list_holds_attached_trailers(&env), 0);
    free_allocated(&env);
    return 0;
}

static void set_heading(Agent *agent, float heading_rad, float prev_heading_rad) {
    agent->sim_heading = heading_rad;
    agent->cos_heading = cosf(heading_rad);
    agent->sin_heading = sinf(heading_rad);
    agent->prev_cos_heading = cosf(prev_heading_rad);
    agent->prev_sin_heading = sinf(prev_heading_rad);
}

// env.obs_ego_inputs extended: the trailer's 6 columns follow the 5 limit columns
static int test_ego_trailer_obs_after_the_limit_columns(void) {
    srand(67);
    Drive env = make_rig_env_weighted(1, 0.0f, 1.0f, 1);
    Agent *tractor = &env.agents[env.active_agent_indices[0]];
    EXPECT_EQ_INT(tractor->rig_role, RIG_ROLE_TRACTOR);
    Agent *trailer = &env.agents[tractor->rig_partner_idx];
    const float *trailer_obs = &env.observations[EGO_FEATURES + EGO_LIMIT_FEATURES];
    EXPECT_NEAR(trailer_obs[0], 1.0f, 0.0f);
    EXPECT_NEAR(trailer_obs[1], trailer->sim_length / env.obs_norm_veh_length_m, 1e-6f);
    EXPECT_NEAR(trailer_obs[2], tractor->hitch_offset_m / env.obs_norm_veh_length_m, 1e-6f);
    EXPECT_NEAR(trailer_obs[3], trailer->hitch_to_axle_m / env.obs_norm_veh_length_m, 1e-6f);
    EXPECT_NEAR(trailer_obs[4], 0.0f, 1e-5f);
    EXPECT_NEAR(trailer_obs[5], 0.0f, 1e-5f);
    // the tractor's limits: its type's nominal ones (spread 1) over twice generic's
    const float *limit_obs_row = &env.observations[EGO_FEATURES];
    const VehicleType *rig = &VEHICLE_TYPES[VEHICLE_TYPE_TRACTOR_TRAILER];
    const VehicleType *generic = &VEHICLE_TYPES[VEHICLE_TYPE_GENERIC];
    EXPECT_NEAR(limit_obs_row[1], rig->max_steering_rate_radps / (2.0f * generic->max_steering_rate_radps), 1e-6f);
    EXPECT_NEAR(limit_obs_row[3], rig->max_jerk_brake_mps3 / (2.0f * generic->max_jerk_brake_mps3), 1e-6f);

    float tractor_heading_rad = tractor->sim_heading;
    set_heading(tractor, tractor_heading_rad, tractor_heading_rad);
    set_heading(trailer, tractor_heading_rad + 0.3f, tractor_heading_rad + 0.27f);
    compute_observations(&env);
    EXPECT_NEAR(trailer_obs[4], 0.3f / env.max_articulation_angle_rad, 1e-5f);
    EXPECT_NEAR(trailer_obs[5], 0.03f / env.dt / OBS_NORM_ARTICULATION_RATE_RADPS, 1e-4f);
    free_allocated(&env);
    return 0;
}

static int test_single_body_ego_observes_zero_trailer_block(void) {
    srand(71);
    Drive env = make_rig_env_weighted(2, 1.0f, 0.0f, 1);
    int obs_size = compute_observation_size(&env);
    for (int i = 0; i < env.active_agent_count; i++) {
        for (int column = 0; column < EGO_TRAILER_FEATURES; column++) {
            EXPECT_NEAR(env.observations[i * obs_size + EGO_FEATURES + EGO_LIMIT_FEATURES + column], 0.0f, 0.0f);
        }
    }
    free_allocated(&env);
    return 0;
}

#define FAULT_BODY_TRACTOR 0
#define FAULT_BODY_TRAILER 2

typedef struct {
    const char *title;
    float articulation_rad;
    float trailer_yaw_per_step_rad; // > 0 turns left; the trailer rear swings right
    float rig_speed_mps;            // signed: < 0 reverses
    float other_x_m;
    float other_y_m;
    float other_heading_rad;
    float other_speed_mps;
    int expected_body;
    int expected_rig_at_fault;
    int expected_other_at_fault;
} FaultScene;

// the tractor sits at the origin heading +x; its trailer spans x in [-13, -1] when straight
static const FaultScene FAULT_SCENES[] = {
    {"Car merges into the trailer's side", 0.0f, 0.0f, 5.0f, -6.0f, 2.6f, -0.785f, 4.0f, FAULT_BODY_TRAILER, 0, 1},
    {"Car rear-ends the trailer", 0.0f, 0.0f, 5.0f, -14.5f, 0.0f, 0.0f, 8.0f, FAULT_BODY_TRAILER, 0, 1},
    {"Turning trailer sweeps into a stopped car",
     0.0f,
     -0.1f,
     5.0f,
     -12.0f,
     2.1f,
     0.0f,
     0.0f,
     FAULT_BODY_TRAILER,
     1,
     0},
    {"Trailer sweeps into a car driving alongside",
     -0.15f,
     -0.1f,
     5.0f,
     -11.0f,
     2.7f,
     0.0f,
     5.0f,
     FAULT_BODY_TRAILER,
     1,
     0},
    {"Reversing trailer hits a stopped car", 0.0f, 0.0f, -3.0f, -14.5f, 0.0f, 0.0f, 0.0f, FAULT_BODY_TRAILER, 1, 0},
    {"Tractor rear-ends a slower car", 0.0f, 0.0f, 5.0f, 4.5f, 0.0f, 0.0f, 2.0f, FAULT_BODY_TRACTOR, 1, 0},
};
#define FAULT_SCENE_COUNT ((int) (sizeof(FAULT_SCENES) / sizeof(FAULT_SCENES[0])))

static void set_planar_velocity(Agent *agent, float speed_mps, float heading_rad) {
    agent->sim_vx = speed_mps * cosf(heading_rad);
    agent->sim_vy = speed_mps * sinf(heading_rad);
    update_agent_speed(agent);
}

static void build_fault_scene(RigScene *scene, const FaultScene *spec) {
    rig_scene_init(scene);
    Agent *tractor = &scene->agents[0];
    Agent *other = &scene->agents[1];
    Agent *trailer = &scene->agents[2];
    float hitch[2] = {-RIG_HITCH_OFFSET_M, 0.0f};
    set_trailer_pose_from_hitch(trailer, hitch, spec->articulation_rad);
    trailer->prev_cos_heading = cosf(spec->articulation_rad - spec->trailer_yaw_per_step_rad);
    trailer->prev_sin_heading = sinf(spec->articulation_rad - spec->trailer_yaw_per_step_rad);
    set_planar_velocity(tractor, spec->rig_speed_mps, tractor->sim_heading);
    set_planar_velocity(trailer, spec->rig_speed_mps, trailer->sim_heading);
    other->sim_x = spec->other_x_m;
    other->sim_y = spec->other_y_m;
    other->sim_heading = spec->other_heading_rad;
    other->cos_heading = cosf(spec->other_heading_rad);
    other->sin_heading = sinf(spec->other_heading_rad);
    set_planar_velocity(other, spec->other_speed_mps, spec->other_heading_rad);
}

// Who is at fault when a rig is in a collision: by closing speed at the struck trailer's face, else the car rule
static int test_collision_fault_scenes(void) {
    for (int scene_idx = 0; scene_idx < FAULT_SCENE_COUNT; scene_idx++) {
        const FaultScene *spec = &FAULT_SCENES[scene_idx];
        RigScene scene;
        build_fault_scene(&scene, spec);
        int tractor_hit = check_obb_collision(&scene.agents[0], &scene.agents[1]);
        int trailer_hit = check_obb_collision(&scene.agents[2], &scene.agents[1]);
        int body = tractor_hit ? FAULT_BODY_TRACTOR : FAULT_BODY_TRAILER;
        EXPECT_TRUE(tractor_hit || trailer_hit);
        EXPECT_EQ_INT(body, spec->expected_body);
        EXPECT_EQ_INT(is_collision_at_fault(&scene.env, body, 1), spec->expected_rig_at_fault);
        EXPECT_EQ_INT(is_collision_at_fault(&scene.env, 1, body), spec->expected_other_at_fault);
    }
    return 0;
}

static void move_agent_to(Agent *agent, float x, float y, float heading) {
    agent->sim_x = x;
    agent->sim_y = y;
    agent->sim_heading = heading;
    agent->cos_heading = cosf(heading);
    agent->sin_heading = sinf(heading);
    copy_pose_to_prev(agent);
}

// A car on the end of a rig's trailer: the rig's collision, through its trailer, and the car's partner is the tractor
static int test_trailer_collision_is_charged_to_the_tractor(void) {
    srand(79);
    Drive env = make_rig_env(2, 1.0f);
    int rig_idx = env.active_agent_indices[0];
    int other_idx = env.active_agent_indices[1];
    Agent *rig = &env.agents[rig_idx];
    Agent *other = &env.agents[other_idx];
    EXPECT_EQ_INT(rig->rig_role, RIG_ROLE_TRACTOR);
    EXPECT_EQ_INT(other->rig_role, RIG_ROLE_TRACTOR);
    Agent *rig_trailer = &env.agents[rig->rig_partner_idx];
    // in line with the trailer, centred on its rear end (far behind the rig's tractor); the other rig's own trailer
    // leaves the scene, so that it is a single car
    float back_m = 0.5f * rig_trailer->sim_length;
    move_agent_to(other, rig_trailer->sim_x - back_m * rig_trailer->cos_heading,
                  rig_trailer->sim_y - back_m * rig_trailer->sin_heading, rig_trailer->sim_heading);
    Agent *other_trailer = &env.agents[other->rig_partner_idx];
    invalidate_agent(other_trailer);
    other_trailer->rig_role = RIG_ROLE_NONE;
    other->rig_role = RIG_ROLE_NONE;

    EXPECT_EQ_INT(collision_check(&env, rig_idx), -1);
    EXPECT_EQ_INT(collision_check(&env, rig->rig_partner_idx), other_idx);
    EXPECT_EQ_INT(collision_check(&env, other_idx), rig->rig_partner_idx);
    compute_metrics(&env, rig_idx, 0);
    if (rig->metrics_array[OFFROAD_IDX] == 0.0f) { // offroad comes first; the spawn kept the trailer on the road
        EXPECT_NEAR(rig->metrics_array[COLLISION_IDX], 1.0f, 0.0f);
        EXPECT_NEAR(env.logs[0].trailer_collision_rate, 1.0f, 0.0f);
        EXPECT_EQ_INT(rig->first_collision_partner_idx, other_idx);
    }
    compute_metrics(&env, other_idx, 1);
    if (other->metrics_array[OFFROAD_IDX] == 0.0f) {
        EXPECT_NEAR(other->metrics_array[COLLISION_IDX], 1.0f, 0.0f);
        EXPECT_NEAR(env.logs[1].trailer_collision_rate, 0.0f, 0.0f);
        EXPECT_EQ_INT(other->first_collision_partner_idx, rig_idx);
    }
    EXPECT_TRUE(rig->metrics_array[OFFROAD_IDX] == 0.0f && other->metrics_array[OFFROAD_IDX] == 0.0f);
    free_allocated(&env);
    return 0;
}

// The trailer swung across the road: the rig is offroad when its trailer is, and the trailer's rate says why
static int test_trailer_offroad_is_charged_to_the_tractor(void) {
    srand(83);
    Drive env = make_rig_env(1, 1.0f);
    int rig_idx = env.active_agent_indices[0];
    Agent *rig = &env.agents[rig_idx];
    Agent *trailer = &env.agents[rig->rig_partner_idx];
    int trailer_offroad_seen = 0;
    for (int k = -6; k <= 6; k++) {
        float hitch[2];
        compute_hitch_point(rig, rig->cos_heading, rig->sin_heading, rig->sim_x, rig->sim_y, hitch);
        set_trailer_pose_from_hitch(trailer, hitch, rig->sim_heading + 0.2f * (float) k);
        copy_pose_to_prev(trailer);
        env.logs[0].trailer_offroad_rate = 0.0f;
        bool trailer_offroad = is_trailer_offroad(&env, rig->rig_partner_idx);
        compute_metrics(&env, rig_idx, 0);
        if (trailer_offroad) {
            trailer_offroad_seen = 1;
            EXPECT_NEAR(rig->metrics_array[OFFROAD_IDX], 1.0f, 0.0f);
        }
        if (rig->metrics_array[OFFROAD_IDX] == 0.0f) {
            EXPECT_FALSE(trailer_offroad);
        }
    }
    EXPECT_TRUE(trailer_offroad_seen);
    EXPECT_NEAR(env.logs[0].trailer_offroad_rate, 1.0f, 0.0f);
    free_allocated(&env);
    return 0;
}

static int test_failed_goal_regen_removes_the_trailer_too(void) {
    srand(73);
    Drive env = make_rig_env(1, 1.0f);
    Agent *tractor = &env.agents[env.active_agent_indices[0]];
    EXPECT_EQ_INT(tractor->rig_role, RIG_ROLE_TRACTOR);
    free(tractor->route);
    tractor->route = NULL;
    tractor->route_length = 0;
    tractor->goal_count = 1;
    tractor->list_goal_x[0] = tractor->sim_x;
    tractor->list_goal_y[0] = tractor->sim_y;
    tractor->list_goal_z[0] = tractor->sim_z;
    set_current_goal(tractor, 0);
    drive_set_neutral_actions(&env);
    c_step(&env);
    EXPECT_EQ_INT(tractor->removed, 1);
    EXPECT_EQ_INT(env.agents[tractor->rig_partner_idx].sim_valid, 0);
    free_allocated(&env);
    return 0;
}

// A tractor removed in a step (a cleared wreck is) takes its trailer off the road in the same step
static int test_removed_tractor_removes_the_trailer(void) {
    srand(89);
    Drive env = make_rig_env(1, 1.0f);
    Agent *tractor = &env.agents[env.active_agent_indices[0]];
    EXPECT_EQ_INT(tractor->rig_role, RIG_ROLE_TRACTOR);
    tractor->removed = 1;
    drive_set_neutral_actions(&env);
    c_step(&env);
    EXPECT_EQ_INT(env.agents[tractor->rig_partner_idx].sim_valid, 0);
    EXPECT_EQ_INT(collision_check(&env, tractor->rig_partner_idx), -1);
    free_allocated(&env);
    return 0;
}

int main(void) {
    int failures = 0;
    RUN_TEST(test_attached_trailer_is_aligned_behind_hitch);
    RUN_TEST(test_straight_driving_keeps_trailer_aligned);
    RUN_TEST(test_reverse_straight_keeps_trailer_aligned);
    RUN_TEST(test_steady_turn_converges_to_analytic_articulation);
    RUN_TEST(test_tight_turn_is_clamped_at_the_articulation_limit);
    RUN_TEST(test_invalid_tractor_invalidates_trailer);
    RUN_TEST(test_own_trailer_never_collides_but_others_hit_it);
    RUN_TEST(test_spawned_rigs_are_clear_of_other_agents);
    RUN_TEST(test_rig_hides_own_trailer_from_partner_obs);
    RUN_TEST(test_rig_trailer_follows_through_c_step);
    RUN_TEST(test_failed_rig_spawn_leaves_trailer_invalid);
    RUN_TEST(test_no_rigs_when_rig_weight_is_zero);
    RUN_TEST(test_static_list_holds_only_attached_trailers);
    RUN_TEST(test_ego_trailer_obs_after_the_limit_columns);
    RUN_TEST(test_single_body_ego_observes_zero_trailer_block);
    RUN_TEST(test_collision_fault_scenes);
    RUN_TEST(test_trailer_collision_is_charged_to_the_tractor);
    RUN_TEST(test_trailer_offroad_is_charged_to_the_tractor);
    RUN_TEST(test_failed_goal_regen_removes_the_trailer_too);
    RUN_TEST(test_removed_tractor_removes_the_trailer);
    return test_summary(failures);
}
