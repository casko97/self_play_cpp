#include "include/drive_fixture.h"
#include "include/test.h"

// Wrecks that are cleared once someone waits for them (ours, env.wreck_clear_share; sim/README.md "Wrecks that are
// cleared"). Agent 0 waits, agent 1 is the wreck, 8 m ahead of it in its lane.
static Drive make_wreck_env(float share) {
    Drive env = drive_test_env_config(drive_carla_map(), SIMULATION_MODE_GIGAFLOW, 2, 0);
    env.dt = 0.3f;
    env.scenario_length = 1200;
    env.wreck_clear_share = share;
    env.collision_behavior = INFRACTION_BEHAVIOR_STOP;
    allocate(&env);
    c_reset(&env);
    Agent *waiter = &env.agents[env.active_agent_indices[0]];
    Agent *wreck = &env.agents[env.active_agent_indices[1]];
    waiter->sim_length = wreck->sim_length = 4.5f;
    waiter->sim_width = wreck->sim_width = 2.0f;
    update_agent_radius(waiter);
    update_agent_radius(wreck);
    clear_agent_motion(waiter);
    wreck->stopped = 1;
    return env;
}

static Agent *waiter_of(Drive *env) {
    return &env->agents[env->active_agent_indices[0]];
}

static Agent *wreck_of(Drive *env) {
    return &env->agents[env->active_agent_indices[1]];
}

static void put_wreck_ahead(Drive *env, float ahead_m, float left_m) {
    Agent *waiter = waiter_of(env);
    Agent *wreck = wreck_of(env);
    wreck->sim_x = waiter->sim_x + ahead_m * waiter->cos_heading - left_m * waiter->sin_heading;
    wreck->sim_y = waiter->sim_y + ahead_m * waiter->sin_heading + left_m * waiter->cos_heading;
    wreck->sim_z = waiter->sim_z;
    copy_pose_to_prev(wreck);
}

// A new wreck at the same place; the steps of waiting until it is cleared, or max_steps + 1 when it stays
static int steps_until_cleared(Drive *env, int max_steps) {
    Agent *wreck = wreck_of(env);
    wreck->removed = 0;
    wreck->wreck_wait_steps = WRECK_WAIT_NOT_DRAWN;
    for (int step = 1; step <= max_steps; step++) {
        clear_waited_wrecks(env);
        if (wreck->removed) {
            return step;
        }
    }
    return max_steps + 1;
}

// Off (the reference), and wherever nobody trains: nothing is drawn, no wreck leaves
static int test_wrecks_stay_without_the_setting_and_outside_of_training(void) {
    srand(41);
    for (int variant = 0; variant < 4; variant++) {
        Drive env = make_wreck_env(variant == 0 ? 0.0f : 1.0f);
        put_wreck_ahead(&env, 8.0f, 0.0f);
        const int simulation_mode = env.simulation_mode;
        env.eval_mode = variant == 1;
        env.cosim_eval_semantics = variant == 2;
        env.simulation_mode = variant == 3 ? SIMULATION_MODE_REPLAY : simulation_mode;
        const Rng before = env.rng_state;
        EXPECT_EQ_INT(steps_until_cleared(&env, 500), 501);
        EXPECT_TRUE(memcmp(&before, &env.rng_state, sizeof before) == 0);
        EXPECT_EQ_INT(wreck_of(&env)->wreck_wait_steps, WRECK_WAIT_NOT_DRAWN);
        env.simulation_mode = simulation_mode;
        free_allocated(&env);
    }
    return 0;
}

// With a share of 1 every wreck leaves after U(3, 20) s of waiting: 10 to 67 steps of 0.3 s
static int test_waiting_clears_a_wreck_after_3_to_20_s(void) {
    srand(42);
    Drive env = make_wreck_env(1.0f);
    put_wreck_ahead(&env, 8.0f, 0.0f);
    int fewest = 1 << 20, most = 0;
    double sum = 0.0;
    for (int draw = 0; draw < 2000; draw++) {
        const int steps = steps_until_cleared(&env, 100);
        fewest = steps < fewest ? steps : fewest;
        most = steps > most ? steps : most;
        sum += steps;
    }
    EXPECT_TRUE(fewest == 10 || fewest == 11); // 3 s, rounded up
    EXPECT_TRUE(most == 66 || most == 67);     // 20 s
    EXPECT_NEAR((float) (sum / 2000.0 * env.dt), 11.65f, 0.4f); // the mean of U(3, 20), and half a step for the rounding
    free_allocated(&env);
    return 0;
}

// Three in four leave with a share of 0.75; the others are there after 5 minutes of waiting
static int test_the_share_decides_which_wrecks_leave(void) {
    srand(43);
    Drive env = make_wreck_env(0.75f);
    put_wreck_ahead(&env, 8.0f, 0.0f);
    int cleared = 0;
    for (int draw = 0; draw < 4000; draw++) {
        const int steps = steps_until_cleared(&env, 1000);
        EXPECT_TRUE(steps <= 67 || steps == 1001);
        cleared += steps <= 67;
        EXPECT_TRUE(steps <= 67 || wreck_of(&env)->wreck_wait_steps == WRECK_STAYS);
    }
    EXPECT_TRUE(cleared > 4000 * 72 / 100 && cleared < 4000 * 78 / 100);
    free_allocated(&env);
    return 0;
}

// The time runs only while a live agent stands or creeps with the wreck ahead of it, within 10 m, and it adds up
static int test_only_waiting_counts(void) {
    srand(44);
    Drive env = make_wreck_env(1.0f);
    Agent *waiter = waiter_of(&env);
    Agent *wreck = wreck_of(&env);
    put_wreck_ahead(&env, 8.0f, 0.0f);
    clear_waited_wrecks(&env);
    const int left = wreck->wreck_wait_steps; // the first step drew the time and counted once
    EXPECT_TRUE(left >= 9 && left <= 66);
    const struct {
        float ahead_m, left_m, speed_mps;
        int waiter_stopped, waiter_removed, counts;
    } cases[] = {
        {8.0f, 0.0f, 0.0f, 0, 0, 1},  // stands behind it
        {8.0f, 0.0f, 0.9f, 0, 0, 1},  // creeps
        {8.0f, 0.0f, 1.1f, 0, 0, 0},  // drives
        {9.9f, 0.0f, 0.0f, 0, 0, 1},  // just near enough
        {10.1f, 0.0f, 0.0f, 0, 0, 0}, // too far
        {-8.0f, 0.0f, 0.0f, 0, 0, 0}, // behind the agent
        {6.0f, 6.0f, 0.0f, 0, 0, 1},  // around a corner
        {8.0f, 8.0f, 0.0f, 0, 0, 0},  // 11.3 m away
        {8.0f, 0.0f, 0.0f, 1, 0, 0},  // another wreck waits for nothing
        {8.0f, 0.0f, 0.0f, 0, 1, 0},  // an agent that is gone
    };
    for (int k = 0; k < (int) (sizeof cases / sizeof cases[0]); k++) {
        put_wreck_ahead(&env, cases[k].ahead_m, cases[k].left_m);
        waiter->sim_speed = cases[k].speed_mps;
        waiter->stopped = cases[k].waiter_stopped;
        waiter->removed = cases[k].waiter_removed;
        wreck->wreck_wait_steps = 30;
        clear_waited_wrecks(&env);
        EXPECT_EQ_INT(wreck->wreck_wait_steps, cases[k].counts ? 29 : 30);
    }
    waiter->stopped = waiter->removed = 0;
    waiter->sim_speed = 0.0f;
    // another height (a bridge over it) is another road
    put_wreck_ahead(&env, 8.0f, 0.0f);
    wreck->sim_z = waiter->sim_z + 2.0f * Z_BUFFER;
    wreck->wreck_wait_steps = 30;
    clear_waited_wrecks(&env);
    EXPECT_EQ_INT(wreck->wreck_wait_steps, 30);
    free_allocated(&env);
    return 0;
}

// Through c_step: the wreck stands until the waiting is over, then it is off the map in the same step, its agent stays
// out of the episode (mask 0, terminal), and the next episode starts with neither
static int test_c_step_takes_a_cleared_wreck_off_the_road(void) {
    srand(45);
    Drive env = make_wreck_env(1.0f);
    put_wreck_ahead(&env, 8.0f, 0.0f);
    Agent *waiter = waiter_of(&env);
    Agent *wreck = wreck_of(&env);
    int steps = 0;
    while (!wreck->removed && steps < 100) {
        EXPECT_TRUE(wreck->sim_valid == 1 && wreck->sim_x != INVALID_POSITION);
        drive_set_neutral_actions(&env);
        c_step(&env);
        steps++;
        EXPECT_EQ_INT(env.masks[1], 0);
        EXPECT_EQ_INT(env.terminals[1], 1);
        EXPECT_EQ_INT(waiter->stopped, 0);
    }
    EXPECT_TRUE(steps >= 10 && steps <= 67);
    EXPECT_EQ_INT(wreck->sim_valid, 0);
    EXPECT_NEAR(wreck->sim_x, INVALID_POSITION, 1e-3f);
    EXPECT_EQ_INT(wreck->stopped, 1);
    EXPECT_EQ_INT(collision_check(&env, env.active_agent_indices[0]), -1);
    wreck->wreck_wait_steps = 17; // one that still waits for its time must not outlive the episode either
    env.timestep = 5;             // c_reset's shortcut for the first step of an episode is not meant here
    c_reset(&env);
    EXPECT_EQ_INT(wreck->wreck_wait_steps, WRECK_WAIT_NOT_DRAWN);
    EXPECT_EQ_INT(wreck->stopped + wreck->removed, 0);
    free_allocated(&env);
    return 0;
}

int main(void) {
    int failures = 0;
    RUN_TEST(test_wrecks_stay_without_the_setting_and_outside_of_training);
    RUN_TEST(test_waiting_clears_a_wreck_after_3_to_20_s);
    RUN_TEST(test_the_share_decides_which_wrecks_leave);
    RUN_TEST(test_only_waiting_counts);
    RUN_TEST(test_c_step_takes_a_cleared_wreck_off_the_road);
    return test_summary(failures);
}
