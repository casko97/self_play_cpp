#include "constants.h"

#include <math.h>
#include <stdlib.h>

static inline int is_road_lane(int type) {
    return (type >= 0 && type <= 9);
}

static inline int is_drivable_road_lane(int type) {
    return (type == LANE_FREEWAY || type == LANE_SURFACE_STREET);
}

static inline int is_road_edge(int type) {
    return (type >= 20 && type <= 29);
}

static inline int is_road_grid_candidate(int type) {
    return is_road_lane(type) || is_road_edge(type);
}

// A vehicle type's [min, max]; a degenerate range draws nothing (sample_range)
typedef struct {
    float min_val;
    float max_val;
} VehicleRange;

// A row of the vehicle type table (ours, after OpenGigaflow's branch articulated-vehicle; sim/README.md "Vehicle types
// and articulated rigs"). Sizes are drawn within the ranges at spawn. The nominal limits are magnitudes: the braking,
// steering angle, lateral and accel limits scale the agent's drawn ones by nominal / generic's nominal (the type factor);
// the steering rate and the jerks are nominal x X(env.control_limit_scale_spread)
typedef struct {
    const char *name; // the env key is vehicle_weight_<name>
    int articulated;  // 1: a tractor pulling a trailer (length_m is the tractor's)
    VehicleRange length_m;
    VehicleRange width_m; // the trailer's too
    VehicleRange height_m;
    VehicleRange trailer_length_m;
    VehicleRange hitch_offset_m;          // tractor centre to the hitch, backwards
    VehicleRange trailer_hitch_to_axle_m; // hitch to the trailer's axle
    float max_accel_mps2;
    float max_brake_mps2;
    float max_lat_accel_mps2;
    float max_steering_angle_rad;
    float max_steering_rate_radps;
    float max_jerk_accel_mps3;
    float max_jerk_brake_mps3;
    float max_jerk_lat_mps3;
    // Ours (not the branch's), a ceiling on what the draws give, INFINITY for none: the accel cap's top (the nominal one
    // times C_acc reaches 3 x nominal), and the braking limit's (the type factor times env.brake_limit_random_max_mps2).
    // 1.5 x nominal for every type but generic; braking 7 m/s^2 for truck and bus, 6.5 for the tractor-trailer
    float accel_cap_top_mps2;
    float brake_top_mps2;
} VehicleType;

// The branch's opengigaflow.yaml values. Generic is the reference's car, row for row the constants it uses
static const VehicleType VEHICLE_TYPES[NUM_VEHICLE_TYPES] = {
    [VEHICLE_TYPE_GENERIC] = {"generic", 0, {TRAIN_SPAWN_LENGTH_MIN_M, TRAIN_SPAWN_LENGTH_MAX_M},
                              {TRAIN_SPAWN_WIDTH_MIN_M, TRAIN_SPAWN_WIDTH_MAX_M}, {SPAWN_HEIGHT_M, SPAWN_HEIGHT_M},
                              {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, 2.5f, 5.0f, 4.0f, MAX_STEERING_ANGLE_RAD,
                              MAX_STEERING_RATE_RADPS, 4.0f, 15.0f, 4.0f, INFINITY, INFINITY},
    [VEHICLE_TYPE_CAR] = {"car", 0, {3.8f, 4.9f}, {1.7f, 1.9f}, {1.4f, 1.6f}, {0.0f, 0.0f}, {0.0f, 0.0f},
                          {0.0f, 0.0f}, 2.5f, 5.0f, 4.0f, 0.55f, 0.6f, 4.0f, 15.0f, 4.0f, 3.75f, INFINITY},
    [VEHICLE_TYPE_VAN] = {"van", 0, {4.8f, 5.5f}, {1.9f, 2.1f}, {1.9f, 2.4f}, {0.0f, 0.0f}, {0.0f, 0.0f},
                          {0.0f, 0.0f}, 2.0f, 4.5f, 3.5f, 0.5f, 0.5f, 3.5f, 12.0f, 3.5f, 3.0f, INFINITY},
    [VEHICLE_TYPE_TRUCK] = {"truck", 0, {7.0f, 10.0f}, {2.4f, 2.55f}, {3.0f, 3.6f}, {0.0f, 0.0f}, {0.0f, 0.0f},
                            {0.0f, 0.0f}, 1.2f, 4.0f, 2.0f, 0.55f, 0.4f, 2.5f, 8.0f, 2.5f, 1.8f, 7.0f},
    [VEHICLE_TYPE_BUS] = {"bus", 0, {10.0f, 12.5f}, {2.5f, 2.55f}, {3.0f, 3.3f}, {0.0f, 0.0f}, {0.0f, 0.0f},
                          {0.0f, 0.0f}, 1.2f, 4.0f, 2.0f, 0.6f, 0.4f, 2.5f, 8.0f, 2.0f, 1.8f, 7.0f},
    [VEHICLE_TYPE_TRACTOR_TRAILER] = {"tractor_trailer", 1, {6.0f, 7.0f}, {2.4f, 2.6f}, {3.5f, 4.0f}, {10.0f, 13.6f},
                                      {1.5f, 2.5f}, {7.0f, 8.5f}, 0.8f, 3.5f, 1.5f, 0.55f, 0.3f, 2.0f, 8.0f, 2.0f, 1.2f, 6.5f},
};

struct Agent {
    int id;
    int type;

    int trajectory_size;
    float *log_trajectory_x;
    float *log_trajectory_y;
    float *log_trajectory_z;
    float *log_heading;
    float *log_velocity_x;
    float *log_velocity_y;
    float *log_length;
    float *log_width;
    float *log_height;
    int *log_valid;

    float sim_x;       // Bounding box center x
    float sim_y;       // Bounding box center y
    float sim_z;       // Bounding box center z
    float sim_heading; // Bounding box heading
    float cos_heading;
    float sin_heading;
    float sim_vx;           // Bounding box velocity x
    float sim_vy;           // Bounding box velocity y
    float sim_speed;        // Bounding box center speed magnitude
    float sim_speed_signed; // Bounding box center signed longitudinal speed
    float sim_length;       // Bounding box length
    float sim_width;        // Bounding box width
    float sim_height;       // Bounding box height
    float radius;           // Circumradius (smallest enclosing circle) -> 0.5*sqrt(L^2+W^2)
    float prev_x;
    float prev_y;
    float prev_cos_heading;
    float prev_sin_heading;
    int sim_valid;

    int route_length;
    int *route;
    int current_route_idx; // Tracks progress through route array

    float metrics_array[NUM_METRICS];
    int current_lane_idx;
    int active_agent;
    int mark_as_expert;
    int controller;
    float cumulative_displacement;
    int displacement_sample_count;
    float distance_since_spawn;
    float seconds_stopped;
    float lane_curvature;         // 1/m at the closest segment of current lane, positive = left turn
    float lane_heading_error_rad; // agent heading minus lane heading, positive = agent points left of lane
    int comfort_violation_last_window_idx;

    float list_goal_x[MAX_GOALS];
    float list_goal_y[MAX_GOALS];
    float list_goal_z[MAX_GOALS];
    int list_goal_lane[MAX_GOALS]; // lane idx of each goal (for GPS lookup); -1 if none
    float current_goal_x;          // alias = list_goal_x[current_goal_idx]
    float current_goal_y;          // alias = list_goal_y[current_goal_idx]
    float current_goal_z;          // alias = list_goal_z[current_goal_idx]
    int current_goal_idx;          // index of next goal to reach (0..N-1)
    int goal_count;                // number of active goals (<= num_goals)
    float gt_goal_x;               // Last valid ground-truth goal position x
    float gt_goal_y;               // Last valid ground-truth goal position y
    float gt_goal_z;               // Last valid ground-truth goal position z

    int stopped;                     // 0/1 -> freeze if set
    int removed;                     // 0/1 -> remove from sim if set
    int first_collision_partner_idx; // agent index of the first collision partner this episode, -1 if none
    int stop_sign_target_idx;        // traffic element being approached, -1 if none
    int stop_sign_stop_completed;    // 0/1 -> stood still inside the target's trigger box
    int stop_sign_last_failed_idx;   // element run without stopping, not re-targeted until 20 m away
    int stop_sign_standstill_idx;    // element whose trigger box the agent last stood still in, -1 if none
    int red_light_latched_idx;       // light whose line the footprint has sat on since the violation, -1 if none

    float accel_long;
    float accel_lat;
    float jerk_long;
    float jerk_lat;
    float steering_angle;
    float wheelbase;

    float reward_coefs[NUM_REWARD_COEFS];
    // strongest braking, m/s^2 > 0, drawn with the coefficients (draw_brake_limit); read only while
    // env->brake_limit_random_max_mps2 > 0, every other agent brakes at -ACCEL_LONG_LIMIT[0]
    float brake_limit_mps2;
    // the car's options (ours; sim/README.md "The car's options"), drawn after it (draw_car); each is read only while
    // its env key is set
    float steer_limit_rad;     // largest steering angle, told
    float lateral_limit_mps2;  // largest lateral acceleration, told
    float rear_axle_ratio;     // the rear axle's distance behind the box centre / the length, hidden as all below
    float understeer_s2pm2;    // k: the car turns by tan(steering angle) / (wheelbase (1 + k v^2))
    float steer_lag_s;         // time constant from the commanded steering angle to wheel_angle_rad
    float accel_lag_s;         // time constant from accel_long to real_accel_long_mps2
    float steer_offset_rad;    // the wheels stand this far off wheel_angle_rad for steer_offset_steps more steps
    int steer_offset_steps;
    float wheel_angle_rad;     // the steering angle behind the lag
    // what the car really does at the end of the step; steering_angle, accel_long and accel_lat stay the commands
    float real_yaw_rate_radps;
    float real_accel_long_mps2;
    // Vehicle types (ours; sim/README.md "Vehicle types and articulated rigs"). The type is drawn at spawn, the limits
    // below with the coefficients (apply_vehicle_type_limits); they are read only while env->vehicle_limits_active, and
    // brake_limit_mps2, steer_limit_rad and lateral_limit_mps2 then hold the type's scaled ones too
    int vehicle_type_idx;          // VEHICLE_TYPE_*; zero-initialized agents are generic
    float accel_cap_top_mps2;      // its top, the type's (INFINITY for generic: the cap is nominal x C_acc)
    float accel_nominal_mps2;      // the positive acceleration cap before C_acc (the reference's ACCEL_LONG_LIMIT[1])
    float steer_rate_limit_radps;  // largest change of the steering angle per second
    float jerk_accel_mps3;         // what a throttle action of 1 asks for
    float jerk_brake_mps3;         // what a braking action of -1 asks for, a magnitude
    float jerk_lat_mps3;           // what a lateral action of 1 asks for without env.swerve_jerk_mps3
    // Articulated rigs (articulated.h)
    int rig_role;             // RIG_ROLE_*; zero-initialized agents are single bodies
    int rig_partner_idx;      // a tractor's trailer slot, a trailer's tractor; unused for RIG_ROLE_NONE
    float hitch_offset_m;     // tractor: centre to hitch, backwards along its heading
    float hitch_to_axle_m;    // trailer: hitch to axle
    float hitch_to_center_m;  // trailer: hitch to box centre
    int articulation_clamped; // trailer: 1 if the last step hit the articulation limit

    int phantom_braking_counter;     // >0 means currently phantom braking
    int partner_blindness_counter;   // steps left in the current blind interval, 0 = sees partners normally
    unsigned char is_blind_partner;  // episode-level flag: agent may restrict partner visibility
    unsigned char is_phantom_braker; // episode-level flag: agent may phantom-brake
    short wreck_wait_steps;          // steps of waiting left until this wreck is cleared, or WRECK_* (clear_waited_wrecks)

    float lane_width_m; // width of the current lane at the agent (set_lane_association); 0 without a lane
    // CaRL reward mode: the ride to the current goal, from the last goal reached or the episode's start
    // (reset_carl_ride); unused in GigaFlow mode
    float ride_distance_m;                          // distance driven
    float ride_violation_m[CARL_STATE_PENALTIES];   // distance driven in each state penalty, weighted by severity
    int ride_comfort_parts;                         // bit k: comfort part k (CARL_COMFORT_PARTS) violated

    // The red-light rule by lane (sim/fast_step.h; not in the reference): the red lights it keeps for the agent. Only
    // valid while red_light_latched_idx is SIM_RED_LIGHT_LATCH_LINES (sim/sim_api.h).
    short red_light_lines[RED_LIGHT_LINE_CAPACITY]; // -(index + 1) undecided, index + 1 cleared, 0 a free entry
    short red_light_lanes[RED_LIGHT_LINE_CAPACITY]; // the lane the agent was on when that light's line came under it, or -1
    unsigned int red_light_passed;                  // bit k: the agent's centre passed entry k's line on red
};

struct ScriptedPedestrian {
    int agent_idx;        // slot in Drive.agents
    int target_agent_idx; // car it appeared for, -1 while idle
    int state;            // PEDESTRIAN_STATE_*
    int mode;             // PEDESTRIAN_MODE_*, drawn when it goes idle
    float timer_s;        // cooldown left while idle, standstill left before the leg, standing time left after it
    float dir_x;          // unit walking (and facing) direction
    float dir_y;
    float path_m; // length of the leg, 0 for a stander
    float remaining_m;
    float speed_mps; // walking speed once the ramp is over
    float ramp_s;    // seconds from setting off to speed_mps
    float current_speed_mps;
    float stand_s;     // standing time after the leg
    float climb_per_m; // z change per metre walked: legs that run along a sloped road
};

// Lane point with the road edge distance on both sides
typedef struct {
    float x;
    float y;
    float z;
    float right_x; // unit vector to the right of the lane heading
    float right_y;
    float right_kerb_m;
    float left_kerb_m;
    int lane_idx;
    float lane_s_m;
} KerbSite;

typedef struct {
    float mid_x_m;
    float mid_y_m;
    float mid_z_m;
    float half_length_m;
    float direction_x;
    float direction_y;
    float width_m;
    int observed;
} RoadObservationSegment;

struct RoadMapElement {
    int type;

    int segment_size;
    float *x;
    float *y;
    float *z;
    float *headings;                              // Pre-computed heading for each segment
    RoadObservationSegment *observation_segments; // Immutable; owned with the shared road geometry.

    // Lane specific info
    int num_entries;
    int *entry_lanes;
    int num_exits;
    int *exit_lanes;
    float speed_limit;
    float length;
    float *cum_lengths;
    float *widths;      // per-point lane width, meters
    int speed_zone_idx; // lanes sharing one posted limit; -1 = none (junction lane or map without zones)
    float max_segment_half_length_m;
};

struct TrafficControlElement {
    int type;

    int state_size;
    int *states;
    float stop_line[6]; // Two 3D endpoints: [x1,y1,z1, x2,y2,z2]
    float heading;
    int num_controlled_lanes;
    int *controlled_lanes;
    int junction_id; // -1: light belongs to no junction
};

struct LaneGraph {
    int n_lanes;
    int *lane_ids;
    float *distances;       // [goal * n_lanes + from]: row = goal lane, so an ego's lane obs read one contiguous row
    int *lane_to_graph_idx; // road-element idx -> graph idx (-1 if lane absent from graph), sized num_road_elements
};

void free_agent(struct Agent *agent) {
    free(agent->log_trajectory_x);
    free(agent->log_trajectory_y);
    free(agent->log_trajectory_z);
    free(agent->log_heading);
    free(agent->log_velocity_x);
    free(agent->log_velocity_y);
    free(agent->log_length);
    free(agent->log_width);
    free(agent->log_height);
    free(agent->log_valid);
    free(agent->route);
}

void free_road_element(struct RoadMapElement *element) {
    free(element->x);
    free(element->y);
    free(element->z);
    free(element->headings);
    free(element->observation_segments);
    free(element->entry_lanes);
    free(element->exit_lanes);
    free(element->cum_lengths);
    free(element->widths);
}

void free_traffic_element(struct TrafficControlElement *element) {
    free(element->states);
    free(element->controlled_lanes);
}

void free_lane_graph(struct LaneGraph *graph) {
    free(graph->lane_ids);
    free(graph->distances);
    free(graph->lane_to_graph_idx);
}
