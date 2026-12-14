#ifndef SPC_SIM_ARTICULATED_H
#define SPC_SIM_ARTICULATED_H

// Articulated tractor-trailer rigs (ours, ported from OpenGigaflow's branch articulated-vehicle, commits ad5ab40 to
// 9a85196; sim/README.md "Vehicle types and articulated rigs"). Included by drive.h after update_agent_z.
//
// A rig is a policy tractor (an active agent) and a trailer in a static agent slot of its own
// (env->first_trailer_slot_idx + the tractor's slot). The trailer's axle never slips sideways, and the hitch is a point
// fixed on the tractor, hitch_offset_m behind its centre. The trailer is moved after its tractor in c_step
// (move_trailer); unattached trailer slots stay out of the static agent list (list_attached_trailers), so the per-agent
// scans skip them.

// to-heading minus from-heading, wrapped to (-pi, pi]
static float heading_difference_rad(float from_cos, float from_sin, float to_cos, float to_sin) {
    return atan2f(to_sin * from_cos - to_cos * from_sin, to_cos * from_cos + to_sin * from_sin);
}

// A tractor that leaves the episode takes its trailer with it
static void invalidate_rig_trailer(Drive *env, const Agent *tractor) {
    if (tractor->rig_role != RIG_ROLE_TRACTOR) {
        return;
    }
    invalidate_agent(&env->agents[tractor->rig_partner_idx]);
}

static void compute_hitch_point(const Agent *tractor, float cos_heading, float sin_heading, float x, float y,
                                float *out) {
    out[0] = x - tractor->hitch_offset_m * cos_heading;
    out[1] = y - tractor->hitch_offset_m * sin_heading;
}

static void set_trailer_pose_from_hitch(Agent *trailer, const float *hitch, float trailer_heading) {
    trailer->sim_heading = normalize_heading(trailer_heading);
    trailer->cos_heading = cosf(trailer->sim_heading);
    trailer->sin_heading = sinf(trailer->sim_heading);
    trailer->sim_x = hitch[0] - trailer->hitch_to_center_m * trailer->cos_heading;
    trailer->sim_y = hitch[1] - trailer->hitch_to_center_m * trailer->sin_heading;
}

// The trailer straight behind its tractor
static void place_trailer_aligned(const Agent *tractor, Agent *trailer) {
    float hitch[2];
    compute_hitch_point(tractor, tractor->cos_heading, tractor->sin_heading, tractor->sim_x, tractor->sim_y, hitch);
    set_trailer_pose_from_hitch(trailer, hitch, tractor->sim_heading);
    trailer->sim_z = tractor->sim_z;
}

static int trailer_substep_count(float dt, float hitch_travel_m) {
    int count_by_time = (int) ceilf(dt / TRAILER_SUBSTEP_MAX_SECONDS);
    int count_by_distance = (int) ceilf(hitch_travel_m / TRAILER_SUBSTEP_MAX_DISTANCE_M);
    int count = count_by_time > count_by_distance ? count_by_time : count_by_distance;
    return count > TRAILER_MAX_SUBSTEPS ? TRAILER_MAX_SUBSTEPS : count;
}

// Follows the tractor's motion from its prev pose to its current one, in substeps along the straight line of the hitch;
// changes only the trailer. A tractor that is no longer valid takes the trailer off the road
static void move_trailer(Drive *env, int tractor_idx) {
    Agent *tractor = &env->agents[tractor_idx];
    Agent *trailer = &env->agents[tractor->rig_partner_idx];
    copy_pose_to_prev(trailer);
    trailer->articulation_clamped = 0;
    if (tractor->sim_valid != 1 || tractor->removed) {
        invalidate_agent(trailer);
        return;
    }

    float hitch_start[2], hitch_end[2];
    compute_hitch_point(tractor, tractor->prev_cos_heading, tractor->prev_sin_heading, tractor->prev_x,
                        tractor->prev_y, hitch_start);
    compute_hitch_point(tractor, tractor->cos_heading, tractor->sin_heading, tractor->sim_x, tractor->sim_y, hitch_end);
    float tractor_heading_start = atan2f(tractor->prev_sin_heading, tractor->prev_cos_heading);
    float tractor_heading_delta = normalize_heading(tractor->sim_heading - tractor_heading_start);

    float axle_x = trailer->sim_x - (trailer->hitch_to_axle_m - trailer->hitch_to_center_m) * trailer->cos_heading;
    float axle_y = trailer->sim_y - (trailer->hitch_to_axle_m - trailer->hitch_to_center_m) * trailer->sin_heading;
    float trailer_heading = trailer->sim_heading;
    float hitch_travel_m = compute_euclidean_distance(hitch_start[0], hitch_start[1], hitch_end[0], hitch_end[1]);
    int substep_count = trailer_substep_count(env->dt, hitch_travel_m);
    for (int substep = 1; substep <= substep_count; substep++) {
        float fraction = (float) substep / (float) substep_count;
        float hitch_x = hitch_start[0] + fraction * (hitch_end[0] - hitch_start[0]);
        float hitch_y = hitch_start[1] + fraction * (hitch_end[1] - hitch_start[1]);
        // projecting the axle onto the moved hitch is the first-order no-slip update, forwards and in reverse
        trailer_heading = atan2f(hitch_y - axle_y, hitch_x - axle_x);
        float tractor_heading = tractor_heading_start + fraction * tractor_heading_delta;
        float articulation_rad = normalize_heading(trailer_heading - tractor_heading);
        if (fabsf(articulation_rad) > env->max_articulation_angle_rad) {
            trailer_heading = tractor_heading + copysignf(env->max_articulation_angle_rad, articulation_rad);
            trailer->articulation_clamped = 1;
        }
        axle_x = hitch_x - trailer->hitch_to_axle_m * cosf(trailer_heading);
        axle_y = hitch_y - trailer->hitch_to_axle_m * sinf(trailer_heading);
    }

    set_trailer_pose_from_hitch(trailer, hitch_end, trailer_heading);
    trailer->sim_z = tractor->sim_z;
    trailer->sim_vx = (trailer->sim_x - trailer->prev_x) / env->dt;
    trailer->sim_vy = (trailer->sim_y - trailer->prev_y) / env->dt;
    update_agent_speed(trailer);
}

// Attaches the trailer of `trailer_template` (its size and hitch geometry) to a tractor that has just spawned
static void attach_trailer(Drive *env, int tractor_idx, const Agent *trailer_template) {
    Agent *tractor = &env->agents[tractor_idx];
    int trailer_idx = env->first_trailer_slot_idx + tractor_idx;
    Agent *trailer = &env->agents[trailer_idx];
    trailer->sim_length = trailer_template->sim_length;
    trailer->sim_width = trailer_template->sim_width;
    trailer->sim_height = trailer_template->sim_height;
    trailer->hitch_to_axle_m = trailer_template->hitch_to_axle_m;
    trailer->hitch_to_center_m = trailer_template->hitch_to_center_m;
    trailer->vehicle_type_idx = tractor->vehicle_type_idx;
    update_agent_radius(trailer);
    place_trailer_aligned(tractor, trailer);
    copy_pose_to_prev(trailer);
    clear_agent_motion(trailer);
    trailer->seconds_stopped = 0.0f;
    trailer->sim_valid = 1;
    trailer->removed = 0;
    trailer->stopped = 0;
    trailer->articulation_clamped = 0;
    trailer->current_lane_idx = -1;
    trailer->rig_role = RIG_ROLE_TRAILER;
    trailer->rig_partner_idx = tractor_idx;
    tractor->rig_role = RIG_ROLE_TRACTOR;
    tractor->rig_partner_idx = trailer_idx;
}

// Detaches every trailer slot before a reset respawns the tractors
static void detach_all_trailers(Drive *env) {
    for (int k = 0; k < env->trailer_slots; k++) {
        Agent *trailer = &env->agents[env->first_trailer_slot_idx + k];
        invalidate_agent(trailer);
        trailer->rig_role = RIG_ROLE_NONE;
        env->agents[k].rig_role = RIG_ROLE_NONE;
    }
}

// The static agent list: the co-simulation's partner slots, the pedestrians, then the attached trailers in slot order.
// Rebuilt after every (re)spawn of the tractors, the only points where trailers attach
static void list_attached_trailers(Drive *env) {
    int listed_count = env->cosim_partner_slots + env->scripted_pedestrian_slots;
    for (int k = 0; k < env->trailer_slots; k++) {
        int trailer_idx = env->first_trailer_slot_idx + k;
        if (env->agents[trailer_idx].rig_role != RIG_ROLE_TRAILER) {
            continue;
        }
        env->static_agent_indices[listed_count++] = trailer_idx;
    }
    env->static_agent_count = listed_count;
    env->num_agents = env->active_agent_count + listed_count;
}

#endif
