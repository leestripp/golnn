#ifndef SIMULATION_CONFIG_H
#define SIMULATION_CONFIG_H

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>

#include "BrainCatalog.h"
#include "Agent.h"
#include "VoxelWorld.h"
#include "ResponseMutation.h"
#include "VisualMotion.h"

enum class FoodRegrowthMode
{
	FIXED,
	ADAPTIVE
};

// Plain simulation settings. A default-constructed config preserves the
// original non-repeating world behavior; pass an explicit seed for replay.
struct SimulationConfig
{
	std::uint32_t seed = std::random_device{}();
	VoxelSettings voxels;
	std::size_t plant_warmup_ticks = 0;
	Agent::BirthMode feeder_birth = Agent::BirthMode::SURPLUS;
	Agent::BirthMode predator_birth = Agent::BirthMode::SURPLUS;
	// Zero preserves unrestricted intake for historical comparisons.
	float intake_capacity = 0;
	float predator_hit_gain = 5.0f;
	ResponseMutation response_mutation = ResponseMutation::BASELINE;
	std::size_t max_agents = 0; // Zero selects the startup memory guard. Positive values can lower it.
	std::size_t max_food = 0; // Automatic food memory budget unless a smaller limit is requested.
	float predator_spawn_probability = 0.1f;
	std::size_t food_spawn_interval_ticks = 300;
	std::size_t food_spawn_amount = 5;
	// 0 selects the machine's hardware concurrency; 1 is the serial fallback.
	std::size_t worker_count = 0;

	// World units. Both species use the same visual range for other species.
	float opponent_vision_radius = 15.0f;
	float food_vision_radius = 25.0f;
	float scent_radius = 12.0f;
	float hearing_radius = 20.0f;
	float observation_radius = 10.0f;
	float observation_strength = 0.1f;
	// Swap cue profiles after this many complete ticks. Zero keeps them fixed.
	std::size_t reverse_profiles_after = 0;

	// Balanced batches assign real catalog tiers independently within each species.
	bool mixed_brains = false;
	BrainTier brain_tier = BrainTier::SMALL;
	// Historical teacher settings. No runtime switch can enable supervision.
// 	bool teachers_enabled = true;
	VisualMotionMode visual_motion = VisualMotionMode::OFF;
	bool incremental_opponent = false, bite_alerts = false;
	std::size_t feeder_window = 60, predator_window = 60;
	VisualMotionMode opponent_motion = VisualMotionMode::OFF;
// 	std::size_t state_teacher_ticks = 300;
// 	std::size_t state_autonomy_ramp_ticks = 2000;
	float state_exploration_rate = 0.05f;
	// Generic outcome learning: autonomous state actions and sampled predator
	// movement receive the subsequent energy delta as REINFORCE reward. No
	// food/social labels are used; no-learning controls retain exploration.
	bool energy_reward_learning = true;
	bool sample_frozen_policy = false; // Matched stochastic control without reward gradients.
	// Normalized policy eligibility traces. Zero restores one-tick credit.
	float energy_trace_decay = 0.9f;
	float energy_reward_learning_rate = 0.25f;
	// Predator translation and identity-anchored quaternion residuals explore
	// independently; no pursuit/meat teacher target is used. Feeder teacher
	// targets use the same identity-anchored rotation representation.
	float movement_policy_translation_stddev = 0.1f;
	float movement_policy_rotation_stddev = 0.02f;
	// Shared body limits in degrees/tick and degrees/tick squared.
	float max_angular_speed_deg = 5.0f;
	float max_angular_acceleration_deg = 0.5f;
	float angular_drag = 0.1f;
	// Translation uses world units per tick squared and fractional drag per tick.
	float agent_radius = 0.45f; // Zero disables sphere contact.
	bool linear_inertia = true;
	float max_linear_acceleration = 0.05f;
	float linear_drag = 0.05f;
	// Thrust mode charges active effort before obstruction. Other modes bill
	// accepted displacement or estimated swimming work.
	bool swim_cost = false;
	bool thrust_cost = false;
	float movement_energy_cost_per_unit = 0.02f;
	float predator_movement_multiplier = 1.0f;
	float predator_basal_cost = 0.03f;
	float predator_endurance = 0; // Historical predator-only pilot.
	float shared_endurance = 0; // Positive enables shared physiology for both species.
	// Small-brain upkeep is included in basal metabolism.
	float energy_per_extra_neuron = 0.00002f;
	float energy_reward_normalization = 50.0f;
	float energy_reward_baseline_decay = 0.99f;
	// Nearby feeders slightly reduce metabolic loss (thermoregulation), without
	// changing their goals or paying a direct social reward.
	float feeder_group_energy_radius = 3.0f;
	float feeder_group_max_energy_saving = 0.15f;
	std::size_t feeder_group_energy_neighbor_cap = 6;
// 	bool use_batched_brains = true;
	// GUI builds publish immutable render snapshots; headless users can opt out.
	bool publish_render_snapshots = true;

	FoodRegrowthMode food_regrowth_mode = FoodRegrowthMode::ADAPTIVE;
	float vegetation_energy_gain = 50.0f;
	float toxic_vegetation_energy_penalty = 25.0f;
	// Ordinary vegetation spawns are toxic this often. Emergency food is always
	// beneficial so an unlucky spawn sequence cannot prevent ecological recovery.
	float toxic_vegetation_probability = 0.25f;
	bool spread_initial_food = false; // GUI opts in, historical benchmarks retain clustered starts.
	float vegetation_cluster_probability = 0.75f;
	float vegetation_cluster_radius = 1.0f;
	float target_beneficial_plants_per_feeder = 2.0f;
	std::size_t food_balance_interval_ticks = 30;
	std::size_t max_food_per_balance = 50;
	std::size_t emergency_food_spawn = 2;
	// All food spoils after this many ticks; 0 disables decay. Ages are retained
	// when the lifetime changes, so re-enabling decay uses the food's true age.
	std::size_t food_lifetime_ticks = 1800;

	// Empty path disables telemetry. Otherwise write one CSV row per interval.
	std::string telemetry_path;
	std::size_t telemetry_interval_ticks = 100;
};

#endif // SIMULATION_CONFIG_H
