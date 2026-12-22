#ifndef SIMULATION_CONFIG_H
#define SIMULATION_CONFIG_H

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>

#include "BrainCatalog.h"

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
	std::size_t max_agents = 1000;
	std::size_t max_food = 1000;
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

	BrainTier brain_tier = BrainTier::SMALL;
	std::size_t state_teacher_ticks = 300;
	std::size_t state_autonomy_ramp_ticks = 2000;
	float state_exploration_rate = 0.05f;
	// Generic outcome learning: autonomous state actions and sampled predator
	// movement receive the subsequent energy delta as REINFORCE reward. No
	// food/social labels are used; no-learning controls retain exploration.
	bool energy_reward_learning = true;
	bool sample_frozen_policy = false; // Matched stochastic control without reward gradients.
	float energy_reward_learning_rate = 0.25f;
	// Predator translation and identity-anchored quaternion residuals explore
	// independently; no pursuit/meat teacher target is used. Feeder teacher
	// targets use the same identity-anchored rotation representation.
	float movement_policy_translation_stddev = 0.1f;
	float movement_policy_rotation_stddev = 0.02f;
	// Shared propulsion model: translation magnitude is throttle and only actual
	// accepted displacement costs energy. Resting and clamped motion are free.
	float movement_energy_cost_per_unit = 0.02f;
	float energy_reward_normalization = 50.0f;
	float energy_reward_baseline_decay = 0.99f;
	// Nearby feeders slightly reduce metabolic loss (thermoregulation), without
	// changing their goals or paying a direct social reward.
	float feeder_group_energy_radius = 3.0f;
	float feeder_group_max_energy_saving = 0.15f;
	std::size_t feeder_group_energy_neighbor_cap = 6;
	bool use_batched_brains = true;
	// GUI builds publish immutable render snapshots; headless users can opt out.
	bool publish_render_snapshots = true;

	FoodRegrowthMode food_regrowth_mode = FoodRegrowthMode::ADAPTIVE;
	float vegetation_energy_gain = 50.0f;
	float toxic_vegetation_energy_penalty = 25.0f;
	// Ordinary vegetation spawns are toxic this often. Emergency food is always
	// beneficial so an unlucky spawn sequence cannot prevent ecological recovery.
	float toxic_vegetation_probability = 0.25f;
	float vegetation_cluster_probability = 0.75f;
	float vegetation_cluster_radius = 1.0f;
	float target_vegetation_per_feeder = 0.5f;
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
