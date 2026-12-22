#ifndef RENDER_SNAPSHOT_H
#define RENDER_SNAPSHOT_H

#include <array>
#include <cstddef>
#include <vector>
#include <glm/glm.hpp>

#include "BrainCatalog.h"

struct OpponentMotionStats
{
	std::size_t sightings = 0;
	double projected_distance = 0;
	double mean_weight = 0;
};

struct EcologyStats
{
	std::size_t tick = 0;
	std::size_t feeders = 0;
	std::size_t predators = 0;
	std::size_t vegetables = 0;
	std::size_t toxic_vegetables = 0;
	std::size_t meat = 0;
	std::size_t total_births = 0;
	std::size_t total_deaths = 0;
	std::size_t total_vegetables_eaten = 0;
	std::size_t total_toxic_vegetables_eaten = 0;
	std::size_t total_food_decayed = 0;
	std::size_t declined = 0;
	std::size_t toxic_declined = 0;
	std::size_t witnessed = 0;
	bool profiles_swapped = false;
	std::size_t total_predation_events = 0;
	std::size_t feeder_attacks = 0;
	OpponentMotionStats feeder_motion, predator_motion;
	std::size_t total_meat_eaten = 0;
	glm::vec2 mean_visual_weights{0};
	double mean_energy = 0.0;
	double mean_age = 0.0;
	double mean_autonomy = 0.0;
	double mean_energy_reward = 0.0;
	double mean_energy_advantage = 0.0;
	// Lifetime mean per-tick predator heading change, in radians.
	double mean_predator_turn_angle = 0.0;
	double mean_feeder_nearest_distance = 0.0;
	double grouped_feeder_fraction = 0.0;
	double feeder_group_radius = 0.0;
	std::size_t grouped_feeders = 0;
	std::array<std::size_t, 8> state_counts{};
	using TierCounts = std::array<std::size_t, BRAIN_TIER_COUNT>;
	TierCounts brain_tier_counts{};
	TierCounts feeder_tiers{};
	TierCounts predator_tiers{};
};

struct AgentRenderInstance
{
	glm::mat4 transform;
	glm::mat4 previous_transform;
	glm::vec4 color;
};

struct FoodRenderInstance
{
	glm::vec3 position;
	glm::vec3 color;
};

// Renderer-facing data only. Once published, a snapshot is never mutated;
// readers hold it with shared_ptr and need no Simulation locks.
struct WorldSnapshot
{
	std::size_t tick = 0;
	bool mixed_brains = false;
	BrainTier selected_brain_tier = BrainTier::SMALL;
	std::size_t worker_count = 1;
	double publication_time_seconds = 0.0;
	EcologyStats stats;
	std::vector<AgentRenderInstance> agents;
	std::vector<FoodRenderInstance> food;
};

#endif // RENDER_SNAPSHOT_H
