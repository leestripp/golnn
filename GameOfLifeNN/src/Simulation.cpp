#include "Simulation.h"
#include "ThreadPool.h"
#include <glm/gtx/norm.hpp>
#include <random>
#include <chrono>
#include <iostream>
#include <algorithm>
#include <string>
#include <fstream>
#include <cmath>
#include <limits>

Simulation::Simulation(size_t initial_agents, size_t initial_food, float world_size, SimulationConfig config)
	: m_world_size(world_size),
	m_feeder_grid(world_size, SPATIAL_CELL_SIZE),
	m_predator_grid(world_size, SPATIAL_CELL_SIZE),
	m_vegetable_grid(world_size, SPATIAL_CELL_SIZE),
	m_meat_grid(world_size, SPATIAL_CELL_SIZE),
	m_food_spawn_timer(0),
	m_config(std::move(config)),
	m_rng(m_config.seed),
	m_plant_rng(m_config.seed ^ 0x91ac743bu)
{
	const std::size_t hardware_workers = std::max(1u, std::thread::hardware_concurrency());
	const std::size_t workers = m_config.worker_count == 0 ? hardware_workers : m_config.worker_count;
	m_thread_pool = std::make_unique<ThreadPool>(workers);
	m_profiles_swapped = std::bernoulli_distribution(0.5)(m_plant_rng);
	m_meals.reserve(m_config.max_agents);
	m_agents.reserve(m_config.max_agents);
	m_food.reserve(m_config.max_food);
	if(!m_config.telemetry_path.empty())
	{
		m_telemetry_output = std::make_unique<std::ofstream>(m_config.telemetry_path);
		if(!*m_telemetry_output)
			throw std::runtime_error("Unable to open telemetry file: " + m_config.telemetry_path);
		write_header();
	}
	// Initialize with a few agents and some food
	spawn_initial_agents(initial_agents);
	spawn_food(initial_food, m_config.spread_initial_food ? 1.0f : 0.8f,
		FoodType::VEGETABLE, true, m_config.spread_initial_food);
	rebuild_spatial_grids();
	publish_render_snapshot();
	if(m_config.mixed_brains) write_telemetry(true);
}


void Simulation::tick() {
	// Lock the data to prevent race conditions with rendering thread
	std::lock_guard<std::mutex> lock(m_data_mutex);

	if(m_config.reverse_profiles_after && m_tick_count == m_config.reverse_profiles_after)
		m_profiles_swapped = !m_profiles_swapped;

	// Interaction sounds survive until the following perception pass instead
	// of being cleared before any agent can hear them.
	m_audible_sound_events.swap(m_sound_events);
	m_sound_events.clear();
	update_food_decay();
	update_food_regrowth();
	
	// Rebuild the spatial indices for this tick (O(n)). All proximity queries
	// in perceive()/handle_agent_interactions() hit these instead of O(n) scans.
	rebuild_spatial_grids();

	// 1. Update independent agents against the frozen start-of-tick snapshot.
	// Interactions and reproduction remain serial and in a stable order below.
	const std::size_t agent_count = m_agents.size();
	const std::size_t grain_size = std::max<std::size_t>(1, agent_count / (worker_count() * 4));
	m_thread_pool->parallel_for(agent_count, grain_size, [&](const std::size_t begin, const std::size_t end) {
		for(std::size_t i = begin; i < end; ++i) m_agents[i].prepare_update(*this);
	});
	train_movement_brains();
	m_thread_pool->parallel_for(agent_count, grain_size, [&](const std::size_t begin, const std::size_t end) {
		for(std::size_t i = begin; i < end; ++i) m_agents[i].finish_update(*this);
	});

	// Accumulate a lifetime movement metric so final CSVs retain useful action
	// diagnostics even when predators later become extinct.
	for(const Agent& agent : m_agents)
	{
		if(agent.isDead()) continue;
		if(agent.opponent_visible())
		{
			const auto j = perception::THREAT_DIRECTION;
			const auto& x = agent.m_perception;
			const glm::vec3 bearing(x[j], x[j+1], x[j+2]);
			auto& motion = agent.m_type == Agent::AgentType::FEEDER ? m_feeder_motion : m_predator_motion;
			++motion.sightings;
			motion.projected_distance += glm::dot(bearing,
				glm::vec3(agent.m_transform[3] - agent.m_prev_transform[3]));
		}
		if(agent.m_type != Agent::AgentType::PREDATOR) continue;
		const glm::vec3 previous_forward = glm::normalize(glm::vec3(agent.m_prev_transform[2]));
		const glm::vec3 current_forward = glm::normalize(glm::vec3(agent.m_transform[2]));
		const float turn_angle = std::acos(std::clamp(
			glm::dot(previous_forward, current_forward), -1.0f, 1.0f));
		if(std::isfinite(turn_angle))
		{
			m_total_predator_turn_angle += turn_angle;
			++m_predator_turn_samples;
		}
	}

	// Agents moved during update; food stayed put. Refresh only agent grids.
	rebuild_agent_grids();

	// 2. Handle interactions (eating, predation)
	handle_agent_interactions();
	
	// 3. Handle death and reproduction
	cleanup_dead_agents_and_spawn_offspring();

	// Cleanup can compact agents and append offspring, so refresh indices before
	// cohesion telemetry queries them through the feeder grid.
	rebuild_agent_grids();

	// 4. Publish ecology telemetry and the latest immutable render snapshot.
	++m_tick_count;
	publish_render_snapshot();
	write_telemetry();
}


void Simulation::rebuild_spatial_grids()
{
	m_agent_transform_snapshot.resize(m_agents.size());
	for(std::size_t i = 0; i < m_agents.size(); ++i)
		m_agent_transform_snapshot[i] = m_agents[i].m_transform;
	rebuild_agent_grids();
	rebuild_food_grids();
}

void Simulation::rebuild_agent_grids()
{
	m_feeder_grid.clear();
	m_predator_grid.clear();
	for (size_t i = 0; i < m_agents.size(); ++i)
	{
		// Dead agents are skipped by the query sites, but keeping them out of
		// the grid entirely is cheaper.
		if (m_agents[i].isDead()) continue;
		if (m_agents[i].m_type == Agent::AgentType::FEEDER)
			m_feeder_grid.insert(glm::vec3(m_agents[i].m_transform[3]), i);
		else
			m_predator_grid.insert(glm::vec3(m_agents[i].m_transform[3]), i);
	}
}

void Simulation::rebuild_food_grids()
{
	m_vegetable_grid.clear();
	m_meat_grid.clear();
	for (size_t i = 0; i < m_food.size(); ++i)
	{
		if (m_food[i].m_food_type == FoodType::VEGETABLE
			|| m_food[i].m_food_type == FoodType::TOXIC_VEGETABLE)
			m_vegetable_grid.insert(m_food[i].position, i);
		else
			m_meat_grid.insert(m_food[i].position, i);
	}
}


// The seeded permutation is private to the environment. Neither channel is
// universally beneficial. The renderer's red/green labels never enter a brain.
glm::vec2 Simulation::plant_visual(const Food& food) const
{
	if(food.m_food_type == MEAT) return glm::vec2(0);
	const bool first = (food.m_food_type == VEGETABLE) != m_profiles_swapped;
	return first ? glm::vec2(0.85f, 0.15f) : glm::vec2(0.15f, 0.85f);
}

glm::vec2 Simulation::plant_taste(const Food& food) const
{
	return plant_visual(food) + glm::vec2(food.variation, -food.variation);
}

glm::vec2 Simulation::plant_odor(const Food& food, float distance_sq) const
{
	const float range = m_config.scent_radius;
	if(range <= 0 || distance_sq >= range * range) return glm::vec2(0);
	// Odor contrast fades with distance. Quantization limits its precision.
	const float contrast = 1.0f - 0.65f * std::sqrt(distance_sq) / range;
	return glm::round(glm::mix(glm::vec2(0.5f), plant_taste(food), contrast) * 10.0f) / 10.0f;
}

void Simulation::observe_meals()
{
	if(!m_config.energy_reward_learning || m_config.observation_strength <= 0) return;
	const float radius = std::min({m_config.observation_radius,
		m_world_size * 0.5f, std::sqrt(Agent::FRIEND_DETECTION_RADIUS_SQ)});
	if(radius <= 0) return;
	const float plant_range = std::min(m_config.food_vision_radius, m_world_size * 0.5f);
	if(plant_range <= 0) return;
	for(Agent* observer : m_feeder_scratch)
	{
		if(observer->isDead()) continue;
		const glm::vec3 position(observer->m_transform[3]);
		// Select the nearest visible diners, with stable index tie-breaking.
		// One last bite per neighbour prevents a whole patch dominating a tick.
		using Candidate = std::pair<float, std::size_t>;
		std::array<Candidate, 3> nearest;
		nearest.fill({radius * radius, m_agents.size()});
		m_feeder_grid.visit(position, radius, [&](std::size_t i) {
			if(&m_agents[i] == observer || !m_meals[i].occurred) return;
			const auto offset = glm::vec3(m_agents[i].m_transform[3]) - position;
			const float distance_sq = glm::length2(offset);
			if(distance_sq >= radius * radius || !observer->sees(offset)) return;
			const auto plant_offset = m_food[m_meals[i].food_index].position - position;
			const float plant_sq = glm::length2(plant_offset);
			if(plant_sq >= plant_range * plant_range || !observer->sees(plant_offset)
				|| m_config.scent_radius <= 0 || plant_sq >= m_config.scent_radius * m_config.scent_radius) return;
			Candidate current{distance_sq, i};
			for(auto& slot : nearest)
			{
				if(current == slot) break;
				if(current < slot) std::swap(current, slot);
			}
		});
		// Keep a single location to avoid averaging unrelated sites.
		if(nearest.front().second != m_agents.size())
		{
			const auto& meal = m_meals[nearest.front().second];
			observer->remember_meal(m_food[meal.food_index].position, meal.outcome);
		}
		for(const auto& candidate : nearest)
		{
			if(candidate.second == m_agents.size()) break;
			const auto& meal = m_meals[candidate.second];
			const auto& food = m_food[meal.food_index];
			observer->food_policy.witness(plant_odor(food, glm::distance2(food.position, position)),
				meal.outcome, m_config.energy_reward_learning_rate * m_config.observation_strength);
			++m_witnessed;
		}
	}
}

void Simulation::handle_agent_interactions()
{
	// Use a boolean vector for efficient O(1) lookup of eaten food.
	m_food_eaten_scratch.assign(m_food.size(), false);
	std::vector<bool>& food_eaten = m_food_eaten_scratch;
	std::vector<Agent*>& predators = m_predator_scratch;
	std::vector<Agent*>& feeders = m_feeder_scratch;
	predators.clear();
	feeders.clear();

	// Separate agents by type for cleaner and more efficient processing.
	for (auto& agent : m_agents) {
		if (agent.isDead()) continue;
		if (agent.m_type == Agent::AgentType::PREDATOR) {
			predators.push_back(&agent);
		} else {
			feeders.push_back(&agent);
		}
	}

	// --- Phase 1: Feeders eat either kind of vegetation ---
	m_meals.assign(m_agents.size(), Meal{});
	const auto eaten_before = m_total_vegetables_eaten;
	// Eating radius is 1 unit, far below the grid cell size, so each feeder
	// only inspects its own cell (plus a boundary ring).
	const float eat_radius = sqrt(MIN_DIST_TO_EAT_SQ);
	for (auto* feeder : feeders) {
		glm::vec3 agent_pos = glm::vec3(feeder->m_transform[3]);
		m_vegetable_grid.visit(agent_pos, eat_radius, [&](size_t i) {
			if (feeder->isDead() || food_eaten[i]) return;

			if (glm::distance2(agent_pos, m_food[i].position) < MIN_DIST_TO_EAT_SQ) {
				const auto taste = plant_taste(m_food[i]);
				if(!feeder->accepts_plant(taste))
				{
					++m_declined;
					if(m_food[i].m_food_type == TOXIC_VEGETABLE) ++m_toxic_declined;
					return;
				}
				const float before = feeder->m_energy;
				if(m_food[i].m_food_type == FoodType::TOXIC_VEGETABLE)
				{
					feeder->m_energy -= m_config.toxic_vegetation_energy_penalty;
					++m_total_toxic_vegetables_eaten;
				}
				else feeder->consume_food_energy(m_config.vegetation_energy_gain);
				// Use only the realized energy change, including excess costs.
				if(m_config.energy_reward_learning)
				{
					const float outcome = std::clamp((feeder->m_energy - before)
						/ std::max(m_config.energy_reward_normalization, 1e-6f), -1.0f, 1.0f);
					feeder->food_policy.taste(taste, outcome, m_config.energy_reward_learning_rate);
					m_meals[static_cast<std::size_t>(feeder - m_agents.data())] = {i, outcome, true};
				}
				++m_total_vegetables_eaten;
				++m_vegetables_eaten_since_balance;
				food_eaten[i] = true;
				m_sound_events.push_back({m_food[i].position, 0.5f});
			}
		});
	}

	if(m_total_vegetables_eaten != eaten_before) observe_meals();

	// --- Phase 2: Predators act based on a strict priority list ---
	// For each predator, we check for prey in a specific order. If an action is taken,
	// we move to the next predator. This correctly models the priority.
	for (auto* predator : predators) {
		if(predator->isDead()) continue;
		glm::vec3 predator_pos = glm::vec3(predator->m_transform[3]);

		// Priority 1: Hunt Feeders
		Agent* closest_feeder_prey = nullptr;
		float min_feeder_dist_sq = PREDATION_DISTANCE_SQ;
		m_feeder_grid.visit(predator_pos, sqrt(PREDATION_DISTANCE_SQ), [&](size_t i) {
			Agent* potential_prey = &m_agents[i];
			if (potential_prey->isDead()) return;

			float dist_sq = glm::distance2(predator_pos, glm::vec3(potential_prey->m_transform[3]));
			if (dist_sq < min_feeder_dist_sq) {
				min_feeder_dist_sq = dist_sq;
				closest_feeder_prey = potential_prey;
			}
		});

		if (closest_feeder_prey) {
			++m_total_predation_events;
			++m_feeder_attacks;
			predator->consume_food_energy(PREDATION_ENERGY_TRANSFER);
			closest_feeder_prey->m_energy -= PREDATION_ENERGY_TRANSFER;
			m_sound_events.push_back({glm::vec3(closest_feeder_prey->m_transform[3]), 1.0f});
			continue;
		}

		// Priority 2: Eat Meat
		int closest_meat_index = -1;
		float min_meat_dist_sq = MIN_DIST_TO_EAT_SQ;
		m_meat_grid.visit(predator_pos, eat_radius, [&](size_t i) {
			if (food_eaten[i]) return;

			float dist_sq = glm::distance2(predator_pos, m_food[i].position);
			if (dist_sq < min_meat_dist_sq) {
				min_meat_dist_sq = dist_sq;
				closest_meat_index = static_cast<int>(i);
			}
		});

		if (closest_meat_index != -1) {
			++m_total_meat_eaten;
			predator->consume_food_energy(50.0f);
			food_eaten[closest_meat_index] = true;
			m_sound_events.push_back({m_food[closest_meat_index].position, 0.5f});
		}
	}

	// --- Phase 3: Compact eaten food in place without a fresh vector each tick.
	size_t food_index = 0;
	std::erase_if(m_food, [&](const Food&) { return food_eaten[food_index++]; });
}


void Simulation::cleanup_dead_agents_and_spawn_offspring()
{
	// Check for the "last agent dying" scenario BEFORE processing
	// Keep headless benchmark stdout free of interactive diagnostics.
	if(m_config.publish_render_snapshots && m_agents.size() == 1 && m_agents[0].isDead())
	{
		const Agent& last_agent = m_agents[0];
		std::string agent_type_str = (last_agent.m_type == Agent::AgentType::PREDATOR) ? "Predator" : "Feeder";
		
		std::vector<size_t> ls3d_hidden_dims = last_agent.m_brain.get_hidden_layer_dims();
		size_t ls_hidden_dim = last_agent.get_state_brain_hidden_dim();
		float learning_rate = last_agent.get_learning_rate();
		
		std::cout << "\n--- Alpha Agent Died ---\n";
		std::cout << "Type: " << agent_type_str << "\n";
		std::cout << "Learning Rate: " << learning_rate << "\n";
		
		std::cout << "\n-- Movement Brain (ls3DRNN) --\n";
		std::cout << "Hidden Layers: " << ls3d_hidden_dims.size() << "\n";
		std::cout << "Neurons per Layer: [ ";
		if (ls3d_hidden_dims.empty()) {
			std::cout << "N/A";
		} else {
			for (size_t i = 0; i < ls3d_hidden_dims.size(); ++i) {
				std::cout << ls3d_hidden_dims[i] << (i == ls3d_hidden_dims.size() - 1 ? "" : ", ");
			}
		}
		std::cout << " ]\n";
		
		std::cout << "\n-- State Brain (lsRNN) --\n";
		std::cout << "Hidden Layers: 1\n";
		std::cout << "Neurons per Layer: [ " << ls_hidden_dim << " ]\n";
		
		std::cout << "--------------------------\n" << std::endl;
		
		// Clear all food.
		m_food.clear();
	}
	
	m_offspring_scratch.clear();
	std::size_t survivor_count = 0;
	for(std::size_t read_index = 0; read_index < m_agents.size(); ++read_index)
	{
		Agent& agent = m_agents[read_index];
		if(agent.isDead())
		{
			++m_total_deaths;
			if(m_food.size() < m_config.max_food && agent.m_type == Agent::AgentType::FEEDER)
			{
				glm::vec3 food_pos = glm::vec3(agent.m_transform[3]);
				const float half_world_size = m_world_size / 2.0f;
				food_pos.x = std::clamp(food_pos.x, -half_world_size, half_world_size);
				food_pos.y = std::clamp(food_pos.y, -half_world_size, half_world_size);
				food_pos.z = std::clamp(food_pos.z, -half_world_size, half_world_size);
				m_food.push_back({FoodType::MEAT, food_pos});
			}
			continue;
		}

		if(agent.canReproduce() && (m_agents.size() + m_offspring_scratch.size() < m_config.max_agents))
		{
			auto& child = m_offspring_scratch.emplace_back(agent.reproduce());
			// Keep the first perception, velocity and movement pose consistent.
			const glm::vec3 limit(m_world_size * 0.5f);
			child.m_transform[3] = glm::vec4(glm::clamp(glm::vec3(child.m_transform[3]), -limit, limit), 1.0f);
			child.m_prev_transform = child.m_transform;
			child.m_brain.set_state(child.m_transform);
		}
		// Compact in place. Reserved capacity is retained even when no agent
		// dies, avoiding a full vector replacement and needless pointer churn.
		if(survivor_count != read_index) m_agents[survivor_count] = std::move(agent);
		++survivor_count;
	}
	m_agents.erase(m_agents.begin() + static_cast<std::ptrdiff_t>(survivor_count), m_agents.end());
	m_total_births += m_offspring_scratch.size();
	if(!m_offspring_scratch.empty())
	{
		m_agents.insert(m_agents.end(),
			std::make_move_iterator(m_offspring_scratch.begin()),
			std::make_move_iterator(m_offspring_scratch.end()));
	}
}


void Simulation::spawn_food(size_t count, float food_area_scale, FoodType type, const bool mix_vegetation, const bool stratified)
{
	std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
	std::uniform_real_distribution<float> chance(0.0f, 1.0f);
	if(m_food.size() >= m_config.max_food) return;
	const float food_spawn_radius = (m_world_size * food_area_scale) / 2.0f;
	const float half_world_size = m_world_size / 2.0f;

	for(size_t i = 0; i < count; ++i)
	{
		if(m_food.size() >= m_config.max_food) break;
		const FoodType item_type = mix_vegetation && type == FoodType::VEGETABLE
			&& m_config.toxic_vegetation_probability > 0.0f
			&& chance(m_rng) < m_config.toxic_vegetation_probability
			? FoodType::TOXIC_VEGETABLE : type;
		glm::vec3 pos(dis(m_rng) * food_spawn_radius,
			dis(m_rng) * food_spawn_radius, dis(m_rng) * food_spawn_radius);

		// Vegetation propagates locally from an existing plant most of the time.
		// The remaining spawns seed new patches, preventing one global clump.
		const bool is_vegetation = item_type == FoodType::VEGETABLE
			|| item_type == FoodType::TOXIC_VEGETABLE;
		if(stratified)
		{
			// Split the longest axis proportionally to the population of each
			// half. Every leaf has equal volume even for non-cubic counts.
			glm::vec3 low(-half_world_size), high(half_world_size);
			size_t index = i;
			size_t population = std::min(count, m_config.max_food);
			while(population > 1)
			{
				const glm::vec3 extent = high - low;
				int axis = extent.y > extent.x ? 1 : 0;
				if(extent.z > extent[axis]) axis = 2;
				const size_t left = population / 2;
				const float split = low[axis] + extent[axis] * static_cast<float>(left)
					/ static_cast<float>(population);
				if(index < left)
				{
					high[axis] = split;
					population = left;
				}
				else
				{
					low[axis] = split;
					index -= left;
					population -= left;
				}
			}
			pos = glm::mix(low, high, (pos / m_world_size) + 0.5f);
		}
		else if(is_vegetation && !m_food.empty()
			&& chance(m_rng) < m_config.vegetation_cluster_probability)
		{
			const std::size_t first = std::uniform_int_distribution<std::size_t>(0, m_food.size() - 1)(m_rng);
			const Food* parent = nullptr;
			for(std::size_t offset = 0; offset < m_food.size(); ++offset)
			{
				const Food& candidate = m_food[(first + offset) % m_food.size()];
				if(candidate.m_food_type == item_type)
				{
					parent = &candidate;
					break;
				}
			}
			if(parent != nullptr)
			{
				glm::vec3 direction(dis(m_rng), dis(m_rng), dis(m_rng));
				if(glm::length2(direction) < 1e-6f) direction = glm::vec3(1.0f, 0.0f, 0.0f);
				const float radius = m_config.vegetation_cluster_radius * std::cbrt(chance(m_rng));
				pos = parent->position + glm::normalize(direction) * radius;
				pos.x = std::clamp(pos.x, -half_world_size, half_world_size);
				pos.y = std::clamp(pos.y, -half_world_size, half_world_size);
				pos.z = std::clamp(pos.z, -half_world_size, half_world_size);
			}
		}
		const float variation = is_vegetation
			? std::uniform_real_distribution<float>(-0.08f, 0.08f)(m_plant_rng) : 0.0f;
		m_food.push_back({item_type, pos, 0, variation});
	}
}

// Public method to spawn food at runtime. It's thread-safe.
void Simulation::spawn_new_food(size_t count, float food_area_scale)
{
	std::lock_guard<std::mutex> lock(m_data_mutex);
	spawn_food(count, food_area_scale, FoodType::VEGETABLE, true);
}


// Public method to spawn agents at runtime. It's thread-safe.
void Simulation::spawn_new_agents(size_t count)
{
	std::lock_guard<std::mutex> lock(m_data_mutex);
	spawn_agents_internal(count);
}

// This function now calls the internal helper. No lock needed as it's called from constructor.
void Simulation::spawn_initial_agents(size_t count) {
	spawn_agents_internal(count);
}

// Internal helper function with the actual spawning logic to avoid code duplication.
void Simulation::spawn_agents_internal(size_t count)
{
	std::uniform_real_distribution<float> pos_dis(0.0f, 1.0f);
	std::uniform_real_distribution<float> chance_dis(0.0f, 1.0f);
	const float half_world_size = m_world_size / 2.0f;
	if(m_agents.size() >= m_config.max_agents) return;
	count = std::min(count, m_config.max_agents - m_agents.size());

	using Type = Agent::AgentType;
	std::vector<std::pair<Type, BrainTier>> assignments;
	if(m_config.mixed_brains)
	{
		// Round the species quota once per batch, then shuffle each tier order
		// so a remainder never systematically favours a particular brain size.
		const auto predators = static_cast<size_t>(std::llround(
			static_cast<double>(count) * std::clamp(m_config.predator_spawn_probability, 0.0f, 1.0f)));
		assignments.reserve(count);
		const auto distribute = [&](Type type, size_t amount) {
			std::array tiers{BrainTier::SMALL, BrainTier::MEDIUM, BrainTier::LARGE};
			std::shuffle(tiers.begin(), tiers.end(), m_rng);
			for(size_t i = 0; i < amount; ++i)
				assignments.emplace_back(type, tiers[i % tiers.size()]);
		};
		distribute(Type::FEEDER, count - predators);
		distribute(Type::PREDATOR, predators);
		// Contact processing is serial. Avoid always giving one tier first access.
		std::shuffle(assignments.begin(), assignments.end(), m_rng);
	}

	for(size_t i = 0; i < count; ++i)
	{
		constexpr size_t perception_vector_size = Agent::PERCEPTION_VECTOR_SIZE;
		const BrainTier tier = m_config.mixed_brains ? assignments[i].second : m_config.brain_tier;
		const auto& hidden_dims = movement_hidden_dims(tier);
		ls3DRNN brain(perception_vector_size, hidden_dims, m_rng);
		
		// Initial position in a random location within the world
		glm::vec3 initial_pos(pos_dis(m_rng) * m_world_size - half_world_size,
			pos_dis(m_rng) * m_world_size - half_world_size,
			pos_dis(m_rng) * m_world_size - half_world_size);
		
		glm::mat4 initial_transform = glm::translate(glm::mat4(1.0f), initial_pos);
		
		// Keep single-tier RNG order unchanged for archived seed replays.
		const Type type = m_config.mixed_brains ? assignments[i].first
			: (chance_dis(m_rng) < m_config.predator_spawn_probability ? Type::PREDATOR : Type::FEEDER);
		m_agents.emplace_back(std::move(brain), initial_transform, type, -1.0f, -1.0f,
			state_hidden_dim(tier), m_rng(), tier);
		if(!m_config.teachers_enabled) m_agents.back().m_autonomy = 1.0f;
	}
}

void Simulation::train_movement_brains()
{
	const std::size_t agent_count = m_agents.size();
	const std::size_t grain_size = std::max<std::size_t>(1, agent_count / (worker_count() * 4));
	if(!m_config.use_batched_brains)
	{
		m_thread_pool->parallel_for(agent_count, grain_size, [&](const std::size_t begin, const std::size_t end) {
			for(std::size_t i = begin; i < end; ++i) m_agents[i].train_movement();
		});
		return;
	}

	for(MovementBatch& batch : m_movement_batches)
	{
		batch.agents.clear();
		batch.brains.clear();
		batch.commands.clear();
		batch.targets.clear();
	}
	for(Agent& agent : m_agents)
	{
		if(!agent.movement_pending() || !agent.has_movement_teacher_target()) continue;
		const std::size_t tier = static_cast<std::size_t>(agent.brain_tier());
		MovementBatch& batch = m_movement_batches[tier];
		batch.agents.push_back(&agent);
		batch.brains.push_back(&agent.m_brain);
		batch.commands.push_back(&agent.movement_input());
		batch.targets.push_back(&agent.movement_target());
	}

	for(Agent* agent : m_movement_batches[static_cast<std::size_t>(BrainTier::CUSTOM)].agents)
		agent->train_movement();

	for(std::size_t tier = static_cast<std::size_t>(BrainTier::SMALL); tier < BRAIN_TIER_COUNT; ++tier)
	{
		MovementBatch& batch = m_movement_batches[tier];
		const std::size_t count = batch.brains.size();
		if(count == 0) continue;
		const std::size_t batch_grain = std::max<std::size_t>(1, count / (worker_count() * 4));
		m_thread_pool->parallel_for(count, batch_grain, [&](const std::size_t begin, const std::size_t end) {
			const std::size_t length = end - begin;
			ls3DRNN::train_batch(
				std::span<ls3DRNN* const>(batch.brains).subspan(begin, length),
				std::span<const std::vector<float>* const>(batch.commands).subspan(begin, length),
				std::span<const std::vector<float>* const>(batch.targets).subspan(begin, length),
				Agent::movement_rotation_weight());
		});
	}
}

void Simulation::update_food_decay()
{
	// Age every item even while decay is disabled. Changing the lifetime later
	// therefore applies to the item's true age rather than restarting the clock.
	std::size_t write = 0;
	for(std::size_t read = 0; read < m_food.size(); ++read)
	{
		Food& food = m_food[read];
		if(food.age_ticks < std::numeric_limits<std::size_t>::max()) ++food.age_ticks;
		if(m_config.food_lifetime_ticks > 0
			&& food.age_ticks >= m_config.food_lifetime_ticks)
		{
			++m_total_food_decayed;
			continue;
		}
		if(write != read) m_food[write] = std::move(food);
		++write;
	}
	m_food.resize(write);
}

void Simulation::update_food_regrowth()
{
	++m_food_spawn_timer;
	if(m_config.food_regrowth_mode == FoodRegrowthMode::FIXED)
	{
		if(m_food_spawn_timer >= m_config.food_spawn_interval_ticks)
		{
			spawn_food(m_config.food_spawn_amount, 0.8f, FoodType::VEGETABLE, true);
			m_food_spawn_timer = 0;
		}
		return;
	}

	const std::size_t feeder_count = static_cast<std::size_t>(std::count_if(
		m_agents.begin(), m_agents.end(), [](const Agent& agent) {
			return !agent.isDead() && agent.m_type == Agent::AgentType::FEEDER;
		}));
	std::size_t beneficial_count = static_cast<std::size_t>(std::count_if(
		m_food.begin(), m_food.end(), [](const Food& food) {
			return food.m_food_type == FoodType::VEGETABLE;
		}));

	// A small emergency floor prevents a zero-food tick from becoming an
	// unrecoverable extinction spiral. All spawning still respects MAX_FOOD.
	if(feeder_count > 0 && beneficial_count == 0)
	{
		const auto before = m_food.size();
		spawn_food(m_config.emergency_food_spawn, 0.8f, FoodType::VEGETABLE);
		beneficial_count += m_food.size() - before;
	}

	if(m_food_spawn_timer < m_config.food_balance_interval_ticks) return;
	m_food_spawn_timer = 0;

	const float requested_target = static_cast<float>(feeder_count) * m_config.target_beneficial_plants_per_feeder;
	const std::size_t target = requested_target > 0.0f
		? static_cast<std::size_t>(std::ceil(requested_target)) : 0;
	const std::size_t deficit = target > beneficial_count ? target - beneficial_count : 0;
	const std::size_t requested = deficit + m_vegetables_eaten_since_balance;
	const std::size_t spawn_count = std::min(requested, m_config.max_food_per_balance);
	if(spawn_count > 0) spawn_food(spawn_count, 0.8f, FoodType::VEGETABLE, true);
	m_vegetables_eaten_since_balance = 0;
}

EcologyStats Simulation::ecology_stats() const
{
	EcologyStats stats;
	stats.tick = m_tick_count;
	stats.declined = m_declined;
	stats.toxic_declined = m_toxic_declined;
	stats.witnessed = m_witnessed;
	stats.profiles_swapped = m_profiles_swapped;
	stats.total_births = m_total_births;
	stats.total_deaths = m_total_deaths;
	stats.total_vegetables_eaten = m_total_vegetables_eaten;
	stats.total_food_decayed = m_total_food_decayed;
	stats.total_predation_events = m_total_predation_events;
	stats.feeder_attacks = m_feeder_attacks;
	stats.feeder_motion = m_feeder_motion;
	stats.predator_motion = m_predator_motion;
	stats.total_meat_eaten = m_total_meat_eaten;
	if(m_predator_turn_samples > 0)
		stats.mean_predator_turn_angle = m_total_predator_turn_angle
			/ static_cast<double>(m_predator_turn_samples);
	stats.total_toxic_vegetables_eaten = m_total_toxic_vegetables_eaten;
	stats.feeder_group_radius = m_config.feeder_group_energy_radius;
	double nearest_distance_sum = 0.0;
	std::size_t feeders_with_neighbours = 0;
	double energy_sum = 0.0;
	for(std::size_t i = 0; i < m_agents.size(); ++i)
	{
		const Agent& agent = m_agents[i];
		if(agent.m_type == Agent::AgentType::FEEDER)
		{
			++stats.feeders;
			stats.feeder_motion.mean_weight += agent.opponent_weight();
			stats.mean_visual_weights += agent.visual_weights();
			const glm::vec3 position = agent.m_transform[3];
			float nearest_sq = std::numeric_limits<float>::max();
			bool grouped = false;
			const float radius = static_cast<float>(stats.feeder_group_radius);
			const float radius_sq = radius * radius;
			// The grid bounds the candidate cells; the nearest-neighbour query may
			// cover the world for isolated feeders, while grouping uses the small
			// configured thermoregulation radius. Duplicate cell hits are harmless.
			m_feeder_grid.visit(position, m_world_size, [&](const std::size_t j) {
				if(i == j || j >= m_agents.size()) return;
				const Agent& other = m_agents[j];
				if(other.m_type != Agent::AgentType::FEEDER || other.isDead()) return;
				const float distance_sq = glm::length2(
					glm::vec3(other.m_transform[3]) - position);
				nearest_sq = std::min(nearest_sq, distance_sq);
				grouped = grouped || distance_sq < radius_sq;
			});
			if(nearest_sq < std::numeric_limits<float>::max())
			{
				nearest_distance_sum += std::sqrt(nearest_sq);
				++feeders_with_neighbours;
			}
			if(grouped) ++stats.grouped_feeders;
		}
		else
		{
			++stats.predators;
			stats.predator_motion.mean_weight += agent.opponent_weight();
		}
		energy_sum += agent.m_energy;
		stats.mean_age += static_cast<double>(agent.m_age);
		stats.mean_autonomy += static_cast<double>(agent.m_autonomy);
		stats.mean_energy_reward += static_cast<double>(agent.m_last_energy_reward);
		stats.mean_energy_advantage += static_cast<double>(agent.m_last_energy_advantage);
		const auto state_index = static_cast<std::size_t>(agent.m_state);
		if(state_index < stats.state_counts.size()) ++stats.state_counts[state_index];
		const auto tier_index = static_cast<std::size_t>(agent.brain_tier());
		if(tier_index < stats.brain_tier_counts.size())
		{
			++stats.brain_tier_counts[tier_index];
			auto& counts = agent.m_type == Agent::AgentType::FEEDER ? stats.feeder_tiers : stats.predator_tiers;
			++counts[tier_index];
		}
	}
	if(stats.feeders) stats.feeder_motion.mean_weight /= static_cast<double>(stats.feeders);
	if(stats.predators) stats.predator_motion.mean_weight /= static_cast<double>(stats.predators);
	if(stats.feeders) stats.mean_visual_weights /= static_cast<float>(stats.feeders);
	for(const Food& food : m_food)
	{
		if(food.m_food_type == FoodType::MEAT) ++stats.meat;
		else
		{
			++stats.vegetables;
			if(food.m_food_type == FoodType::TOXIC_VEGETABLE) ++stats.toxic_vegetables;
		}
	}
	if(feeders_with_neighbours > 0)
		stats.mean_feeder_nearest_distance = nearest_distance_sum
			/ static_cast<double>(feeders_with_neighbours);
	if(stats.feeders > 0)
		stats.grouped_feeder_fraction = static_cast<double>(stats.grouped_feeders)
			/ static_cast<double>(stats.feeders);
	if(!m_agents.empty())
	{
		stats.mean_energy = energy_sum / static_cast<double>(m_agents.size());
		stats.mean_age /= static_cast<double>(m_agents.size());
		stats.mean_autonomy /= static_cast<double>(m_agents.size());
		stats.mean_energy_reward /= static_cast<double>(m_agents.size());
		stats.mean_energy_advantage /= static_cast<double>(m_agents.size());
	}
	return stats;
}

void Simulation::publish_render_snapshot()
{
	if(!m_config.publish_render_snapshots) return;
	const std::size_t slot_index = (m_render_write_index + 1) % m_render_snapshot_storage.size();
	std::shared_ptr<WorldSnapshot>& slot = m_render_snapshot_storage[slot_index];
	if(slot.use_count() != 1) slot = std::make_shared<WorldSnapshot>();
	WorldSnapshot& snapshot = *slot;
	snapshot.tick = m_tick_count;
	snapshot.mixed_brains = m_config.mixed_brains;
	snapshot.selected_brain_tier = m_config.brain_tier;
	snapshot.worker_count = worker_count();
	snapshot.publication_time_seconds = std::chrono::duration<double>(
		std::chrono::steady_clock::now().time_since_epoch()).count();
	snapshot.stats = ecology_stats();
	snapshot.agents.clear();
	snapshot.food.clear();
	snapshot.agents.reserve(m_agents.size());
	snapshot.food.reserve(m_food.size());
	for(const Agent& agent : m_agents)
	{
		snapshot.agents.push_back({agent.m_transform, agent.m_prev_transform,
			glm::vec4(agent.m_color, 1.0f)});
	}
	for(const Food& food : m_food)
	{
		glm::vec3 color(0.2f, 0.8f, 0.2f);
		if(food.m_food_type == FoodType::TOXIC_VEGETABLE) color = glm::vec3(1.0f, 0.05f, 0.05f);
		else if(food.m_food_type == FoodType::MEAT) color = glm::vec3(0.55f, 0.25f, 0.1f);
		snapshot.food.push_back({food.position, color});
	}
	m_render_write_index = slot_index;
	std::shared_ptr<const WorldSnapshot> published = slot;
	m_render_snapshot.store(std::move(published));
}

void Simulation::write_header()
{
	*m_telemetry_output << "tick,feeders,predators,vegetables,toxic_vegetables,meat,births,deaths,"
		                       "vegetables_eaten,toxic_vegetables_eaten,food_decayed,predation_events,meat_eaten,mean_energy,mean_age,mean_autonomy,mean_energy_reward,mean_energy_advantage,predator_turn_radians,"
		                       "mean_feeder_nearest_distance,grouped_feeder_fraction,grouped_feeders,feeder_group_radius,idle,roam,hunt,flee,rest,graze,explore,investigate,"
		                       "brain_small,brain_medium,brain_large";
	if(m_history)
		*m_telemetry_output << ",seed,energy_learning,group_saving,toxic_probability,food_lifetime_ticks"
			<< ",opponent_vision_radius,food_vision_radius,scent_radius,hearing_radius,state_teacher_ticks,state_autonomy_ramp_ticks,teachers_enabled,spread_initial_food,perception_version"
			<< ",max_angular_speed_deg,max_angular_acceleration_deg,angular_drag";
	*m_telemetry_output << ",opponent_motion,feeder_attacks,cannibal_attacks"
		<< ",feeder_sightings,feeder_projected_distance,feeder_opponent_weight"
		<< ",predator_sightings,predator_projected_distance,predator_opponent_weight"
		<< ",linear_inertia,max_linear_acceleration,linear_drag,visual_motion,mean_visual_weight_x,mean_visual_weight_y,declined,toxic_declined,witnessed,profiles_swapped,observation_strength,reverse_profiles_after"
		<< ",target_beneficial_plants_per_feeder,predator_basal_cost"
		<< ",feeder_small,feeder_medium,feeder_large,predator_small,predator_medium,predator_large,energy_per_extra_neuron,energy_trace_decay\n";
}

bool Simulation::start_history(const std::string& path)
{
	if(m_telemetry_output || path.empty()) return false;
	auto file = std::make_unique<std::ofstream>(path, std::ios::noreplace);
	if(!*file) return false;
	m_config.telemetry_path = path;
	m_telemetry_output = std::move(file);
	m_history = true;
	write_header();
	write_telemetry(true);
	return bool(m_telemetry_output);
}

void Simulation::finish_history()
{
	if(!m_history) return;
	if(m_tick_count % std::max<std::size_t>(1, m_config.telemetry_interval_ticks))
		write_telemetry(true);
	m_telemetry_output.reset();
	m_history = false;
}

void Simulation::write_telemetry(const bool force)
{
	if(!m_telemetry_output) return;
	const std::size_t interval = std::max<std::size_t>(1, m_config.telemetry_interval_ticks);
	if(!force && m_tick_count % interval != 0) return;
	const EcologyStats stats = ecology_stats();
	*m_telemetry_output << stats.tick << ',' << stats.feeders << ',' << stats.predators << ','
		<< stats.vegetables << ',' << stats.toxic_vegetables << ',' << stats.meat << ',' << stats.total_births << ','
		<< stats.total_deaths << ',' << stats.total_vegetables_eaten << ',' << stats.total_toxic_vegetables_eaten << ','
		<< stats.total_food_decayed << ',' << stats.total_predation_events << ',' << stats.total_meat_eaten << ','
		<< stats.mean_energy << ',' << stats.mean_age << ',' << stats.mean_autonomy << ','
		<< stats.mean_energy_reward << ',' << stats.mean_energy_advantage << ','
		<< stats.mean_predator_turn_angle << ',' << stats.mean_feeder_nearest_distance << ',' << stats.grouped_feeder_fraction << ','
		<< stats.grouped_feeders << ',' << stats.feeder_group_radius;
	for(const std::size_t count : stats.state_counts) *m_telemetry_output << ',' << count;
	for(std::size_t tier = static_cast<std::size_t>(BrainTier::SMALL); tier < BRAIN_TIER_COUNT; ++tier)
		*m_telemetry_output << ',' << stats.brain_tier_counts[tier];
	if(m_history)
		*m_telemetry_output << ',' << m_config.seed << ',' << m_config.energy_reward_learning
			<< ',' << m_config.feeder_group_max_energy_saving << ',' << m_config.toxic_vegetation_probability
			<< ',' << m_config.food_lifetime_ticks
			<< ',' << m_config.opponent_vision_radius << ',' << m_config.food_vision_radius
			<< ',' << m_config.scent_radius << ',' << m_config.hearing_radius
			<< ',' << m_config.state_teacher_ticks << ',' << m_config.state_autonomy_ramp_ticks << ',' << m_config.teachers_enabled << ',' << m_config.spread_initial_food << ',' << perception::VERSION
			<< ',' << m_config.max_angular_speed_deg << ',' << m_config.max_angular_acceleration_deg << ',' << m_config.angular_drag;
	*m_telemetry_output << ',' << visual_motion_name(m_config.teachers_enabled ? VisualMotionMode::OFF : m_config.opponent_motion)
		<< ',' << stats.feeder_attacks << ',' << stats.total_predation_events - stats.feeder_attacks;
	for(const auto* motion : {&stats.feeder_motion, &stats.predator_motion})
		*m_telemetry_output << ',' << motion->sightings << ',' << motion->projected_distance << ',' << motion->mean_weight;
	*m_telemetry_output << ',' << m_config.linear_inertia << ',' << m_config.max_linear_acceleration
		<< ',' << m_config.linear_drag << ',' << visual_motion_name(m_config.teachers_enabled ? VisualMotionMode::OFF : m_config.visual_motion)
		<< ',' << stats.mean_visual_weights.x << ',' << stats.mean_visual_weights.y
		<< ',' << m_declined << ',' << m_toxic_declined << ',' << m_witnessed
		<< ',' << m_profiles_swapped << ',' << m_config.observation_strength
		<< ',' << m_config.reverse_profiles_after
		<< ',' << m_config.target_beneficial_plants_per_feeder << ',' << m_config.predator_basal_cost;
	for(const auto* counts : {&stats.feeder_tiers, &stats.predator_tiers})
		for(std::size_t tier = static_cast<std::size_t>(BrainTier::SMALL); tier < BRAIN_TIER_COUNT; ++tier)
			*m_telemetry_output << ',' << (*counts)[tier];
	*m_telemetry_output << ',' << m_config.energy_per_extra_neuron << ',' << m_config.energy_trace_decay << '\n';
	m_telemetry_output->flush();
	if(!*m_telemetry_output)
	{
		// Telemetry must not invalidate an otherwise healthy simulation tick.
		std::cerr << "Telemetry write failed; disabling telemetry: "
		          << m_config.telemetry_path << '\n';
		m_telemetry_output.reset();
	}
}

void Simulation::set_brain_tier(const BrainTier tier)
{
	if(tier == BrainTier::CUSTOM) return;
	std::lock_guard lock(m_data_mutex);
	m_config.mixed_brains = false;
	m_config.brain_tier = tier;
}

void Simulation::select_mixed_brains()
{
	std::lock_guard lock(m_data_mutex);
	m_config.mixed_brains = true;
}

void Simulation::set_energy_reward_learning(const bool enabled)
{
	std::lock_guard lock(m_data_mutex);
	if(enabled != m_config.energy_reward_learning)
		for(auto& agent : m_agents) agent.clear_policy_credit();
	m_config.energy_reward_learning = enabled;
}

void Simulation::set_toxic_vegetation_probability(const float probability)
{
	std::lock_guard lock(m_data_mutex);
	m_config.toxic_vegetation_probability = std::clamp(probability, 0.0f, 1.0f);
}

void Simulation::set_feeder_group_energy_saving(const float maximum_fraction)
{
	std::lock_guard lock(m_data_mutex);
	// Values above one would turn metabolism into an energy source.
	m_config.feeder_group_max_energy_saving = std::clamp(maximum_fraction, 0.0f, 1.0f);
}

void Simulation::set_food_lifetime_ticks(const std::size_t ticks)
{
	std::lock_guard lock(m_data_mutex);
	m_config.food_lifetime_ticks = ticks;
}

std::size_t Simulation::worker_count() const
{
	return m_thread_pool->size();
}

Simulation::~Simulation() = default;

state_checksum::type Simulation::state_checksum() const
{
	auto hash = ::state_checksum::initial;
	::state_checksum::add(hash, m_agents.size());
	for(const Agent& agent : m_agents) ::state_checksum::add(hash, agent.checksum());
	::state_checksum::add(hash, m_food.size());
	for(const Food& food : m_food)
	{
		::state_checksum::add(hash, food.m_food_type);
		::state_checksum::add(hash, food.position.x);
		::state_checksum::add(hash, food.position.y);
		::state_checksum::add(hash, food.position.z);
		::state_checksum::add(hash, food.age_ticks);
		::state_checksum::add(hash, food.variation);
	}
	for(const auto* sounds : {&m_sound_events, &m_audible_sound_events})
	{
		::state_checksum::add(hash, sounds->size());
		for(const SoundEvent& sound : *sounds)
		{
			::state_checksum::add(hash, sound.position.x);
			::state_checksum::add(hash, sound.position.y);
			::state_checksum::add(hash, sound.position.z);
			::state_checksum::add(hash, sound.intensity);
		}
	}
	::state_checksum::add(hash, m_declined);
	::state_checksum::add(hash, m_toxic_declined);
	::state_checksum::add(hash, m_witnessed);
	::state_checksum::add(hash, static_cast<std::uint64_t>(m_profiles_swapped));
	::state_checksum::add(hash, m_food_spawn_timer);
	::state_checksum::add(hash, m_tick_count);
	::state_checksum::add(hash, m_total_births);
	::state_checksum::add(hash, m_total_deaths);
	::state_checksum::add(hash, m_total_vegetables_eaten);
	::state_checksum::add(hash, m_total_predation_events);
	::state_checksum::add(hash, m_feeder_attacks);
	for(const auto* motion : {&m_feeder_motion, &m_predator_motion})
	{
		::state_checksum::add(hash, motion->sightings);
		::state_checksum::add(hash, motion->projected_distance);
	}
	::state_checksum::add(hash, m_total_meat_eaten);
	::state_checksum::add(hash, m_total_predator_turn_angle);
	::state_checksum::add(hash, m_predator_turn_samples);
	::state_checksum::add(hash, m_total_toxic_vegetables_eaten);
	::state_checksum::add(hash, m_vegetables_eaten_since_balance);
	return hash;
}
