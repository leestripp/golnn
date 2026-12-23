#include "Agent.h"
#include "AngularMotion.h"
#include "LinearMotion.h"
#include "Simulation.h"
#include "lsRNN.h"


#include <glm/gtx/transform.hpp>
#include <glm/gtx/norm.hpp>
#include <glm/gtx/matrix_decompose.hpp>
#include <glm/gtc/quaternion.hpp>

#include <iostream>
#include <algorithm>
#include <limits>
#include <random>

namespace
{
	size_t random_state_neuron_count(std::mt19937& rng)
	{
		std::uniform_int_distribution<size_t> dist(Agent::MIN_STATE_NEURONS, Agent::MAX_STATE_NEURONS);
		return dist(rng);
	}

}


// Agent constructor
Agent::Agent(ls3DRNN brain, const glm::mat4& initial_transform, AgentType type, float learning_rate, float initial_energy, size_t state_hidden_dim, std::uint32_t random_seed, BrainTier brain_tier) :
	m_brain(std::move(brain)),
	m_transform(initial_transform),
	m_prev_transform(initial_transform),
	m_energy(initial_energy),
	m_age(0),
	m_state(State::IDLE),
	m_color({0.7f, 0.7f, 0.7f}),
	m_type(type),
	m_food_pos(0.0f),
	m_threat_pos(0.0f),
	m_brain_tier(brain_tier),
	m_visual_motion(random_seed),
	m_opponent_motion(random_seed ^ 0xc2b2ae35u),
	m_rng(random_seed),
	m_state_brain_hidden_dim(state_hidden_dim == 0 ? random_state_neuron_count(m_rng) : state_hidden_dim),
	m_state_brain(STATE_BRAIN_INPUT_DIM, m_state_brain_hidden_dim, NUM_STATES, Task::CLASSIFICATION, m_rng()),
	m_gradient_accumulation_step(0)
{
	// Sized here rather than in the init list: m_perception is declared before
	// m_state_brain in the header, so member-init order would warn.
	m_perception.assign(PERCEPTION_VECTOR_SIZE, 0.0f);
	m_movement_input.resize(PERCEPTION_VECTOR_SIZE);
	// m_movement_target.assign(7, 0.0f);
	// Assign learning rate: random if not provided, otherwise use the given value.
	if(learning_rate < 0.0f)
	{
		std::uniform_real_distribution<float> lr_dist(0.0001f, 0.1f);
		m_learning_rate = lr_dist(m_rng);
	} else
	{
		m_learning_rate = learning_rate;
	}
	
	// If initial_energy was not provided (i.e., it's a newly spawned agent, not an offspring),
	// set the energy based on the agent's type.
	if(m_energy < 0.0f)
	{
		if(m_type == AgentType::PREDATOR)
		{
			m_energy = INITIAL_ENERGY * 1.5f;
		} else
		{
			m_energy = INITIAL_ENERGY;
		}
	}
	m_previous_tick_energy = m_energy;
	
	// Synchronize the brain's internal state with the agent's initial transform.
	m_brain.set_state(m_transform);
	
	// Cache catalog size once. Custom test brains retain the flat baseline.
	if(m_brain_tier != BrainTier::CUSTOM)
	{
		const auto hidden_count = [](BrainTier tier) {
			auto count = ::state_hidden_dim(tier);
			for(auto width : movement_hidden_dims(tier)) count += width;
			return count;
		};
		const auto small = hidden_count(BrainTier::SMALL);
		m_extra_neurons = std::max(small, hidden_count(m_brain_tier)) - small;
	}

	// Set initial base color based on type
	if(m_type == AgentType::PREDATOR)
	{
		m_base_color = {1.0f, 1.0f, 0.0f}; // Yellow
	} else
	{
		m_base_color = {0.0f, 0.0f, 1.0f}; // Deep Blue
	}
}

// Convenience scalar update used by tests and custom brains. Simulation splits
// these phases so standardized movement brains can be trained as a batch.
void Agent::update(const Simulation& world)
{
	if(!prepare_update(world)) return;
	// train_movement();  // Retired supervised movement pass.
	finish_update(world);
}

bool Agent::prepare_update(const Simulation& world)
{
	m_movement_pending = false;
	m_velocity = (glm::vec3(m_transform[3]) - glm::vec3(m_prev_transform[3])) / MAX_SPEED;
	m_age++;
	// One unit of recent intake clears each tick, including while resting.
	m_intake_load = std::max(0.0f, m_intake_load - 1.0f);
	food_policy.advance(world.get_config().energy_reward_learning);
	// Thermoregulation saves body heat only. Both species pay neural upkeep.
	m_energy -= metabolic_energy_decay(world) + static_cast<float>(m_extra_neurons)
		* std::max(0.0f, world.get_config().energy_per_extra_neuron);
	learn_from_energy_reward(world, m_energy - m_previous_tick_energy);
	// Credit the last sampled action before updating either policy.
	if(m_gradient_accumulation_step >= BATCH_SIZE)
	{
		m_brain.apply_and_clear_gradients(m_learning_rate, BATCH_SIZE);
		m_state_brain.apply_and_clear_gradients(m_learning_rate, BATCH_SIZE);
		m_gradient_accumulation_step = 0;
	}
	m_energy_trend = 0.95f * m_energy_trend + 0.05f * (m_energy - m_previous_tick_energy);
	m_previous_tick_energy = m_energy;
	if(isDead()) return false;

	m_prev_transform = m_transform;
// 	m_teachers_enabled = world.get_config().teachers_enabled;
// 	if(!m_teachers_enabled) m_autonomy = 1.0f;
// 	else if(m_age > static_cast<int>(world.get_config().state_teacher_ticks)
// 		&& world.get_config().state_autonomy_ramp_ticks > 0)
// 	{
// 		m_autonomy = std::min(1.0f, m_autonomy
// 			+ 1.0f / static_cast<float>(world.get_config().state_autonomy_ramp_ticks));
// 	}
// 	std::vector<float>& perception_vector = perceive(world);
// 	perception_vector[perception::AUTONOMY] = m_autonomy;
// 	const State teacher_state = m_teachers_enabled ? update_state_transitions(world) : m_state;
// 	m_state = teacher_state;
// 	std::fill(perception_vector.begin() + perception::STATE_ONE_HOT,
// 		perception_vector.begin() + perception::STATE_ONE_HOT + NUM_STATES, 0.0f);
// 	perception_vector[perception::STATE_ONE_HOT + static_cast<std::size_t>(m_state)] = 1.0f;
// 	prepare_brain_target(perception_vector);
// 	prepare_state_input(world);
// 	const State selected_state = select_state(world, teacher_state);
// 	if(selected_state != teacher_state)
// 	{
// 		m_state = selected_state;
// 		std::fill(perception_vector.begin() + perception::STATE_ONE_HOT,
// 			perception_vector.begin() + perception::STATE_ONE_HOT + NUM_STATES, 0.0f);
// 		perception_vector[perception::STATE_ONE_HOT + static_cast<std::size_t>(m_state)] = 1.0f;
// 		prepare_brain_target(perception_vector);
// 	}
// 	if(m_teachers_enabled) train_state_brain(teacher_state);

	// Supervised teachers retired. Both species now use self-supervised sensory
	// feedback and energy-based reinforcement. The old goal
	// slots stay zero because perceive() clears the entire sensor buffer.
	m_autonomy = 1.0f;
	auto& perception_vector = perceive(world);
	prepare_state_input(world);
	m_state = select_state(world);
	perception_vector[perception::STATE_ONE_HOT + static_cast<std::size_t>(m_state)] = 1.0f;
	prepare_movement_input(world);
	m_movement_pending = true;
	return true;
}

// void Agent::train_movement()
// {
// 	// Predators have no supervised movement target. Their previous stochastic
// 	// action is credited on the next tick from the generic energy outcome.
// 	if(m_movement_pending && has_movement_teacher_target())
// 		m_brain.train_step(m_movement_input, m_movement_target, ROTATION_WEIGHT);
// }

float Agent::satiation_energy() const
{
	const float reproduction_energy = (m_type == AgentType::PREDATOR)
		? PREDATOR_ENERGY_TO_REPRODUCE : FEEDER_ENERGY_TO_REPRODUCE;
	return reproduction_energy * SATIATION_RESERVE_MULTIPLIER;
}

float Agent::hunger() const
{
	return std::clamp(1.0f - m_energy / satiation_energy(), 0.0f, 1.0f);
}

bool Agent::accepts_plant(glm::vec2 taste)
{
	return std::bernoulli_distribution(food_policy.probability(taste))(m_rng);
}

bool Agent::sees(glm::vec3 offset) const
{
	const float distance_sq = glm::length2(offset);
	if(distance_sq < 1.0f) return true;
	const float dot = glm::dot(glm::normalize(glm::vec3(m_transform[2])), offset);
	return dot >= 0.0f || dot * dot <= 0.75f * distance_sq;
}

void Agent::consume_food_energy(float amount, BirthMode birth, float capacity)
{
	if(amount <= 0.0f)
	{
		m_energy += amount;
		return;
	}
	// Apply the same digestive constraint before dividing usable energy
	// between the adult and offspring. A birth never resets intake load.
	float penalty = 0;
	if(capacity > 0)
	{
		const float accepted = std::min(amount, std::max(0.0f, capacity - m_intake_load));
		m_intake_load += accepted;
		penalty = OVEREATING_EXCESS_PENALTY * (amount - accepted);
		m_life.overload_cost += penalty;
		amount = accepted;
	}
	m_energy += amount;
	const float reserve = satiation_energy();
	if(m_energy > reserve)
	{
		float excess = m_energy - reserve;
		if(birth == BirthMode::SURPLUS)
		{
			// Commit surplus once. Credit the meal before the transfer, never
			// the later birth. Unused excess still incurs the digestion cost.
			const float saved = std::min(excess, newborn_energy() - m_offspring_reserve);
			m_offspring_reserve += saved;
			m_previous_tick_energy -= saved;
			excess -= saved;
		}
		m_energy = reserve - OVEREATING_EXCESS_PENALTY * excess;
	}
	m_energy -= penalty;
}

float Agent::metabolic_energy_decay(const Simulation& world)
{
	if(m_type == AgentType::PREDATOR) return std::max(0.0f, world.get_config().predator_basal_cost);
	const SimulationConfig& config = world.get_config();
	const std::size_t neighbour_cap = config.feeder_group_energy_neighbor_cap;
	if(config.feeder_group_max_energy_saving <= 0.0f || neighbour_cap == 0
		|| config.feeder_group_energy_radius <= 0.0f) return FEEDER_ENERGY_DECAY;

	// This is an environmental heat-sharing effect, not a behaviour rule. Close
	// neighbours contribute more warmth and the total saving is deliberately capped.
	const glm::vec3 agent_pos = m_transform[3];
	const float radius = config.feeder_group_energy_radius;
	const float radius_sq = radius * radius;
	float warmth = 0.0f;
	m_group_neighbour_scratch.clear();
	world.m_feeder_grid.visit(agent_pos, radius, [&](const std::size_t i) {
		const Agent& other = world.m_agents[i];
		if(&other == this) return;
		if(std::find(m_group_neighbour_scratch.begin(), m_group_neighbour_scratch.end(), i)
			!= m_group_neighbour_scratch.end()) return;
		const float dist_sq = glm::length2(glm::vec3(world.sensed_agent_transform(i)[3]) - agent_pos);
		if(dist_sq >= radius_sq) return;
		m_group_neighbour_scratch.push_back(i);
		warmth += 1.0f - std::sqrt(dist_sq / radius_sq);
	});
	const float capped_warmth = std::min(warmth, static_cast<float>(neighbour_cap));
	const float saving = config.feeder_group_max_energy_saving
		* capped_warmth / static_cast<float>(neighbour_cap);
	return FEEDER_ENERGY_DECAY * (1.0f - saving);
}

void Agent::clear_policy_credit()
{
	m_policy_action_pending = false;
	m_movement_action_pending = false;
	m_visual_motion.discard_pending();
	m_opponent_motion.discard_pending();
	m_state_brain.clear_policy_trace();
	m_brain.clear_policy_trace();
}

void Agent::learn_from_energy_reward(const Simulation& world, const float energy_delta)
{
	const SimulationConfig& config = world.get_config();
	const float normalization = std::max(config.energy_reward_normalization, 1e-6f);
	m_last_energy_reward = std::clamp(energy_delta / normalization, -1.0f, 1.0f);
	m_last_energy_advantage = std::clamp(
		m_last_energy_reward - m_energy_reward_baseline, -1.0f, 1.0f);
	const float baseline_decay = std::clamp(config.energy_reward_baseline_decay, 0.0f, 0.9999f);
	m_energy_reward_baseline = baseline_decay * m_energy_reward_baseline
		+ (1.0f - baseline_decay) * m_last_energy_reward;

	m_visual_motion.credit(m_last_energy_reward);
	m_opponent_motion.credit(m_last_energy_reward,
		m_type == AgentType::FEEDER ? config.feeder_window : config.predator_window,
		config.incremental_opponent, config.energy_trace_decay);
	const float decay = std::clamp(config.energy_trace_decay, 0.0f, 0.9999f);
	if(config.energy_reward_learning)
	{
		m_state_brain.credit_policy_trace(m_previous_policy_input, m_previous_policy_action,
			m_policy_action_pending, m_last_energy_advantage * config.energy_reward_learning_rate, decay);
	}
	if(config.energy_reward_learning && m_movement_action_pending)
	{
		// Measure only credit actually sent to the autonomous motor policy.
		++m_life.motor_credits;
		if(m_last_energy_advantage > 0)
		{
			++m_life.positive_credits;
			m_life.positive_advantage += m_last_energy_advantage;
		}
		else m_life.negative_advantage += m_last_energy_advantage;
		// Recreate the exact command + transform input that produced the action.
		// The brain's present hidden state is restored immediately afterwards.
		const glm::mat4 present_state = m_brain.get_state();
		m_brain.set_state(m_previous_movement_state);
		m_brain.policy_gradient_step(m_previous_movement_input, m_previous_movement_action,
			config.movement_policy_translation_stddev, config.movement_policy_rotation_stddev,
			m_last_energy_advantage * config.energy_reward_learning_rate, decay);
		m_brain.set_state(present_state);
	}
	m_policy_action_pending = false;
	m_movement_action_pending = false;
}

void Agent::finish_update(const Simulation& world, bool defer_cost)
{
	if(!m_movement_pending) return;
	// if(!has_movement_teacher_target())
	{
		m_previous_movement_input = m_movement_input;
		m_previous_movement_state = m_transform;
		const auto mode = world.get_config().visual_motion;
		glm::vec3 bias(0);
		if(m_type == AgentType::FEEDER && mode != VisualMotionMode::OFF)
		{
			const auto i = perception::PLANT_VISUAL;
			const auto j = perception::FOOD_DIRECTION;
			const float gain = m_visual_motion.begin_step({m_movement_input[i], m_movement_input[i+1]},
				mode == VisualMotionMode::LEARN && world.get_config().energy_reward_learning);
			bias = gain * glm::vec3(m_movement_input[j], m_movement_input[j+1], m_movement_input[j+2]);
		}
		const auto opponent = world.get_config().opponent_motion;
		if(opponent != VisualMotionMode::OFF)
		{
			const auto j = perception::THREAT_DIRECTION;
			const float gain = m_opponent_motion.begin_opponent_step(m_opponent_visible,
				opponent == VisualMotionMode::LEARN && world.get_config().energy_reward_learning);
			bias += gain * glm::vec3(m_movement_input[j], m_movement_input[j+1], m_movement_input[j+2]);
		}
		m_transform = m_brain.process_policy_step(m_movement_input, MAX_SPEED,
			world.get_config().movement_policy_translation_stddev,
			world.get_config().movement_policy_rotation_stddev, m_rng, m_previous_movement_action, bias);
		m_movement_action_pending = world.get_config().energy_reward_learning;
	}
	// else m_transform = m_brain.process_step(m_movement_input, MAX_SPEED);

	angular_motion::advance(m_prev_transform, m_transform, m_angular_velocity, world.get_config());
	m_gradient_accumulation_step++;

	glm::vec3 current_pos = m_transform[3];
	const auto& config = world.get_config();
	const float capacity = linear_motion::endurance(config, m_type == AgentType::PREDATOR);
	const float available = linear_motion::thrust_fraction(m_fatigue, m_energy, capacity);
	if(m_opponent_visible) m_life.visible_thrust_fraction += available;
	const glm::vec3 origin = m_prev_transform[3];
	const auto request = available * (current_pos - origin);
	if(config.thrust_cost)
		m_thrust_units = linear_motion::thrust_units(request, MAX_SPEED, config);
	if(config.linear_inertia)
	{
		// m_velocity comes from the last clamped displacement, so no
		// outward speed accumulates while the agent pushes against a wall.
		current_pos = origin + linear_motion::advance(m_velocity * MAX_SPEED,
			request, MAX_SPEED, config);
	}
	else if(available < 1.f) current_pos = origin + request;
	const float half_world_size = world.m_world_size / 2.0f;
	current_pos.x = std::clamp(current_pos.x, -half_world_size, half_world_size);
	current_pos.y = std::clamp(current_pos.y, -half_world_size, half_world_size);
	current_pos.z = std::clamp(current_pos.z, -half_world_size, half_world_size);
	m_transform[3] = glm::vec4(current_pos, 1.0f);
	if(config.swim_cost && !config.thrust_cost)
		m_precontact_speed = glm::distance(current_pos, glm::vec3(m_prev_transform[3]));
	if(!defer_cost) settle_motion(world);
}

void Agent::settle_motion(const Simulation& world)
{
	if(!m_movement_pending) return;
	const glm::vec3 current_pos = m_transform[3];
	const auto& config = world.get_config();
	const float multiplier = m_type == AgentType::PREDATOR ? config.predator_movement_multiplier : 1.0f;
	float units = m_thrust_units;
	if(!config.thrust_cost)
	{
		// Historical controls bill distance or work after wall and contact resolution.
		const float distance = glm::distance(current_pos, glm::vec3(m_prev_transform[3]));
		units = config.swim_cost ? linear_motion::swim_units(glm::length(m_velocity) * MAX_SPEED,
			std::min(m_precontact_speed, distance)) : distance;
	}
	const float cost = std::max(0.0f, config.movement_energy_cost_per_unit) * multiplier * units;
	m_energy -= cost;
	m_life.propulsion += cost;
	if(m_opponent_visible) m_life.visible_propulsion += cost;
	const float capacity = linear_motion::endurance(config, m_type == AgentType::PREDATOR);
	m_fatigue = linear_motion::fatigue_after(m_fatigue, cost, capacity,
		config.shared_endurance > 0 ? 0.01f : 0.04f);
	m_brain.set_state(m_transform);

	const float max_energy = (m_type == AgentType::PREDATOR) ? PREDATOR_ENERGY_TO_REPRODUCE : FEEDER_ENERGY_TO_REPRODUCE;
	const float energy_factor = std::clamp(m_energy / max_energy, 0.1f, 1.0f);
	m_color = m_base_color * energy_factor;
	m_movement_pending = false;
}

namespace
{
	float visual_radius(const Simulation& world, float limit)
	{
		return std::max(0.0f, std::min(limit, world.m_world_size * 0.5f));
	}
}

// Preserve world-space observations for state selection and diagnostics.
// The motor outputs are body-local, so express observations in that same frame.
void Agent::prepare_movement_input(const Simulation& world)
{
	const auto& config = world.get_config();
	m_movement_input = m_perception;
	const auto inverse = glm::conjugate(glm::normalize(glm::quat_cast(glm::mat3(m_transform))));
	for(const auto index : {perception::FOOD_DIRECTION, perception::THREAT_DIRECTION,
		perception::FRIEND_DIRECTION, perception::SCENT_DIRECTION, perception::SOUND_DIRECTION,
		perception::BOUNDARY_DIRECTION, perception::VELOCITY, perception::GOAL_DIRECTION,
		perception::MEAL_OFFSET})
	{
		const auto local = inverse * glm::vec3(m_perception[index], m_perception[index + 1], m_perception[index + 2]);
		m_movement_input[index] = local.x;
		m_movement_input[index + 1] = local.y;
		m_movement_input[index + 2] = local.z;
	}
	// Heading remains an absolute compass reading. Keep the physical pose in
	// world units, scaling only the copy used as neural input.
	m_movement_input[perception::FOOD_DISTANCE] /= std::max(visual_radius(world, config.food_vision_radius), 1e-6f);
	m_movement_input[perception::THREAT_DISTANCE] /= std::max(visual_radius(world, config.opponent_vision_radius), 1e-6f);
	m_movement_input[perception::FRIEND_DISTANCE] /= std::sqrt(FRIEND_DETECTION_RADIUS_SQ);
	m_brain.set_position_scale(1.0f / std::max(world.m_world_size * 0.5f, 1e-6f));
}

void Agent::remember_meal(glm::vec3 position, float outcome)
{
	m_meal_position = position;
	m_meal_outcome = outcome;
	m_meal_ticks = MEAL_MEMORY_TICKS;
}

// Gathers sensory information in a small number of spatial-grid visits. Vision
// covers a wide 300-degree field; scent and hearing remain omnidirectional.
std::vector<float>& Agent::perceive(const Simulation& world)
{
	m_food_pos = glm::vec3(0.0f);
	m_threat_pos = glm::vec3(0.0f);
	auto& values = m_perception;
	std::fill(values.begin(), values.end(), 0.0f);

	const glm::vec3 agent_pos = m_transform[3];
	const glm::vec3 agent_fwd = glm::normalize(glm::vec3(m_transform[2]));
	const auto& config = world.get_config();
	const float detection_radius = visual_radius(world, config.opponent_vision_radius);
	const float food_radius = visual_radius(world, config.food_vision_radius);
	const float scent_radius = std::max(0.0f, config.scent_radius);
	const float hearing_radius = std::max(0.0f, config.hearing_radius);
	const float detection_radius_sq = detection_radius * detection_radius;
	glm::vec3 closest_food_pos(0.0f);
	glm::vec3 closest_follow_pos(0.0f);
	glm::vec3 closest_threat_pos(0.0f);
	float min_food_dist_sq = std::numeric_limits<float>::max();
	float min_follow_dist_sq = FRIEND_DETECTION_RADIUS_SQ;
	float min_threat_dist_sq = std::numeric_limits<float>::max();
	m_found_threat = false;
	m_opponent_visible = false;
	bool found_follow = false;
	m_found_food = false;
	float friendly_agent_count = 0.0f;
	float hostile_agent_count = 0.0f;
	float food_density_count = 0.0f;
	glm::vec3 strongest_scent_dir(0.0f);
	float max_scent_intensity = 0.0f;

	// One food visit gathers the nearest visible target, local density, and the
	// strongest scent instead of scanning the same cells again for each sense.
	const SpatialGrid& target_food_grid =
		(m_type == AgentType::FEEDER) ? world.m_vegetable_grid : world.m_meat_grid;
	target_food_grid.visit(agent_pos, std::max({food_radius, scent_radius, std::sqrt(FOOD_DENSITY_RADIUS_SQ)}), [&](const std::size_t i) {
		const Food& food = world.m_food[i];
		const glm::vec3 offset = food.position - agent_pos;
		const float dist_sq = glm::length2(offset);
		if(dist_sq < FOOD_DENSITY_RADIUS_SQ) ++food_density_count;
		if(dist_sq < scent_radius * scent_radius)
		{
			const float intensity = 1.0f / (dist_sq + 1.0f);
			if(intensity > max_scent_intensity)
			{
				max_scent_intensity = intensity;
				strongest_scent_dir = offset;
				if(m_type == AgentType::FEEDER)
				{
					const auto odor = world.plant_odor(food, dist_sq);
					values[perception::PLANT_ODOR] = odor.x;
					values[perception::PLANT_ODOR + 1] = odor.y;
				}
			}
		}
		if(dist_sq < food_radius * food_radius && dist_sq < min_food_dist_sq && sees(offset))
		{
			min_food_dist_sq = dist_sq;
			closest_food_pos = food.position;
			if(m_type == AgentType::FEEDER)
			{
				const auto visual = world.plant_visual(food);
				values[perception::PLANT_VISUAL] = visual.x;
				values[perception::PLANT_VISUAL + 1] = visual.y;
			}
			m_found_food = true;
		}
	});

	if(m_type == AgentType::FEEDER)
	{
		world.m_predator_grid.visit(agent_pos, std::max(detection_radius, std::sqrt(DENSITY_RADIUS_SQ)), [&](const std::size_t i) {
			const glm::vec3 other_pos = world.sensed_agent_transform(i)[3];
			const glm::vec3 offset = other_pos - agent_pos;
			const float dist_sq = glm::length2(offset);
			if(dist_sq < DENSITY_RADIUS_SQ) ++hostile_agent_count;
			if(dist_sq < detection_radius_sq && dist_sq < min_threat_dist_sq && sees(offset))
			{
				min_threat_dist_sq = dist_sq;
				closest_threat_pos = other_pos;
				m_opponent_visible = true;
				m_found_threat = true;
			}
		});
	}
	else
	{
		glm::vec3 closest_feeder_prey_pos(0.0f);
		float min_feeder_prey_dist_sq = std::numeric_limits<float>::max();
		bool found_feeder_prey = false;

		// Prey vision and prey scent share one feeder-grid visit.
		world.m_feeder_grid.visit(agent_pos, std::max(detection_radius, scent_radius), [&](const std::size_t i) {
			const Agent& other = world.m_agents[i];
			if(&other == this) return;
			const glm::vec3 other_pos = world.sensed_agent_transform(i)[3];
			const glm::vec3 offset = other_pos - agent_pos;
			const float dist_sq = glm::length2(offset);
			if(dist_sq < scent_radius * scent_radius)
			{
				const float intensity = 1.5f / (dist_sq + 1.0f);
				if(intensity > max_scent_intensity)
				{
					max_scent_intensity = intensity;
					strongest_scent_dir = offset;
				}
			}
			if(dist_sq < detection_radius_sq && dist_sq < min_feeder_prey_dist_sq && sees(offset))
			{
				min_feeder_prey_dist_sq = dist_sq;
				closest_feeder_prey_pos = other_pos;
				found_feeder_prey = true;
			}
		});
		if(found_feeder_prey)
		{
			closest_threat_pos = closest_feeder_prey_pos;
			m_opponent_visible = true;
			min_threat_dist_sq = min_feeder_prey_dist_sq;
			m_found_threat = true;
		}
	}

	const auto& friends = m_type == AgentType::FEEDER ? world.m_feeder_grid : world.m_predator_grid;
	friends.visit(agent_pos, std::sqrt(FRIEND_DETECTION_RADIUS_SQ), [&](const std::size_t i) {
		const Agent& other = world.m_agents[i];
		if(&other == this) return;
		const glm::vec3 other_pos = world.sensed_agent_transform(i)[3];
		const glm::vec3 offset = other_pos - agent_pos;
		const float dist_sq = glm::length2(offset);
		if(dist_sq < DENSITY_RADIUS_SQ) ++friendly_agent_count;
		if(dist_sq < min_follow_dist_sq && sees(offset))
		{
			min_follow_dist_sq = dist_sq;
			closest_follow_pos = other_pos;
			found_follow = true;
		}
	});

	if(m_found_food) m_food_pos = closest_food_pos;
	if(m_found_threat) m_threat_pos = closest_threat_pos;

	if(m_found_food)
	{
		glm::vec3 direction = closest_food_pos - agent_pos;
		if(glm::length2(direction) > 1e-6f) direction = glm::normalize(direction);
		else direction = glm::vec3(0.0f);
		values[perception::FOOD_DIRECTION] = direction.x;
		values[perception::FOOD_DIRECTION + 1] = direction.y;
		values[perception::FOOD_DIRECTION + 2] = direction.z;
		values[perception::FOOD_DISTANCE] = std::sqrt(min_food_dist_sq);
	}
	if(m_found_threat)
	{
		glm::vec3 direction = closest_threat_pos - agent_pos;
		if(glm::length2(direction) > 1e-6f) direction = glm::normalize(direction);
		else direction = glm::vec3(0.0f);
		values[perception::THREAT_DIRECTION] = direction.x;
		values[perception::THREAT_DIRECTION + 1] = direction.y;
		values[perception::THREAT_DIRECTION + 2] = direction.z;
		values[perception::THREAT_DISTANCE] = std::sqrt(min_threat_dist_sq);
		values[perception::THREAT_PROXIMITY] = 1.0f - std::clamp(
			values[perception::THREAT_DISTANCE] / detection_radius, 0.0f, 1.0f);
	}
	if(found_follow)
	{
		glm::vec3 direction = closest_follow_pos - agent_pos;
		if(glm::length2(direction) > 1e-6f) direction = glm::normalize(direction);
		else direction = glm::vec3(0.0f);
		values[perception::FRIEND_DIRECTION] = direction.x;
		values[perception::FRIEND_DIRECTION + 1] = direction.y;
		values[perception::FRIEND_DIRECTION + 2] = direction.z;
		values[perception::FRIEND_DISTANCE] = std::sqrt(min_follow_dist_sq);
	}
	if(max_scent_intensity > 0.0f)
	{
		if(glm::length2(strongest_scent_dir) > 1e-6f) strongest_scent_dir = glm::normalize(strongest_scent_dir);
		values[perception::SCENT_DIRECTION] = strongest_scent_dir.x;
		values[perception::SCENT_DIRECTION + 1] = strongest_scent_dir.y;
		values[perception::SCENT_DIRECTION + 2] = strongest_scent_dir.z;
		values[perception::SCENT_INTENSITY] = std::min(max_scent_intensity, 1.0f);
	}

	glm::vec3 loudest_sound_dir(0.0f);
	float max_sound_intensity = 0.0f;
	// A bite has a distinct timbre for feeders. Keep the nearest alarm
	// audible over ordinary feeding sounds, even if the victim died.
	bool alarm = false;
	std::size_t selected = world.m_audible_sound_events.size();
	world.m_sound_grid.visit(agent_pos, hearing_radius, [&](std::size_t i) {
		const auto& sound = world.m_audible_sound_events[i];
		const glm::vec3 offset = sound.position - agent_pos;
		const float dist_sq = glm::length2(offset);
		if(dist_sq >= hearing_radius * hearing_radius) return;
		const bool distress = sound.distress && m_type == AgentType::FEEDER;
		if(alarm && !distress) return;
		const float intensity = sound.intensity / (dist_sq + 1.0f);
		if(distress != alarm || intensity > max_sound_intensity ||
			(intensity == max_sound_intensity && i < selected))
		{
			selected = i;
			alarm = distress;
			max_sound_intensity = intensity;
			loudest_sound_dir = offset;
		}
	});
	if(alarm) ++m_life.alert_ticks;
	if(max_sound_intensity > 0.0f)
	{
		if(glm::length2(loudest_sound_dir) > 1e-6f) loudest_sound_dir = glm::normalize(loudest_sound_dir);
		values[perception::SOUND_DIRECTION] = loudest_sound_dir.x;
		values[perception::SOUND_DIRECTION + 1] = loudest_sound_dir.y;
		values[perception::SOUND_DIRECTION + 2] = loudest_sound_dir.z;
		values[perception::SOUND_INTENSITY] = (alarm ? -1.f : 1.f) * std::min(max_sound_intensity, 1.0f);
	}

	glm::vec3 boundary_avoidance(0.0f);
	const float half_world_size = world.m_world_size / 2.0f;
	if(agent_pos.x > half_world_size - BOUNDARY_THRESHOLD) boundary_avoidance.x -= 1.0f;
	if(agent_pos.x < -half_world_size + BOUNDARY_THRESHOLD) boundary_avoidance.x += 1.0f;
	if(agent_pos.y > half_world_size - BOUNDARY_THRESHOLD) boundary_avoidance.y -= 1.0f;
	if(agent_pos.y < -half_world_size + BOUNDARY_THRESHOLD) boundary_avoidance.y += 1.0f;
	if(agent_pos.z > half_world_size - BOUNDARY_THRESHOLD) boundary_avoidance.z -= 1.0f;
	if(agent_pos.z < -half_world_size + BOUNDARY_THRESHOLD) boundary_avoidance.z += 1.0f;
	if(glm::length2(boundary_avoidance) > 1e-6f) boundary_avoidance = glm::normalize(boundary_avoidance);
	values[perception::BOUNDARY_DIRECTION] = boundary_avoidance.x;
	values[perception::BOUNDARY_DIRECTION + 1] = boundary_avoidance.y;
	values[perception::BOUNDARY_DIRECTION + 2] = boundary_avoidance.z;

	const float nearest_boundary = std::min({
		half_world_size - agent_pos.x, half_world_size + agent_pos.x,
		half_world_size - agent_pos.y, half_world_size + agent_pos.y,
		half_world_size - agent_pos.z, half_world_size + agent_pos.z});
	values[perception::BOUNDARY_PROXIMITY] = 1.0f - std::clamp(
		nearest_boundary / BOUNDARY_AWARENESS_DISTANCE, 0.0f, 1.0f);
	values[perception::FRIENDLY_DENSITY] = std::min(friendly_agent_count / 10.0f, 1.0f);
	values[perception::HOSTILE_DENSITY] = std::min(hostile_agent_count / 10.0f, 1.0f);
	values[perception::FOOD_DENSITY] = std::min(food_density_count / 10.0f, 1.0f);

	const float max_energy = (m_type == AgentType::PREDATOR) ? PREDATOR_ENERGY_TO_REPRODUCE : FEEDER_ENERGY_TO_REPRODUCE;
	values[perception::ENERGY] = std::clamp(m_energy / max_energy, 0.0f, 1.0f);
	values[perception::HUNGER] = hunger();
	values[perception::AGE] = static_cast<float>(m_age) / static_cast<float>(MAX_AGE);
	values[perception::VELOCITY] = m_velocity.x;
	values[perception::VELOCITY + 1] = m_velocity.y;
	values[perception::VELOCITY + 2] = m_velocity.z;
	values[perception::HEADING] = agent_fwd.x;
	values[perception::HEADING + 1] = agent_fwd.y;
	values[perception::HEADING + 2] = agent_fwd.z;
	values[perception::ENERGY_TREND] = std::clamp(m_energy_trend, -1.0f, 1.0f);
	if(m_type == AgentType::FEEDER)
	{
		// A novel or absent profile has zero estimated value. Both personal
		// experience and witnessing can change the estimate for future plants.
		const auto estimate = [&](std::size_t channel) {
			return 2.0f * food_policy.probability({values[channel], values[channel + 1]}) - 1.0f;
		};
		values[perception::VISUAL_ESTIMATE] = estimate(perception::PLANT_VISUAL);
		values[perception::ODOR_ESTIMATE] = estimate(perception::PLANT_ODOR);
		if(!config.energy_reward_learning || config.observation_strength <= 0) m_meal_ticks = 0;
		if(m_meal_ticks > 0)
		{
			const float freshness = static_cast<float>(m_meal_ticks--) / MEAL_MEMORY_TICKS;
			const glm::vec3 offset = m_meal_position - agent_pos;
			const float scale = std::max({1.0f, config.scent_radius, glm::length(offset)});
			for(int i = 0; i < 3; ++i)
				values[perception::MEAL_OFFSET + i] = freshness * offset[i] / scale;
			values[perception::MEAL_OUTCOME] = freshness * m_meal_outcome;
		}
	}
	values[perception::AUTONOMY] = m_autonomy;
	return values;
}

// Historical supervised code, retained for reference only.
// Rule-based teacher for the high-level state. The state brain learns from
// // these transitions; richer continuous inputs are appended in train_state_brain().
// Agent::State Agent::update_state_transitions(const Simulation& /* world */)
// {
// 	State next_state;
// 	if(m_type == AgentType::FEEDER)
// 	{
// 		if(m_found_threat) next_state = State::FLEE;
// 		else if(m_energy < FEEDER_ENERGY_TO_REPRODUCE * 0.9f && m_found_food)
// 			next_state = State::HUNT;
// 		else next_state = State::ROAM;
// 	}
// 	else
// 	{
// 		// No prey/meat-dependent state or pursuit lesson for predators. ROAM is a
// 		// neutral initial label; energy outcomes must teach any later HUNT policy.
// 		next_state = State::ROAM;
// 	}
// 	return next_state;
// }

// // Teacher-forcing for feeder movement. Predators return before this function
// // constructs any target and use continuous energy-policy learning instead.
// void Agent::prepare_brain_target(std::vector<float>& perception_vector)
// {
// 	// if(!has_movement_teacher_target())
// 	{
// 		// Do not leak a supervised pursuit/meat goal through teacher-goal input
// 		// channels either. Prey and meat remain available as neutral senses.
// 		std::fill(m_movement_target.begin(), m_movement_target.end(), 0.0f);
// 		for(std::size_t i = 0; i < 3; ++i) perception_vector[perception::GOAL_DIRECTION + i] = 0.0f;
// 		perception_vector[perception::GOAL_ALIGNMENT] = 0.0f;
// 		return;
// 	}

// 	glm::vec3 primary_direction(0.0f);
// 	bool has_target = false;

// 	glm::vec3 agent_pos = m_transform[3];
// 	glm::vec3 agent_fwd = glm::normalize(glm::vec3(m_transform[2]));
// 	float desired_speed = MAX_SPEED * 0.2f;

// 	// Step 1: Determine the ideal PRIMARY direction based on state (the main goal).
// 	switch (m_state) {
// 		case State::HUNT:
// 			desired_speed = MAX_SPEED;
// 			if(m_found_food)
// 			{
// 				const glm::vec3 direction = m_food_pos - agent_pos;
// 				if(glm::length2(direction) > 1e-6f) primary_direction = glm::normalize(direction);
// 			}
// 			has_target = (primary_direction != glm::vec3(0.0f));
// 			break;

// 		case State::FLEE:
// 			desired_speed = MAX_SPEED;
// 			if (m_found_threat) {
// 				// Flee directly away from the threat.
// 				glm::vec3 dir_from_threat = agent_pos - m_threat_pos;
// 				if (glm::length2(dir_from_threat) > 1e-6f) {
// 					primary_direction = glm::normalize(dir_from_threat);
// 				}
// 			}
// 			has_target = (primary_direction != glm::vec3(0.0f));
// 			break;

// 		case State::ROAM:
// 			// Neutral wandering only. Nearby feeders remain visible through the
// 			// friend-direction sensors, but no teacher target steers toward them.
// 			// Grouping can therefore be learned from energy outcomes, not scripted.
// 			desired_speed = MAX_SPEED * 0.4f;
// 			break;

// 		case State::GRAZE:
// 			if(m_found_food)
// 			{
// 				const glm::vec3 direction = m_food_pos - agent_pos;
// 				if(glm::length2(direction) > 1e-6f)
// 				{
// 					primary_direction = glm::normalize(direction);
// 					has_target = true;
// 				}
// 			}
// 			desired_speed = MAX_SPEED * 0.25f;
// 			break;

// 		case State::EXPLORE:
// 			primary_direction = agent_fwd;
// 			has_target = true;
// 			desired_speed = MAX_SPEED * 0.45f;
// 			break;

// 		case State::INVESTIGATE:
// 			primary_direction = glm::vec3(
// 				perception_vector[perception::SCENT_DIRECTION],
// 				perception_vector[perception::SCENT_DIRECTION + 1],
// 				perception_vector[perception::SCENT_DIRECTION + 2]);
// 			has_target = glm::length2(primary_direction) > 1e-6f;
// 			if(has_target) primary_direction = glm::normalize(primary_direction);
// 			desired_speed = MAX_SPEED * 0.55f;
// 			break;

// 		case State::REST:
// 			desired_speed = 0.0f;
// 			break;

// 		case State::IDLE:
// 		default:
// 			// No primary direction.
// 			break;
// 	}

// 	// Step 2: Get the boundary avoidance vector from sensors.
// 	glm::vec3 boundary_avoidance_vec(
// 		perception_vector[perception::BOUNDARY_DIRECTION],
// 		perception_vector[perception::BOUNDARY_DIRECTION + 1],
// 		perception_vector[perception::BOUNDARY_DIRECTION + 2]);
// 	glm::vec3 desired_direction = primary_direction;

// 	// Step 3: Combine the primary goal with boundary avoidance.
// 	// This ensures the agent learns to curve away from walls instead of running into them.
// 	if (glm::length2(boundary_avoidance_vec) > 1e-6f) {
// 		// The weight makes avoidance a stronger influence than the primary goal when near a wall.
// 		desired_direction += boundary_avoidance_vec * 1.5f;
// 	}

// 	// For ROAM, the main goal is to wander away from walls.
// 	if (m_state == State::ROAM && !has_target) {
// 		desired_direction = boundary_avoidance_vec;
// 	}

// 	// Step 4: Normalize the final direction vector.
// 	if (glm::length2(desired_direction) > 1e-6f) {
// 		desired_direction = glm::normalize(desired_direction);
// 		has_target = true; // We now have a valid direction.
// 	} else if (has_target) {
// 		// Fallback in case the vectors perfectly cancel out; just use the primary goal.
// 		desired_direction = primary_direction;
// 		has_target = (glm::length2(desired_direction) > 1e-6f);
// 	}



// 	// --- Calculate Ideal Delta Transform based on the desired direction ---
// 	glm::vec3 desired_translation(0.0f);
// 	glm::quat desired_rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f); // Identity

// 	if (has_target) {
// 		// The ideal translation is to move at max speed in the desired direction.
// 		desired_translation = desired_direction * desired_speed;

// 		// The ideal rotation is to smoothly turn to face the desired direction.
// 		glm::quat target_rot = glm::rotation(agent_fwd, desired_direction);
// 		desired_rotation = glm::slerp(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), target_rot, ROTATION_LERP_FACTOR);
// 	} else {
// 		// For IDLE or ROAM without a target, just move forward slowly.
// 		desired_translation = agent_fwd * desired_speed;
// 	}

// 	// The goal channels describe the exact teacher goal, including boundary
// 	// avoidance, rather than a potentially conflicting independent target.
// 	const glm::vec3 goal_direction = glm::length2(desired_direction) > 1e-6f
// 		? glm::normalize(desired_direction) : agent_fwd;
// 	perception_vector[perception::GOAL_DIRECTION] = goal_direction.x;
// 	perception_vector[perception::GOAL_DIRECTION + 1] = goal_direction.y;
// 	perception_vector[perception::GOAL_DIRECTION + 2] = goal_direction.z;
// 	perception_vector[perception::GOAL_ALIGNMENT] = std::clamp(
// 		glm::dot(agent_fwd, goal_direction), -1.0f, 1.0f);

// 	// --- Create Target Parameter Vector for the RNN ---
// 	// process_step post-multiplies the pose, so both deltas are body-local.
// 	const glm::quat orientation = glm::normalize(glm::quat_cast(glm::mat3(m_transform)));
// 	const glm::quat inverse = glm::conjugate(orientation);
// 	const glm::vec3 local_translation = inverse * desired_translation;
// 	const glm::quat local_rotation = inverse * desired_rotation * orientation;
// 	m_movement_target[0] = local_translation.x;
// 	m_movement_target[1] = local_translation.y;
// 	m_movement_target[2] = local_translation.z;
// 	m_movement_target[3] = local_rotation.x;
// 	m_movement_target[4] = local_rotation.y;
// 	m_movement_target[5] = local_rotation.z;
// 	m_movement_target[6] = local_rotation.w - 1.0f;
// }

// // New function to train the state-selection RNN
void Agent::prepare_state_input(const Simulation& world)
{
	// 1. Create the input vector for the state brain directly in the reused
	//    scratch buffer (three one-hot bin blocks, no per-tick allocations).
	std::vector<float>& input = m_state_input_scratch;
	input.assign(STATE_BRAIN_INPUT_DIM, 0.0f);

	// Use the dynamic detection radius for the binning
	const auto& config = world.get_config();
	const float opponent_radius = visual_radius(world, config.opponent_vision_radius);
	const float food_radius = visual_radius(world, config.food_vision_radius);

	// --- Part A: Energy Input (One-hot encoded bin) ---
	const float max_energy = (m_type == AgentType::PREDATOR) ? PREDATOR_ENERGY_TO_REPRODUCE : FEEDER_ENERGY_TO_REPRODUCE;
	const float energy_ratio = std::clamp(m_energy / max_energy, 0.0f, 1.0f);
	const int energy_bin_index = static_cast<int>(energy_ratio * (NUM_ENERGY_BINS - 0.0001f));
	input[energy_bin_index] = 1.0f;

	// --- Part B: Distance to Enemy Input (One-hot encoded bin) ---
	float distance_to_threat = std::numeric_limits<float>::max();
	if (m_found_threat) {
		distance_to_threat = glm::distance(glm::vec3(m_transform[3]), m_threat_pos);
	}
	const float distance_ratio = std::clamp(distance_to_threat / std::max(opponent_radius, 1e-6f), 0.0f, 1.0f);
	const int distance_bin_index = NUM_ENERGY_BINS + static_cast<int>(distance_ratio * (NUM_DISTANCE_BINS - 0.0001f));
	input[distance_bin_index] = 1.0f;

	// --- Part C: Distance to Food Input (One-hot encoded bin) ---
	float distance_to_food = std::numeric_limits<float>::max();
	if (m_found_food) {
		distance_to_food = glm::distance(glm::vec3(m_transform[3]), m_food_pos);
	}
	const float food_distance_ratio = std::clamp(distance_to_food / std::max(food_radius, 1e-6f), 0.0f, 1.0f);
	const int food_bin_index = NUM_ENERGY_BINS + NUM_DISTANCE_BINS
		+ static_cast<int>(food_distance_ratio * (NUM_FOOD_DISTANCE_BINS - 0.0001f));
	input[food_bin_index] = 1.0f;

	// Compact continuous context added in perception layout v2.
	input[perception::STATE_ENERGY_TREND] = m_perception[perception::ENERGY_TREND];
	input[perception::STATE_FOOD_DENSITY] = m_perception[perception::FOOD_DENSITY];
	input[perception::STATE_BOUNDARY_PROXIMITY] = m_perception[perception::BOUNDARY_PROXIMITY];
	input[perception::STATE_GOAL_ALIGNMENT] = m_perception[perception::GOAL_ALIGNMENT];
	input[perception::STATE_SPEED] = std::clamp(glm::length(m_velocity), 0.0f, 1.0f);
	input[perception::STATE_AUTONOMY] = m_autonomy;
	input[perception::STATE_HUNGER] = m_perception[perception::HUNGER];
	for(std::size_t i = 0; i < 2; ++i)
	{
		input[perception::STATE_PLANT_VISUAL + i] = m_perception[perception::PLANT_VISUAL + i];
		input[perception::STATE_PLANT_ODOR + i] = m_perception[perception::PLANT_ODOR + i];
	}
}

Agent::State Agent::select_state(const Simulation& world)
{
	const auto& probabilities = m_state_brain.advance_state(m_state_input_scratch);
	// if(m_autonomy <= 0.0f) return teacher_state;
	std::uniform_real_distribution<float> choice(0.0f, 1.0f);
	// if(choice(m_rng) >= m_autonomy) return teacher_state;
	// Preserve the autonomous replay stream from before teacher retirement.
	(void)choice(m_rng);
	if(choice(m_rng) < world.get_config().state_exploration_rate)
	{
		std::uniform_int_distribution<std::size_t> explore(0, NUM_STATES - 1);
		return static_cast<State>(explore(m_rng));
	}
	if(world.get_config().energy_reward_learning || world.get_config().sample_frozen_policy)
	{
		// A stochastic policy is essential: REINFORCE cannot discover better states
		// if an argmax policy never tries them. Existing bounded random exploration
		// above remains independent and is not credited as an on-policy action.
		std::discrete_distribution<std::size_t> policy(probabilities.begin(), probabilities.end());
		m_previous_policy_action = policy(m_rng);
		m_previous_policy_input = m_state_input_scratch;
		m_policy_action_pending = world.get_config().energy_reward_learning;
		return static_cast<State>(m_previous_policy_action);
	}
	return static_cast<State>(std::distance(probabilities.begin(),
		std::max_element(probabilities.begin(), probabilities.end())));
}

// void Agent::train_state_brain(const State teacher_state)
// {
// 	m_state_brain.credit_last_action(m_state_input_scratch,
// 		static_cast<std::size_t>(teacher_state), 1.0f - m_autonomy);
// }

float Agent::get_learning_rate() const
{
	return m_learning_rate;
}

size_t Agent::get_state_brain_hidden_dim() const
{
	return m_state_brain_hidden_dim;
}

bool Agent::isDead() const
{
	return m_energy <= 0.0f || m_age > MAX_AGE;
}

bool Agent::canReproduce(BirthMode birth) const {
	if(birth == BirthMode::SURPLUS)
		return !isDead() && m_offspring_reserve >= newborn_energy();
	if (m_type == AgentType::PREDATOR) {
		return m_energy >= PREDATOR_ENERGY_TO_REPRODUCE;
	} else {
		return m_energy >= FEEDER_ENERGY_TO_REPRODUCE;
	}
}

void Agent::restart_trial(const Simulation& world, const glm::mat4& start, std::uint32_t seed)
{
	// As at the start of a normal tick, settle the previous action before
	// resetting energy. A terminal meal must not disappear or reward a reset.
	if(m_gradient_accumulation_step > 0)
	{
		m_energy -= metabolic_energy_decay(world);
		learn_from_energy_reward(world, m_energy - m_previous_tick_energy);
		m_brain.apply_and_clear_gradients(m_learning_rate, m_gradient_accumulation_step);
		m_state_brain.apply_and_clear_gradients(m_learning_rate, m_gradient_accumulation_step);
	}
	Agent fresh(std::move(m_brain), start, m_type, m_learning_rate, -1.0f,
		m_state_brain_hidden_dim, seed, m_brain_tier);
	fresh.m_state_brain = std::move(m_state_brain);
	fresh.m_state_brain.reset_state();
	fresh.clear_policy_credit();
	fresh.food_policy.inherit(food_policy);
	fresh.m_visual_motion.inherit(m_visual_motion);
	fresh.m_opponent_motion.inherit(m_opponent_motion);
	fresh.m_autonomy = m_autonomy;
	*this = std::move(fresh);
}

Agent Agent::reproduce(ResponseMutation mode, BirthMode birth) {
	float child_energy;
	if(birth == BirthMode::SURPLUS)
	{
		if(!canReproduce(birth)) throw std::logic_error("Unfunded birth");
		child_energy = newborn_energy();
		m_offspring_reserve -= child_energy;
	}
	else
	{
		m_energy /= 2.0f;
		child_energy = m_energy;
		m_previous_tick_energy -= child_energy;
	}

	// Create a copy of the parent's brain
	ls3DRNN child_brain = m_brain;

	// Mutate the child's brain
	child_brain.clear_gradients();
	child_brain.mutate(MUTATION_RATE, MUTATION_AMOUNT, m_rng);

	// Child spawns near parent's location with a small random offset to prevent clumping
	glm::mat4 child_transform = m_transform;
    std::uniform_real_distribution<float> offset_dist(-1.0f, 1.0f);
    glm::vec3 offset(offset_dist(m_rng), offset_dist(m_rng), offset_dist(m_rng));
    child_transform = glm::translate(child_transform, offset * 2.0f); // Offset by up to 2 units

	// Create the new agent. Learning rate is randomized by passing -1.
	// Only policy parameters and autonomy carry over from the parent.
	const auto child_seed = m_rng();
	Agent child(std::move(child_brain), child_transform, m_type, -1.0f, child_energy,
		state_hidden_dim(m_brain_tier), child_seed, m_brain_tier);
	
	// Preserve the learned state policy across generations, with the same
	// bounded mutation process used for the movement brain.
	child.m_state_brain = m_state_brain;
	child.m_state_brain.reset_state();
	child.m_state_brain.clear_gradients();
	child.clear_policy_credit();
	child.m_state_brain.mutate(MUTATION_RATE, MUTATION_AMOUNT, m_rng);
	child.m_autonomy = m_autonomy;
	child.food_policy.inherit(food_policy);
	child.m_visual_motion.inherit(m_visual_motion);
	child.m_opponent_motion.inherit(m_opponent_motion);
	if(mode != ResponseMutation::BASELINE)
	{
		// Independent stream leaves the parent's policy and future birth draws intact.
		std::mt19937 mutations(child_seed ^ 0x74ae315bu);
		child.m_opponent_motion.mutate(mode, mutations, true);
		auto& life = child.m_life;
		life.opponent_delta = child.opponent_weight() - opponent_weight();
		life.changed_weights = life.opponent_delta != 0;
		if(m_type == AgentType::FEEDER)
		{
			child.food_policy.mutate(mode, mutations);
			child.m_visual_motion.mutate(mode, mutations, false);
			for(auto delta : {child.food_policy.weights()-food_policy.weights(),
				child.visual_weights()-visual_weights()})
			{
				life.plant_delta += std::abs(delta.x) + std::abs(delta.y);
				life.changed_weights += (delta.x != 0) + (delta.y != 0);
			}
		}
	}
	
	return child;
}

state_checksum::type Agent::checksum() const
{
	auto hash = state_checksum::initial;
	if(m_fatigue != 0) state_checksum::add(hash, m_fatigue);
	if(m_intake_load != 0) state_checksum::add(hash, m_intake_load);
	if(m_offspring_reserve != 0) state_checksum::add(hash, m_offspring_reserve);
	food_policy.checksum(hash);
	m_visual_motion.checksum(hash);
	m_opponent_motion.checksum(hash);
	state_checksum::add(hash, m_brain.checksum());
	state_checksum::add(hash, m_state_brain.checksum());
	state_checksum::add(hash, static_cast<std::uint64_t>(m_meal_ticks));
	if(m_meal_ticks > 0)
		for(float value : {m_meal_position.x, m_meal_position.y, m_meal_position.z, m_meal_outcome})
			state_checksum::add(hash, value);
	for(const glm::mat4* transform : {&m_transform, &m_prev_transform})
	{
		for(int column = 0; column < 4; ++column)
			for(int row = 0; row < 4; ++row)
				state_checksum::add(hash, (*transform)[column][row]);
	}
	for(const float value : {m_energy, m_learning_rate,
		m_angular_velocity.x, m_angular_velocity.y, m_angular_velocity.z,
	m_energy_trend, m_previous_tick_energy, m_velocity.x, m_velocity.y, m_velocity.z, m_autonomy,
		m_last_energy_reward, m_last_energy_advantage, m_energy_reward_baseline})
		state_checksum::add(hash, value);
	state_checksum::add(hash, std::span<const float>(m_previous_policy_input));
	state_checksum::add(hash, m_previous_policy_action);
	state_checksum::add(hash, static_cast<std::uint64_t>(m_policy_action_pending));
	state_checksum::add(hash, std::span<const float>(m_previous_movement_input));
	state_checksum::add(hash, std::span<const float>(m_previous_movement_action));
	for(int column = 0; column < 4; ++column)
		for(int row = 0; row < 4; ++row)
			state_checksum::add(hash, m_previous_movement_state[column][row]);
	state_checksum::add(hash, static_cast<std::uint64_t>(m_movement_action_pending));
	state_checksum::add(hash, static_cast<std::uint64_t>(m_age));
	state_checksum::add(hash, static_cast<std::uint64_t>(m_state));
	state_checksum::add(hash, static_cast<std::uint64_t>(m_type));
	state_checksum::add(hash, static_cast<std::uint64_t>(m_brain_tier));
	state_checksum::add(hash, m_state_brain_hidden_dim);
	state_checksum::add(hash, m_gradient_accumulation_step);
	return hash;
}
