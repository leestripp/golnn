// Unit tests for Agent: lifecycle rules (death thresholds, reproduction,
// energy defaults) and the teacher-imposed state machine, driven through
// the public update() API with hand-placed worlds so behavior is
// deterministic despite the random brains.

#include "Agent.h"
#include "Simulation.h"
#include "test_framework.h"

#include <glm/gtx/transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <cmath>

namespace
{
	// Small fixed brain; the random weights do not matter for these tests
	// because state is chosen from perception BEFORE the movement step.
	Agent make_agent(Agent::AgentType type, const glm::vec3& pos, float energy)
	{
		ls3DRNN brain(Agent::PERCEPTION_VECTOR_SIZE, {4});
		const glm::mat4 transform = glm::translate(glm::mat4(1.0f), pos);
		return Agent(brain, transform, type, 0.05f, energy);
	}
}

TEST_CASE(isDead_tracks_energy_and_age)
{
	Agent feeder = make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 10.0f);
	CHECK(!feeder.isDead());
	feeder.m_energy = 0.0f;
	CHECK(feeder.isDead());
	feeder.m_energy = -1.0f;
	CHECK(feeder.isDead());

	// MAX_AGE (5000) is a strict limit: exactly 5000 is still alive.
	Agent aged = make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 10.0f);
	aged.m_age = 5000;
	CHECK(!aged.isDead());
	aged.m_age = 5001;
	CHECK(aged.isDead());
}

TEST_CASE(canReproduce_uses_type_specific_thresholds)
{
	Agent feeder = make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 109.99f);
	CHECK(!feeder.canReproduce());
	feeder.m_energy = 110.0f; // FEEDER_ENERGY_TO_REPRODUCE
	CHECK(feeder.canReproduce());

	Agent predator = make_agent(Agent::AgentType::PREDATOR, glm::vec3(0.0f), 129.99f);
	CHECK(!predator.canReproduce());
	predator.m_energy = 130.0f; // PREDATOR_ENERGY_TO_REPRODUCE
	CHECK(predator.canReproduce());
}

TEST_CASE(initial_energy_defaults_by_type)
{
	ls3DRNN brain(Agent::PERCEPTION_VECTOR_SIZE, {4});
	const glm::mat4 t = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f));
	Agent feeder(brain, t, Agent::AgentType::FEEDER, 0.05f, -1.0f);
	CHECK_NEAR(feeder.m_energy, 100.0f, 1e-4f);
	Agent predator(brain, t, Agent::AgentType::PREDATOR, 0.05f, -1.0f);
	CHECK_NEAR(predator.m_energy, 150.0f, 1e-4f); // 1.5x the feeder baseline
}

TEST_CASE(catalog_tiers_are_used_and_inherited)
{
	SimulationConfig config;
	config.seed = 44;
	config.worker_count = 1;
	config.brain_tier = BrainTier::MEDIUM;
	Simulation sim(1, 0, 100.0f, config);
	Agent& parent = sim.m_agents.front();
	CHECK(parent.brain_tier() == BrainTier::MEDIUM);
	CHECK(parent.m_brain.get_hidden_layer_dims() == movement_hidden_dims(BrainTier::MEDIUM));
	CHECK(parent.get_state_brain_hidden_dim() == state_hidden_dim(BrainTier::MEDIUM));
	parent.m_energy = 200.0f;
	Agent child = parent.reproduce();
	CHECK(child.brain_tier() == BrainTier::MEDIUM);
	CHECK(child.m_brain.get_hidden_layer_dims() == movement_hidden_dims(BrainTier::MEDIUM));
	CHECK(child.get_state_brain_hidden_dim() == state_hidden_dim(BrainTier::MEDIUM));
}

TEST_CASE(runtime_tier_selection_creates_mixed_population)
{
	SimulationConfig config;
	config.seed = 45;
	config.worker_count = 1;
	config.brain_tier = BrainTier::SMALL;
	config.predator_spawn_probability = 0.0f;
	Simulation sim(1, 0, 100.0f, config);
	sim.set_brain_tier(BrainTier::MEDIUM);
	sim.spawn_new_agents(1);
	sim.set_brain_tier(BrainTier::LARGE);
	sim.spawn_new_agents(1);
	CHECK(sim.m_agents.size() == 3);
	CHECK(sim.m_agents[0].brain_tier() == BrainTier::SMALL);
	CHECK(sim.m_agents[1].brain_tier() == BrainTier::MEDIUM);
	CHECK(sim.m_agents[2].brain_tier() == BrainTier::LARGE);
	sim.tick();
	const EcologyStats stats = sim.ecology_stats();
	CHECK(stats.brain_tier_counts[static_cast<std::size_t>(BrainTier::SMALL)] == 1);
	CHECK(stats.brain_tier_counts[static_cast<std::size_t>(BrainTier::MEDIUM)] == 1);
	CHECK(stats.brain_tier_counts[static_cast<std::size_t>(BrainTier::LARGE)] == 1);
}

TEST_CASE(hunger_sensor_tracks_energy_deficit_for_both_agent_types)
{
	Agent predator = make_agent(Agent::AgentType::PREDATOR, glm::vec3(0.0f), 150.0f);
	CHECK_NEAR(predator.satiation_energy(), 195.0f, 1e-5f);
	CHECK_NEAR(predator.hunger(), 1.0f - 150.0f / 195.0f, 1e-5f);
	Agent feeder = make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 100.0f);
	CHECK_NEAR(feeder.satiation_energy(), 165.0f, 1e-5f);
	CHECK_NEAR(feeder.hunger(), 1.0f - 100.0f / 165.0f, 1e-5f);
	for(Agent* agent : {&predator, &feeder})
	{
		agent->m_energy = 0.0f;
		CHECK_NEAR(agent->hunger(), 1.0f, 1e-5f);
		agent->m_energy = agent->satiation_energy();
		CHECK_NEAR(agent->hunger(), 0.0f, 1e-5f);
	}
}

TEST_CASE(overeating_wastes_surplus_and_costs_excess_energy_for_both_types)
{
	Agent predator = make_agent(Agent::AgentType::PREDATOR, glm::vec3(0.0f), 195.0f);
	predator.consume_food_energy(50.0f);
	// 50 excess beyond the 195 reserve costs 25%: 195 - 12.5.
	CHECK_NEAR(predator.m_energy, 182.5f, 1e-5f);
	Agent feeder = make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 165.0f);
	feeder.consume_food_energy(50.0f);
	CHECK_NEAR(feeder.m_energy, 152.5f, 1e-5f);
	for(const Agent* agent : {&predator, &feeder}) CHECK(agent->hunger() > 0.0f);

	Agent ordinary_meal = make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 100.0f);
	ordinary_meal.consume_food_energy(50.0f);
	CHECK_NEAR(ordinary_meal.m_energy, 150.0f, 1e-5f); // Below the 165 reserve.
}

TEST_CASE(reproduce_halves_energy_and_preserves_type_and_structure)
{
	Agent parent = make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 200.0f);
	const std::vector<size_t> parent_dims = parent.m_brain.get_hidden_layer_dims();

	Agent child = parent.reproduce();

	CHECK_NEAR(parent.m_energy, 100.0f, 1e-4f);
	CHECK_NEAR(child.m_energy, 100.0f, 1e-4f);
	CHECK(child.m_type == Agent::AgentType::FEEDER);
	CHECK(child.m_age == 0);
	// The child's movement brain is a (mutated) copy of the parent's, so
	// its architecture must match even though the weights differ.
	CHECK(child.m_brain.get_hidden_layer_dims() == parent_dims);
}

TEST_CASE(reproduce_places_child_near_parent)
{
	Agent parent = make_agent(Agent::AgentType::PREDATOR, glm::vec3(10.0f, -5.0f, 2.0f), 200.0f);
	Agent child = parent.reproduce();

	const glm::vec3 p = glm::vec3(parent.m_transform[3]);
	const glm::vec3 c = glm::vec3(child.m_transform[3]);
	// Child spawns within a 2-unit random offset per axis (see Agent::reproduce).
	CHECK(std::fabs(c.x - p.x) <= 2.0f + 1e-4f);
	CHECK(std::fabs(c.y - p.y) <= 2.0f + 1e-4f);
	CHECK(std::fabs(c.z - p.z) <= 2.0f + 1e-4f);
}

TEST_CASE(feeder_flees_predator_over_all_other_priorities)
{
	Simulation sim(0, 0, 100.0f);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 150.0f));
	sim.m_agents.push_back(make_agent(Agent::AgentType::PREDATOR, glm::vec3(5.0f, 0.0f, 0.0f), 100.0f));
	// Food is in range too, so HUNT would win if FLEE did not have priority.
	sim.m_food.push_back({FoodType::VEGETABLE, glm::vec3(3.0f, 0.0f, 0.0f)});
	sim.rebuild_spatial_grids();

	sim.m_agents[0].update(sim);
	CHECK(sim.m_agents[0].m_state == Agent::State::FLEE);
}

TEST_CASE(feeder_hunts_food_when_hungry_and_safe)
{
	Simulation sim(0, 0, 100.0f);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 50.0f));
	sim.m_food.push_back({FoodType::VEGETABLE, glm::vec3(5.0f, 0.0f, 0.0f)});
	sim.rebuild_spatial_grids();

	sim.m_agents[0].update(sim);
	CHECK(sim.m_agents[0].m_state == Agent::State::HUNT);
}

TEST_CASE(feeder_roams_when_safe_and_satiated)
{
	Simulation sim(0, 0, 100.0f);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 150.0f));
	// A visible neighbour supplies sensory input but must not become a follow target.
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f, 5.0f, 0.0f), 150.0f));
	sim.rebuild_spatial_grids();

	sim.m_agents[0].update(sim);
	CHECK(sim.m_agents[0].m_state == Agent::State::ROAM);
	const auto& target = sim.m_agents[0].movement_target();
	CHECK_NEAR(target[1], 0.0f, 1e-5f);
	CHECK(target[2] > 0.0f);
}

TEST_CASE(predators_have_neutral_senses_without_a_pursuit_teacher)
{
	// Case A: a feeder is visible as neutral prey, not as a HUNT/direction lesson.
	Simulation simA(0, 0, 100.0f);
	simA.m_agents.push_back(make_agent(Agent::AgentType::PREDATOR, glm::vec3(0.0f), 100.0f));
	simA.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(5.0f, 0.0f, 0.0f), 80.0f));
	simA.rebuild_spatial_grids();
	Agent& predator = simA.m_agents[0];
	CHECK(predator.prepare_update(simA));
	CHECK(predator.m_state == Agent::State::ROAM);
	CHECK_NEAR(predator.m_perception[perception::THREAT_DIRECTION], 1.0f, 1e-5f);
	for(std::size_t i = 0; i < 3; ++i)
		CHECK(predator.m_perception[perception::GOAL_DIRECTION + i] == 0.0f);
	CHECK(predator.m_perception[perception::GOAL_ALIGNMENT] == 0.0f);
	for(std::size_t i = 0; i < 3; ++i)
		CHECK(predator.movement_input()[perception::GOAL_DIRECTION + i] == 0.0f);
	CHECK_NEAR(predator.movement_input()[perception::THREAT_DISTANCE], 5.0f / 15, 1e-5f);
	for(const float value : predator.movement_target()) CHECK(value == 0.0f);
	const auto before_teacher_step = predator.m_brain.checksum();
	predator.train_movement();
	CHECK(predator.m_brain.checksum() == before_teacher_step);
	predator.finish_update(simA);
	CHECK(glm::length(glm::vec3(predator.m_transform[3])) <= 1.0f + 1e-5f);

	// Case B: meat direction is also sensed without producing a teacher goal.
	Simulation simB(0, 0, 100.0f);
	simB.m_agents.push_back(make_agent(Agent::AgentType::PREDATOR, glm::vec3(0.0f), 50.0f));
	simB.m_food.push_back({FoodType::MEAT, glm::vec3(5.0f, 0.0f, 0.0f)});
	simB.rebuild_spatial_grids();
	simB.m_agents[0].update(simB);
	CHECK(simB.m_agents[0].m_state == Agent::State::ROAM);
	CHECK_NEAR(simB.m_agents[0].m_perception[perception::FOOD_DIRECTION], 1.0f, 1e-5f);
	CHECK(simB.m_agents[0].m_perception[perception::GOAL_ALIGNMENT] == 0.0f);
	for(const float value : simB.m_agents[0].movement_target()) CHECK(value == 0.0f);

	// Case C: an empty world uses the same neutral initial state.
	Simulation simC(0, 0, 100.0f);
	simC.m_agents.push_back(make_agent(Agent::AgentType::PREDATOR, glm::vec3(0.0f), 200.0f));
	simC.rebuild_spatial_grids();
	simC.m_agents[0].update(simC);
	CHECK(simC.m_agents[0].m_state == Agent::State::ROAM);
}

TEST_CASE(perception_encodes_food_distance_energy_and_state)
{
	Simulation sim(0, 0, 100.0f);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 55.0f));
	sim.m_food.push_back({FoodType::VEGETABLE, glm::vec3(0.0f, 5.0f, 0.0f)});
	sim.rebuild_spatial_grids();

	Agent& feeder = sim.m_agents[0];
	feeder.update(sim);

	CHECK(feeder.m_perception.size() == Agent::PERCEPTION_VECTOR_SIZE);
	// [0-3] closest food: direction +y, distance 5 (captured before movement).
	CHECK_NEAR(feeder.m_perception[1], 1.0f, 1e-3f);
	CHECK_NEAR(feeder.m_perception[3], 5.0f, 1e-3f);
	// [25] energy ratio: 55 / FEEDER_ENERGY_TO_REPRODUCE (110).
	CHECK_NEAR(feeder.m_perception[25], 55.0f / 110.0f, 1e-3f);
	CHECK_NEAR(feeder.m_perception[perception::HUNGER], 1.0f - 55.0f / 165.0f, 1e-3f);
	// Hungry feeder with food available -> HUNT one-hot at index 29.
	CHECK_NEAR(feeder.m_perception[29], 1.0f, 1e-6f);
	CHECK_NEAR(feeder.m_perception[27], 0.0f, 1e-6f);
	CHECK_NEAR(feeder.m_perception[28], 0.0f, 1e-6f);
	CHECK_NEAR(feeder.m_perception[30], 0.0f, 1e-6f);
}

TEST_CASE(perception_v2_tracks_goal_motion_and_compact_state_inputs)
{
	CHECK(perception::VERSION == 5);
	CHECK(Agent::PERCEPTION_VECTOR_SIZE == 55);
	CHECK(Agent::STATE_BRAIN_INPUT_DIM == 23);
	Simulation sim(0, 0, 100.0f);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 55.0f));
	sim.m_food.push_back({FoodType::VEGETABLE, glm::vec3(0.0f, 0.0f, 5.0f)});
	sim.rebuild_spatial_grids();
	Agent& feeder = sim.m_agents[0];
	feeder.m_prev_transform = glm::translate(glm::mat4(1.0f), glm::vec3(-1.0f, 0.0f, 0.0f));
	feeder.update(sim);

	CHECK_NEAR(feeder.m_perception[perception::VELOCITY], 1.0f, 1e-5f);
	CHECK_NEAR(feeder.m_perception[perception::HEADING + 2], 1.0f, 1e-5f);
	CHECK_NEAR(feeder.m_perception[perception::GOAL_DIRECTION + 2], 1.0f, 1e-4f);
	CHECK_NEAR(feeder.m_perception[perception::GOAL_ALIGNMENT], 1.0f, 1e-4f);
	CHECK_NEAR(feeder.m_perception[perception::FOOD_DENSITY], 0.1f, 1e-5f);
	CHECK(feeder.m_perception[perception::ENERGY_TREND] < 0.0f);
	CHECK(feeder.m_state_input_scratch[perception::STATE_GOAL_ALIGNMENT]
		== feeder.m_perception[perception::GOAL_ALIGNMENT]);
	CHECK(feeder.m_state_input_scratch[perception::STATE_FOOD_DENSITY]
		== feeder.m_perception[perception::FOOD_DENSITY]);
	CHECK(feeder.m_state_input_scratch[perception::STATE_HUNGER]
		== feeder.m_perception[perception::HUNGER]);
}

TEST_CASE(vision_has_a_rear_blind_spot_but_scent_is_omnidirectional)
{
	Simulation sim(0, 0, 100.0f);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 50.0f));
	// Identity faces +z; this food is directly behind and outside close range.
	sim.m_food.push_back({FoodType::VEGETABLE, glm::vec3(0.0f, 0.0f, -5.0f)});
	sim.rebuild_spatial_grids();
	Agent& feeder = sim.m_agents[0];
	feeder.update(sim);
	CHECK(feeder.m_perception[perception::FOOD_DISTANCE] == 0.0f);
	CHECK_NEAR(feeder.m_perception[perception::SCENT_DIRECTION + 2], -1.0f, 1e-4f);
	CHECK(feeder.m_perception[perception::SCENT_INTENSITY] > 0.0f);
	CHECK(feeder.m_state == Agent::State::ROAM);
}

TEST_CASE(boundary_proximity_is_continuous_and_normalized)
{
	Simulation sim(0, 0, 100.0f);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(49.5f, 0.0f, 0.0f), 100.0f));
	sim.rebuild_spatial_grids();
	Agent& feeder = sim.m_agents[0];
	feeder.update(sim);
	CHECK_NEAR(feeder.m_perception[perception::BOUNDARY_PROXIMITY], 0.95f, 1e-4f);
	CHECK(feeder.m_perception[perception::BOUNDARY_DIRECTION] < 0.0f);
	CHECK(feeder.m_state_input_scratch[perception::STATE_BOUNDARY_PROXIMITY]
		== feeder.m_perception[perception::BOUNDARY_PROXIMITY]);
}

TEST_CASE(interaction_sounds_are_audible_for_exactly_the_following_tick)
{
	Simulation sim(0, 0, 100.0f);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 100.0f));
	sim.m_sound_events.push_back({glm::vec3(0.0f, 0.0f, 5.0f), 1.0f});
	sim.tick();
	Agent& feeder = sim.m_agents[0];
	CHECK_NEAR(feeder.m_perception[perception::SOUND_DIRECTION + 2], 1.0f, 1e-4f);
	CHECK(feeder.m_perception[perception::SOUND_INTENSITY] > 0.0f);
	sim.tick();
	CHECK(feeder.m_perception[perception::SOUND_INTENSITY] == 0.0f);
}

TEST_CASE(autonomy_ramp_waits_for_the_teacher_phase)
{
	SimulationConfig config;
	config.state_teacher_ticks = 2;
	config.state_autonomy_ramp_ticks = 10;
	config.worker_count = 1;
	Simulation sim(0, 0, 100.0f, config);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 100.0f));
	sim.rebuild_spatial_grids();
	Agent& agent = sim.m_agents[0];
	agent.update(sim);
	agent.update(sim);
	CHECK(agent.m_autonomy == 0.0f);
	agent.update(sim);
	CHECK_NEAR(agent.m_autonomy, 0.1f, 1e-4f);
	CHECK(agent.m_perception[perception::AUTONOMY] == agent.m_autonomy);
	CHECK(agent.m_state_input_scratch[perception::STATE_AUTONOMY] == agent.m_autonomy);
}

TEST_CASE(network_exploration_can_select_all_new_states)
{
	SimulationConfig config;
	config.state_teacher_ticks = 0;
	config.state_autonomy_ramp_ticks = 1;
	config.state_exploration_rate = 1.0f;
	config.worker_count = 1;
	Simulation sim(0, 0, 100.0f, config);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 100.0f));
	sim.rebuild_spatial_grids();
	Agent& agent = sim.m_agents[0];
	agent.m_autonomy = 1.0f;
	std::array<bool, 4> seen{};
	bool rest_has_zero_translation = false;
	for(int i = 0; i < 64; ++i)
	{
		agent.update(sim);
		const auto state = static_cast<std::size_t>(agent.m_state);
		if(state >= 4 && state < 8) seen[state - 4] = true;
		if(agent.m_state == Agent::State::REST)
		{
			const auto& target = agent.movement_target();
			rest_has_zero_translation = rest_has_zero_translation
				|| (std::fabs(target[0]) < 1e-5f && std::fabs(target[1]) < 1e-5f
					&& std::fabs(target[2]) < 1e-5f);
		}
	}
	for(const bool state_seen : seen) CHECK(state_seen);
	CHECK(rest_has_zero_translation);
}

TEST_CASE(reproduction_preserves_autonomy)
{
	Agent parent = make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 200.0f);
	parent.m_autonomy = 0.7f;
	const Agent child = parent.reproduce();
	CHECK_NEAR(child.m_autonomy, 0.7f, 1e-5f);
}


TEST_CASE(close_feeder_groups_slightly_reduce_metabolic_energy_loss)
{
	SimulationConfig config;
	config.movement_energy_cost_per_unit = 0.0f; // Isolate basal thermoregulation.
	config.seed = 94;
	config.worker_count = 1;
	config.food_regrowth_mode = FoodRegrowthMode::FIXED;
	config.food_spawn_amount = 0;
	config.feeder_group_energy_radius = 3.0f;
	config.feeder_group_max_energy_saving = 0.15f;
	config.feeder_group_energy_neighbor_cap = 6;

	Simulation isolated(0, 0, 100.0f, config);
	isolated.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 100.0f));
	Simulation grouped(0, 0, 100.0f, config);
	grouped.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 100.0f));
	for(int i = 0; i < 12; ++i) // Exceeds the cap; saving must remain 15%.
		grouped.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 100.0f));

	isolated.tick();
	grouped.tick();

	const float isolated_loss = 100.0f - isolated.m_agents.front().m_energy;
	const float grouped_loss = 100.0f - grouped.m_agents.front().m_energy;
	CHECK_NEAR(isolated_loss, 0.02f, 1e-5f);
	CHECK(grouped_loss > 0.0f);
	CHECK(grouped_loss < isolated_loss);
	CHECK_NEAR(grouped_loss, isolated_loss * 0.85f, 1e-5f);
}

TEST_CASE(cohesion_metrics_measure_distance_and_grouped_fraction)
{
	SimulationConfig config;
	config.seed = 97;
	config.worker_count = 1;
	config.feeder_group_energy_radius = 3.0f;
	Simulation sim(0, 0, 100.0f, config);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0.0f), 100.0f));
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(2.0f, 0.0f, 0.0f), 100.0f));
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(20.0f, 0.0f, 0.0f), 100.0f));
	sim.rebuild_spatial_grids();

	const EcologyStats stats = sim.ecology_stats();
	CHECK(stats.feeders == 3);
	CHECK(stats.grouped_feeders == 2);
	CHECK_NEAR(stats.grouped_feeder_fraction, 2.0 / 3.0, 1e-6);
	CHECK_NEAR(stats.mean_feeder_nearest_distance, 22.0 / 3.0, 1e-5);
	CHECK_NEAR(stats.feeder_group_radius, 3.0, 1e-6);
}

TEST_CASE(reproduction_preserves_environmental_credit_for_parent_only)
{
	Simulation sim(0, 0, 100.0f);
	auto parent = make_agent(Agent::AgentType::FEEDER, glm::vec3(0), 100);
	parent.consume_food_energy(50);
	auto child = parent.reproduce();
	CHECK_NEAR(parent.m_energy + child.m_energy, 150.0f, 1e-5f);
	CHECK(parent.prepare_update(sim));
	CHECK(child.prepare_update(sim));
	CHECK_NEAR(parent.m_last_energy_reward, 49.98f / 50, 1e-5f);
	CHECK_NEAR(child.m_last_energy_reward, -0.02f / 50, 1e-5f);
}

TEST_CASE(feeder_translation_and_turn_use_body_coordinates)
{
	for(float angle : {-1.2f, 0.6f, 1.2f})
	{
		Simulation sim(0, 0, 100.0f);
		const auto pose = glm::rotate(glm::mat4(1), angle, glm::vec3(0, 1, 0));
		sim.m_agents.emplace_back(ls3DRNN(Agent::PERCEPTION_VECTOR_SIZE, {4}, 42),
			pose, Agent::AgentType::FEEDER, 0.05f, 50.0f);
		const glm::vec3 food(0, 3, 4);
		sim.m_food.push_back({FoodType::VEGETABLE, food});
		sim.rebuild_spatial_grids();
		auto& agent = sim.m_agents.front();
		CHECK(agent.prepare_update(sim));
		const auto& t = agent.movement_target();
		const auto& input = agent.movement_input();
		CHECK_NEAR(agent.m_perception[perception::FOOD_DISTANCE], 5.0f, 1e-5f);
		CHECK_NEAR(input[perception::FOOD_DISTANCE], 5.0f / 25.0f, 1e-5f);
		for(std::size_t i = 0; i < 3; ++i)
		{
			CHECK_NEAR(input[perception::FOOD_DIRECTION + i], t[i], 1e-5f);
			CHECK_NEAR(input[perception::GOAL_DIRECTION + i], t[i], 1e-5f);
			CHECK_NEAR(input[perception::SCENT_DIRECTION + i], t[i], 1e-5f);
		}
		const auto direction = glm::normalize(food);
		CHECK_NEAR(glm::length(glm::mat3(pose) * glm::vec3(t[0], t[1], t[2]) - direction), 0, 1e-5f);
		const glm::quat turn(1 + t[6], t[3], t[4], t[5]);
		const auto forward = glm::mat3(pose) * (turn * glm::vec3(0, 0, 1));
		CHECK(glm::dot(forward, direction) > glm::dot(glm::vec3(pose[2]), direction));
		CHECK_NEAR(glm::dot(forward, glm::cross(glm::vec3(pose[2]), direction)), 0, 1e-5f);
	}
}

TEST_CASE(sampled_control_matches_learning_actions_before_first_weight_update)
{
	SimulationConfig config;
	config.state_teacher_ticks = 0;
	config.state_autonomy_ramp_ticks = 1;
	Simulation learning(0, 0, 100.0f, config);
	config.energy_reward_learning = false;
	config.sample_frozen_policy = true;
	Simulation control(0, 0, 100.0f, config);
	auto actor = make_agent(Agent::AgentType::PREDATOR, glm::vec3(0), 50);
	auto frozen = actor;
	for(int i = 0; i < 30; ++i)
	{
		actor.update(learning);
		frozen.update(control);
		CHECK(actor.m_state == frozen.m_state);
		CHECK(actor.m_transform == frozen.m_transform);
	}
}

TEST_CASE(origin_is_a_valid_food_and_threat_position)
{
	Simulation sim(0, 0, 100.0f);
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0, 0, -4), 50));
	sim.m_food.push_back({FoodType::VEGETABLE, glm::vec3(0)});
	sim.rebuild_spatial_grids();
	CHECK(sim.m_agents.front().prepare_update(sim));
	CHECK(sim.m_agents.front().m_state == Agent::State::HUNT);
	sim.m_agents.push_back(make_agent(Agent::AgentType::PREDATOR, glm::vec3(0), 50));
	sim.rebuild_spatial_grids();
	CHECK(sim.m_agents.front().prepare_update(sim));
	CHECK(sim.m_agents.front().m_state == Agent::State::FLEE);
}

TEST_CASE(local_senses_use_independent_cutoffs_for_both_species)
{
	for(const auto type : {Agent::AgentType::FEEDER, Agent::AgentType::PREDATOR})
	for(float distance : {11.9f, 12.0f, 14.9f, 15.0f, 19.9f, 20.0f, 24.9f, 25.0f})
	{
		SimulationConfig config;
		config.worker_count = 1;
		Simulation sim(0, 0, 100, config);
		const bool feeder = type == Agent::AgentType::FEEDER;
		const glm::vec3 target(0, 0, distance);
		sim.m_agents.push_back(make_agent(type, glm::vec3(0), 50));
		sim.m_agents.push_back(make_agent(feeder ? Agent::AgentType::PREDATOR : Agent::AgentType::FEEDER, target, 50));
		sim.m_food.push_back({feeder ? FoodType::VEGETABLE : FoodType::MEAT, target});
		sim.m_sound_events.push_back({target, 1.0f});
		sim.tick();
		const auto& senses = sim.m_agents.front().m_perception;
		CHECK((senses[perception::THREAT_DISTANCE] > 0) == (distance < 15));
		CHECK((senses[perception::FOOD_DISTANCE] > 0) == (distance < 25));
		CHECK((senses[perception::SCENT_INTENSITY] > 0) == (distance < 12));
		CHECK((senses[perception::SOUND_INTENSITY] > 0) == (distance < 20));
		CHECK_NEAR(senses[perception::THREAT_PROXIMITY], std::max(0.0f, 1 - distance / 15), 1e-5f);
	}
}

TEST_CASE(scent_can_extend_beyond_configured_vision)
{
	SimulationConfig config;
	config.opponent_vision_radius = 3;
	config.food_vision_radius = 3;
	config.scent_radius = 22;
	Simulation sim(0, 0, 100, config);
	sim.m_agents.push_back(make_agent(Agent::AgentType::PREDATOR, glm::vec3(0), 50));
	sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER, glm::vec3(0, 0, 21), 50));
	sim.rebuild_spatial_grids();
	CHECK(sim.m_agents.front().prepare_update(sim));
	const auto& senses = sim.m_agents.front().m_perception;
	CHECK(senses[perception::THREAT_DISTANCE] == 0);
	CHECK(senses[perception::SCENT_INTENSITY] > 0);
}

TEST_MAIN
