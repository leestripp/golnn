#include "Simulation.h"
#include "Perception.h"
#include "test_framework.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

TEST_CASE(adaptive_regrowth_provides_bounded_emergency_vegetation)
{
	SimulationConfig config;
	config.seed = 81;
	config.worker_count = 1;
	config.predator_spawn_probability = 0.0f;
	config.max_food = 20;
	config.emergency_food_spawn = 3;
	config.toxic_vegetation_probability = 1.0f;
	Simulation sim(12, 0, 100.0f, config);
	CHECK(sim.m_food.empty());
	sim.tick();
	const EcologyStats stats = sim.ecology_stats();
	CHECK(stats.feeders == 12);
	CHECK(stats.predators == 0);
	CHECK(stats.vegetables > 0);
	CHECK(stats.vegetables <= 20);
	CHECK(stats.toxic_vegetables == 0);
}

TEST_CASE(toxic_plants_do_not_satisfy_emergency_or_regular_food_targets)
{
	SimulationConfig config;
	config.seed = 81;
	config.worker_count = 1;
	config.predator_spawn_probability = 0;
	config.food_balance_interval_ticks = 1;
	config.toxic_vegetation_probability = 0;
	config.emergency_food_spawn = 2;
	Simulation sim(6, 0, 100.0f, config);
	for(auto& agent : sim.m_agents) agent.m_transform[3] = glm::vec4(49, 49, 49, 1);
	for(int i = 0; i < 6; ++i)
		sim.m_food.push_back({FoodType::TOXIC_VEGETABLE, glm::vec3(0)});
	sim.tick();
	const auto stats = sim.ecology_stats();
	CHECK(stats.toxic_vegetables == 6);
	CHECK(stats.vegetables - stats.toxic_vegetables == 6);

	config.food_balance_interval_ticks = 30;
	Simulation emergency(1, 0, 100.0f, config);
	emergency.m_agents.front().m_transform[3] = glm::vec4(49, 49, 49, 1);
	emergency.m_food.push_back({FoodType::TOXIC_VEGETABLE, glm::vec3(0)});
	emergency.tick();
	CHECK(emergency.ecology_stats().vegetables == 3);
	CHECK(emergency.ecology_stats().toxic_vegetables == 1);
}

TEST_CASE(fixed_regrowth_mode_remains_available)
{
	SimulationConfig config;
	config.seed = 81;
	config.worker_count = 1;
	config.predator_spawn_probability = 0.0f;
	config.food_regrowth_mode = FoodRegrowthMode::FIXED;
	config.food_spawn_interval_ticks = 300;
	config.food_spawn_amount = 0;
	Simulation sim(12, 0, 100.0f, config);
	for(int i = 0; i < 10; ++i) sim.tick();
	CHECK(sim.m_food.empty());
}

TEST_CASE(csv_telemetry_contains_ecology_rows)
{
	const std::filesystem::path path = std::filesystem::temp_directory_path() / "golnn_ecology_test.csv";
	{
		SimulationConfig config;
		config.seed = 19;
		config.worker_count = 1;
		config.telemetry_path = path.string();
		config.telemetry_interval_ticks = 1;
		Simulation sim(10, 10, 50.0f, config);
		sim.tick();
		sim.tick();
	}
	std::ifstream input(path);
	const std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
	CHECK(contents.find("tick,feeders,predators,vegetables,toxic_vegetables,meat") == 0);
	CHECK(contents.find("\n1,") != std::string::npos);
	CHECK(contents.find("\n2,") != std::string::npos);
	std::filesystem::remove(path);
}

TEST_CASE(startup_food_covers_the_cube_then_returns_to_local_propagation)
{
	SimulationConfig config;
	config.worker_count = 1;
	config.seed = 42;
	config.spread_initial_food = true;
	config.max_food = 8;
	config.vegetation_cluster_probability = 1.0f;
	config.vegetation_cluster_radius = 0.0f;
	config.toxic_vegetation_probability = 0.0f;
	Simulation sim(0, 150, 100.0f, config);
	CHECK(sim.m_food.size() == 8);
	unsigned occupied = 0;
	for(const auto& food : sim.m_food)
	{
		const auto p = food.position;
		CHECK(glm::all(glm::lessThanEqual(glm::abs(p), glm::vec3(50.0f))));
		occupied |= 1u << ((p.x >= 0) + 2 * (p.y >= 0) + 4 * (p.z >= 0));
	}
	CHECK(occupied == 255u);
	sim.m_food.resize(1);
	sim.spawn_new_food(1);
	CHECK(sim.m_food[0].position == sim.m_food[1].position);
}

TEST_CASE(vegetation_spread_forms_local_patches)
{
	SimulationConfig config;
	config.worker_count = 1;
	config.max_food = 100;
	config.toxic_vegetation_probability = 0.0f;
	config.vegetation_cluster_probability = 1.0f;
	config.vegetation_cluster_radius = 5.0f;
	Simulation sim(0, 0, 100.0f, config);
	sim.m_food.push_back({FoodType::VEGETABLE, glm::vec3(10.0f, -5.0f, 2.0f)});
	sim.spawn_new_food(40, 0.8f);
	CHECK(sim.m_food.size() == 41);
	bool found_spread = false;
	for(std::size_t i = 1; i < sim.m_food.size(); ++i)
	{
		bool has_local_parent = false;
		for(std::size_t j = 0; j < i; ++j)
		{
			const float distance = glm::distance(sim.m_food[i].position, sim.m_food[j].position);
			has_local_parent = has_local_parent || distance <= 5.0f + 1e-4f;
		}
		CHECK(has_local_parent);
		found_spread = found_spread
			|| glm::distance(sim.m_food[i].position, glm::vec3(10.0f, -5.0f, 2.0f)) > 0.1f;
	}
	CHECK(found_spread);
}


TEST_CASE(vegetation_spawn_probability_controls_toxic_food)
{
	SimulationConfig toxic_config;
	toxic_config.seed = 91;
	toxic_config.worker_count = 1;
	toxic_config.toxic_vegetation_probability = 1.0f;
	Simulation toxic_sim(0, 20, 100.0f, toxic_config);
	const EcologyStats toxic_stats = toxic_sim.ecology_stats();
	CHECK(toxic_stats.vegetables == 20);
	CHECK(toxic_stats.toxic_vegetables == 20);

	SimulationConfig safe_config = toxic_config;
	safe_config.toxic_vegetation_probability = 0.0f;
	Simulation safe_sim(0, 20, 100.0f, safe_config);
	const EcologyStats safe_stats = safe_sim.ecology_stats();
	CHECK(safe_stats.vegetables == 20);
	CHECK(safe_stats.toxic_vegetables == 0);
}

TEST_CASE(vegetation_energy_outcomes_become_generic_rewards)
{
	for(const FoodType type : {FoodType::VEGETABLE, FoodType::TOXIC_VEGETABLE})
	{
		SimulationConfig config;
		config.seed = 92;
		config.worker_count = 1;
		config.predator_spawn_probability = 0.0f;
		config.food_regrowth_mode = FoodRegrowthMode::FIXED;
		config.food_spawn_amount = 0;
		Simulation sim(1, 0, 100.0f, config);
		sim.m_agents.front().m_energy = 40.0f;
		const glm::vec3 agent_pos = sim.m_agents.front().m_transform[3];
		sim.m_food.push_back({type, agent_pos});
		const float energy_before = sim.m_agents.front().m_energy;

		sim.tick();

		CHECK(sim.m_agents.size() == 1);
		if(sim.m_agents.size() != 1) continue;
		const float energy_delta = sim.m_agents.front().m_energy - energy_before;
		const EcologyStats stats = sim.ecology_stats();
		CHECK(stats.total_vegetables_eaten == 1);
		if(type == FoodType::VEGETABLE)
		{
			CHECK(energy_delta > 45.0f);
			CHECK(stats.total_toxic_vegetables_eaten == 0);
		}
		else
		{
			CHECK(energy_delta < -20.0f);
			CHECK(stats.total_toxic_vegetables_eaten == 1);
		}

		// The food interaction happened after the last perception/update phase.
		// On the following tick its energy delta becomes the generic policy reward.
		sim.tick();
		CHECK(sim.m_agents.size() == 1);
		if(sim.m_agents.empty()) continue;
		if(type == FoodType::VEGETABLE) CHECK(sim.m_agents.front().m_last_energy_reward > 0.9f);
		else CHECK(sim.m_agents.front().m_last_energy_reward < -0.45f);
	}
}

TEST_CASE(plant_traits_differ_but_teacher_targets_match)
{
	SimulationConfig config;
	config.seed = 93;
	config.worker_count = 1;
	config.predator_spawn_probability = 0.0f;
	config.food_regrowth_mode = FoodRegrowthMode::FIXED;
	config.food_spawn_amount = 0;
	Simulation safe(1, 0, 100.0f, config);
	Simulation toxic(1, 0, 100.0f, config);
	const glm::vec3 food_pos = glm::vec3(safe.m_agents.front().m_transform[3])
		+ glm::vec3(5.0f, 0.0f, 0.0f);
	safe.m_food.push_back({FoodType::VEGETABLE, food_pos});
	toxic.m_food.push_back({FoodType::TOXIC_VEGETABLE, food_pos});
	safe.rebuild_spatial_grids();
	toxic.rebuild_spatial_grids();

	safe.m_agents.front().update(safe);
	toxic.m_agents.front().update(toxic);

	const auto& a = safe.m_agents.front();
	const auto& b = toxic.m_agents.front();
	CHECK(a.m_perception[perception::PLANT_VISUAL] != b.m_perception[perception::PLANT_VISUAL]);
	CHECK(a.m_perception[perception::PLANT_ODOR] != b.m_perception[perception::PLANT_ODOR]);
	CHECK(a.m_state_input_scratch[perception::STATE_PLANT_VISUAL] != b.m_state_input_scratch[perception::STATE_PLANT_VISUAL]);
	CHECK(a.m_state == b.m_state);
	CHECK(safe.m_agents.front().movement_target() == toxic.m_agents.front().movement_target());
}

TEST_CASE(toxic_vegetation_can_kill_through_generic_energy_loss)
{
	SimulationConfig config;
	config.seed = 95;
	config.worker_count = 1;
	config.movement_energy_cost_per_unit = 0.0f;
	config.predator_spawn_probability = 0.0f;
	config.food_regrowth_mode = FoodRegrowthMode::FIXED;
	config.food_spawn_amount = 0;
	Simulation sim(1, 0, 100.0f, config);
	sim.m_agents.front().m_energy = 10.0f;
	sim.m_food.push_back({FoodType::TOXIC_VEGETABLE, sim.m_agents.front().m_transform[3]});

	sim.tick();

	CHECK(sim.m_agents.empty());
	CHECK(sim.ecology_stats().total_toxic_vegetables_eaten == 1);
}

TEST_CASE(predation_and_meat_consumption_are_counted_as_energy_food_outcomes)
{
	SimulationConfig config;
	config.seed = 95;
	config.worker_count = 1;
	config.movement_energy_cost_per_unit = 0.0f;
	config.food_regrowth_mode = FoodRegrowthMode::FIXED;
	config.food_spawn_amount = 0;
	config.food_lifetime_ticks = 0;
	const auto make_agent = [](const Agent::AgentType type) {
		ls3DRNN brain(Agent::PERCEPTION_VECTOR_SIZE, {4}, 123);
		return Agent(brain, glm::mat4(1.0f), type, 0.05f, 50.0f, 4, 42, BrainTier::CUSTOM);
	};

	Simulation predation(0, 0, 100.0f, config);
	predation.m_agents.push_back(make_agent(Agent::AgentType::PREDATOR));
	predation.m_agents.push_back(make_agent(Agent::AgentType::FEEDER));
	predation.tick();
	CHECK(predation.ecology_stats().total_predation_events == 1);
	CHECK(predation.ecology_stats().total_meat_eaten == 0);
	CHECK_NEAR(predation.m_agents[0].m_energy, 54.97f, 1e-4f);
	CHECK_NEAR(predation.m_agents[1].m_energy, 44.98f, 1e-4f);

	Simulation meat(0, 0, 100.0f, config);
	meat.m_agents.push_back(make_agent(Agent::AgentType::PREDATOR));
	meat.m_food.push_back({FoodType::MEAT, glm::vec3(0.0f)});
	meat.tick();
	CHECK(meat.ecology_stats().total_predation_events == 0);
	CHECK(meat.ecology_stats().total_meat_eaten == 1);
	CHECK(meat.m_food.empty());
	CHECK_NEAR(meat.m_agents[0].m_energy, 99.97f, 1e-4f);
}

TEST_CASE(actual_predation_rewards_the_previous_predator_movement_policy)
{
	for(const bool learning_enabled : {false, true})
	{
		SimulationConfig config;
		config.seed = 97;
		config.worker_count = 1;
		config.movement_energy_cost_per_unit = 0.0f;
		config.energy_reward_learning = learning_enabled;
		config.food_regrowth_mode = FoodRegrowthMode::FIXED;
		config.food_spawn_amount = 0;
		config.food_lifetime_ticks = 0;
		const auto make_agent = [](const Agent::AgentType type) {
			ls3DRNN brain(Agent::PERCEPTION_VECTOR_SIZE, {4}, 123);
			return Agent(brain, glm::mat4(1.0f), type, 0.05f, 50.0f, 4, 42, BrainTier::CUSTOM);
		};
		Simulation sim(0, 0, 100.0f, config);
		sim.m_agents.push_back(make_agent(Agent::AgentType::PREDATOR));
		sim.m_agents.push_back(make_agent(Agent::AgentType::FEEDER));
		sim.tick();
		CHECK(sim.ecology_stats().total_predation_events == 1);
		CHECK(sim.ecology_stats().mean_predator_turn_angle > 0.0f);
		CHECK(sim.ecology_stats().mean_predator_turn_angle < 45.0f * 3.14159265358979323846f / 180.0f);
		Agent& predator = sim.m_agents[0];
		const auto before_reward = predator.m_brain.checksum();
		CHECK(predator.prepare_update(sim));
		// Previous post-metabolism energy was 49.97. Predation added 5, then
		// this tick removed another 0.03, producing a +4.97 outcome.
		CHECK_NEAR(predator.m_last_energy_reward, 4.97f / 50.0f, 1e-5f);
		CHECK(predator.m_last_energy_advantage > 0.0f);
		if(learning_enabled)
			CHECK(predator.m_brain.checksum() != before_reward);
		else
			CHECK(predator.m_brain.checksum() == before_reward);
	}
}

TEST_CASE(food_lifetime_expires_every_food_type_and_zero_disables_decay)
{
	SimulationConfig config;
	config.seed = 96;
	config.worker_count = 1;
	config.food_regrowth_mode = FoodRegrowthMode::FIXED;
	config.food_spawn_amount = 0;
	config.food_lifetime_ticks = 2;
	Simulation sim(0, 0, 100.0f, config);
	sim.m_food.push_back({FoodType::VEGETABLE, glm::vec3(0.0f)});
	sim.m_food.push_back({FoodType::TOXIC_VEGETABLE, glm::vec3(1.0f)});
	sim.m_food.push_back({FoodType::MEAT, glm::vec3(2.0f)});

	sim.tick();
	CHECK(sim.m_food.size() == 3);
	for(const Food& food : sim.m_food) CHECK(food.age_ticks == 1);
	sim.tick();
	CHECK(sim.m_food.empty());
	CHECK(sim.ecology_stats().total_food_decayed == 3);

	config.food_lifetime_ticks = 0;
	Simulation no_decay(0, 1, 100.0f, config);
	for(int i = 0; i < 3; ++i) no_decay.tick();
	CHECK(no_decay.m_food.size() == 1);
	CHECK(no_decay.m_food.front().age_ticks == 3);
	CHECK(no_decay.ecology_stats().total_food_decayed == 0);
}

TEST_CASE(runtime_experiment_controls_are_synchronized_and_bounded)
{
	SimulationConfig config;
	config.worker_count = 1;
	Simulation sim(0, 0, 100.0f, config);
	sim.set_energy_reward_learning(false);
	sim.set_toxic_vegetation_probability(2.0f);
	sim.set_feeder_group_energy_saving(2.0f);
	sim.set_food_lifetime_ticks(42);
	CHECK(!sim.get_config().energy_reward_learning);
	CHECK_NEAR(sim.get_config().toxic_vegetation_probability, 1.0f, 1e-6f);
	CHECK_NEAR(sim.get_config().feeder_group_max_energy_saving, 1.0f, 1e-6f);
	CHECK(sim.get_config().food_lifetime_ticks == 42);
	sim.set_toxic_vegetation_probability(-1.0f);
	sim.set_feeder_group_energy_saving(-1.0f);
	CHECK_NEAR(sim.get_config().toxic_vegetation_probability, 0.0f, 1e-6f);
	CHECK_NEAR(sim.get_config().feeder_group_max_energy_saving, 0.0f, 1e-6f);
}

TEST_CASE(shared_propulsion_charges_actual_displacement_for_both_agent_types)
{
	SimulationConfig free_config;
	free_config.seed = 42;
	free_config.food_spawn_interval_ticks = 0;
	free_config.predator_spawn_probability = 1.0f;
	free_config.energy_reward_learning = false;
	free_config.movement_energy_cost_per_unit = 0.0f;
	free_config.worker_count = 1;
	SimulationConfig costly_config = free_config;
	costly_config.movement_energy_cost_per_unit = 1.0f;
	Simulation free_sim(0, 0, 100.0f, free_config);
	Simulation costly_sim(0, 0, 100.0f, costly_config);
	const ls3DRNN predator_brain(Agent::PERCEPTION_VECTOR_SIZE, {5}, 9);
	free_sim.m_agents.emplace_back(predator_brain, glm::mat4(1.0f), Agent::AgentType::PREDATOR, 0.01f, 100.0f, 3, 7, BrainTier::CUSTOM);
	costly_sim.m_agents.emplace_back(predator_brain, glm::mat4(1.0f), Agent::AgentType::PREDATOR, 0.01f, 100.0f, 3, 7, BrainTier::CUSTOM);
	free_sim.tick();
	costly_sim.tick();
	const Agent& free_predator = free_sim.m_agents[0];
	const Agent& costly_predator = costly_sim.m_agents[0];
	const float distance = glm::distance(glm::vec3(free_predator.m_transform[3]), glm::vec3(0.0f));
	CHECK(distance > 0.0f);
	CHECK(glm::distance(glm::vec3(free_predator.m_transform[3]),
		glm::vec3(costly_predator.m_transform[3])) < 1e-6f);
	CHECK_NEAR(free_predator.m_energy - costly_predator.m_energy, distance, 1e-5f);

	SimulationConfig feeder_free_config = free_config;
	feeder_free_config.predator_spawn_probability = 0.0f;
	SimulationConfig feeder_costly_config = feeder_free_config;
	feeder_costly_config.movement_energy_cost_per_unit = 1.0f;
	Simulation feeder_free(0, 0, 100.0f, feeder_free_config);
	Simulation feeder_costly(0, 0, 100.0f, feeder_costly_config);
	const ls3DRNN feeder_brain(Agent::PERCEPTION_VECTOR_SIZE, {5}, 11);
	feeder_free.m_agents.emplace_back(feeder_brain, glm::mat4(1.0f), Agent::AgentType::FEEDER, 0.01f, 100.0f, 3, 13, BrainTier::CUSTOM);
	feeder_costly.m_agents.emplace_back(feeder_brain, glm::mat4(1.0f), Agent::AgentType::FEEDER, 0.01f, 100.0f, 3, 13, BrainTier::CUSTOM);
	feeder_free.tick();
	feeder_costly.tick();
	const float feeder_distance = glm::length(glm::vec3(feeder_free.m_agents[0].m_transform[3]));
	CHECK(feeder_distance > 0.0f);
	CHECK(glm::distance(glm::vec3(feeder_free.m_agents[0].m_transform[3]),
		glm::vec3(feeder_costly.m_agents[0].m_transform[3])) < 1e-6f);
	CHECK_NEAR(feeder_free.m_agents[0].m_energy - feeder_costly.m_agents[0].m_energy,
		feeder_distance, 1e-5f);
}

TEST_CASE(nearby_predators_cannot_feed_on_one_another)
{
	SimulationConfig config;
	config.seed = 123;
	config.worker_count = 1;
	config.predator_spawn_probability = 1.0f;
	config.movement_energy_cost_per_unit = 0;
	Simulation sim(2, 0, 0.1f, config);
	sim.m_agents[0].m_energy = 50;
	sim.m_agents[1].m_energy = 3;
	sim.tick();
	CHECK(sim.ecology_stats().total_predation_events == 0);
	CHECK(sim.m_sound_events.empty());
	CHECK(sim.m_agents.size() == 2);
	CHECK_NEAR(sim.m_agents[0].m_energy, 49.97f, 1e-4f);
	CHECK_NEAR(sim.m_agents[1].m_energy, 2.97f, 1e-4f);
	for(const auto& agent : sim.m_agents)
	{
		CHECK(agent.m_perception[perception::THREAT_DISTANCE] == 0);
		CHECK(agent.m_perception[perception::FRIENDLY_DENSITY] > 0);
	}
}

TEST_CASE(newborns_start_inside_the_world_with_synchronized_poses)
{
	SimulationConfig config;
	config.seed = 124;
	config.worker_count = 1;
	config.predator_spawn_probability = 0.0f;
	Simulation sim(1, 0, 0.1f, config);
	sim.m_agents.front().m_energy = 150;
	sim.tick();
	CHECK(sim.m_agents.size() == 2);
	const auto& child = sim.m_agents.back();
	for(int axis = 0; axis < 3; ++axis)
		CHECK(std::abs(child.m_transform[3][axis]) <= 0.05f);
	CHECK(child.m_prev_transform == child.m_transform);
	CHECK(child.m_brain.get_state() == child.m_transform);
}

TEST_CASE(gui_history_records_start_interval_and_final_partial_interval)
{
	const auto path = std::filesystem::temp_directory_path() /
		("golnn-history-" + std::to_string(std::random_device{}()) + ".csv");
	SimulationConfig config;
	config.seed = 123;
	config.worker_count = 1;
	config.telemetry_interval_ticks = 2;
	Simulation sim(2, 0, 100, config);
	CHECK(sim.start_history(path.string()));
	sim.tick();
	sim.tick();
	sim.set_energy_reward_learning(false);
	sim.tick();
	sim.finish_history();
	CHECK(!sim.start_history(path.string()));
	std::ifstream input(path);
	std::string line;
	CHECK(std::getline(input, line) && line.contains(",seed,energy_learning,"));
	CHECK(std::getline(input, line) && line.starts_with("0,") && line.contains(",123,1,"));
	CHECK(std::getline(input, line) && line.starts_with("2,"));
	CHECK(std::getline(input, line) && line.starts_with("3,") && line.contains(",123,0,"));
	CHECK(line.contains(",15,25,12,20,300,2000,"));
	CHECK(!std::getline(input, line));
	std::filesystem::remove(path);
}

TEST_CASE(taste_and_observation_learn_bidirectionally_and_can_reverse)
{
	const glm::vec2 a(0.85f, 0.15f), b(0.15f, 0.85f);
	FoodPolicy learner, observer;
	CHECK_NEAR(learner.probability(a), 0.5f, 1e-6f);
	learner.taste(a, 1, 0.25f);
	observer.witness(a, 1, 0.025f);
	for(int i = 0; i < 30; ++i) observer.advance(true);
	CHECK(observer.probability(a) > 0.5f);
	CHECK(observer.probability(a) < learner.probability(a));
	const float settled = observer.probability(a);
	observer.advance(true);
	CHECK(observer.probability(a) == settled);
	for(int i = 0; i < 30; ++i)
	{
		learner.taste(a, 1, 0.25f);
		learner.taste(b, -0.5f, 0.25f);
	}
	CHECK(learner.probability(a) > learner.probability(b));
	for(int i = 0; i < 30; ++i)
	{
		learner.taste(a, -0.5f, 0.25f);
		learner.taste(b, 1, 0.25f);
	}
	CHECK(learner.probability(a) < learner.probability(b));
}

TEST_CASE(reversal_swaps_cues_only_after_the_scheduled_tick)
{
	SimulationConfig config;
	config.seed = 21;
	config.worker_count = 1;
	config.reverse_profiles_after = 2;
	Simulation sim(0, 0, 100, config);
	Food plant{VEGETABLE, glm::vec3(0), 0, 0.04f};
	const auto original = sim.plant_visual(plant);
	CHECK(sim.plant_taste(plant) != original);
	CHECK(sim.plant_odor(plant, 144) == glm::vec2(0));
	CHECK(sim.plant_odor(plant, 25) != sim.plant_taste(plant));
	sim.tick();
	sim.tick();
	CHECK(sim.plant_visual(plant) == original);
	sim.tick();
	CHECK(sim.plant_visual(plant) != original);
	sim.tick();
	CHECK(sim.plant_visual(plant) != original);
}

TEST_CASE(only_visible_nearby_diners_teach_without_transferring_energy)
{
	for(const auto type : {VEGETABLE, TOXIC_VEGETABLE})
	for(const float distance : {5.0f, -5.0f, 15.0f})
	for(const bool social : {true, false})
	{
		SimulationConfig config;
		config.seed = 321;
		config.worker_count = 1;
		config.observation_strength = social ? 0.1f : 0.0f;
		config.food_regrowth_mode = FoodRegrowthMode::FIXED;
		config.food_spawn_amount = 0;
		config.movement_energy_cost_per_unit = 0;
		config.vegetation_energy_gain = 2;
		Simulation sim(0, 0, 100, config);
		for(float z : {0.0f, distance})
		{
			glm::mat4 pose(1);
			pose[3].z = z;
			sim.m_agents.emplace_back(ls3DRNN(Agent::PERCEPTION_VECTOR_SIZE, {4}, 7), pose,
				Agent::AgentType::FEEDER, 0.01f, 50, 4, 17);
		}
		const Food plant{type, glm::vec3(0, 0, distance)};
		// Repeated contact permits a stochastic refusal on any individual offer.
		for(int i = 0; i < 24; ++i) sim.m_food.push_back(plant);
		sim.tick();
		const auto stats = sim.ecology_stats();
		CHECK(stats.total_vegetables_eaten > 0);
		const bool observed = social && distance == 5;
		CHECK(stats.witnessed == (observed ? 1u : 0u));
		auto& watcher = sim.m_agents.front();
		CHECK_NEAR(watcher.m_energy, 49.98f, 1e-4f);
		for(int i = 0; i < 30; ++i) watcher.food_policy.advance(true);
		const float p = watcher.food_policy.probability(sim.plant_taste(plant));
		if(!observed) CHECK_NEAR(p, 0.5f, 1e-6f);
		else if(type == TOXIC_VEGETABLE) CHECK(p < 0.5f);
		else CHECK(p > 0.5f);
		sim.m_food.clear();
		sim.m_food.push_back({type, glm::vec3(0, 0, 7)});
		sim.tick();
		const auto& motor = sim.m_agents.front().movement_input();
		const float sign = type == TOXIC_VEGETABLE ? -1.0f : 1.0f;
		if(observed)
		{
			CHECK(motor[perception::MEAL_OFFSET + 2] > 0);
			CHECK(motor[perception::MEAL_OUTCOME] * sign > 0);
			CHECK(motor[perception::VISUAL_ESTIMATE] * sign > 0);
			CHECK(motor[perception::ODOR_ESTIMATE] * sign > 0);
		}
		else
		{
			CHECK(motor[perception::MEAL_OFFSET + 2] == 0);
			CHECK(motor[perception::MEAL_OUTCOME] == 0);
		}
	}
}

TEST_CASE(only_three_nearest_visible_meals_affect_the_observer)
{
	const auto preference = [](bool fourth, bool enabled) {
		SimulationConfig config;
		config.seed = 321;
		config.worker_count = 1;
		config.energy_reward_learning = enabled;
		config.food_regrowth_mode = FoodRegrowthMode::FIXED;
		config.vegetation_energy_gain = 2;
		config.toxic_vegetation_energy_penalty = 1;
		Simulation sim(0, 0, 100, config);
		// Insert the furthest diner first, so visit order cannot select it.
		for(int i = fourth ? 4 : 3; i >= 0; --i)
		{
			glm::mat4 pose(1);
			pose[3].z = 2.0f * static_cast<float>(i);
			sim.m_agents.emplace_back(ls3DRNN(Agent::PERCEPTION_VECTOR_SIZE, {4}, 7), pose,
				Agent::AgentType::FEEDER, 0.01f, 50, 4, 17);
			if(i == 0) continue;
			for(int k = 0; k < 16; ++k)
				sim.m_food.push_back({i == 4 ? TOXIC_VEGETABLE : VEGETABLE, pose[3]});
		}
		sim.tick();
		if(fourth) CHECK(sim.ecology_stats().total_toxic_vegetables_eaten > 0);
		auto& policy = sim.m_agents.back().food_policy;
		for(int i = 0; i < 30; ++i) policy.advance(true);
		return policy.probability(sim.plant_visual({VEGETABLE, glm::vec3(0)}));
	};
	const float three = preference(false, true);
	CHECK(three > 0.5f);
	CHECK_NEAR(preference(true, true), three, 1e-6f);
	CHECK_NEAR(preference(true, false), 0.5f, 1e-6f);
}

TEST_CASE(mixed_telemetry_records_founders_before_reproduction)
{
	const auto path = std::filesystem::temp_directory_path() /
		("golnn-tiers-" + std::to_string(std::random_device{}()) + ".csv");
	SimulationConfig config;
	config.worker_count = 1;
	config.seed = 19;
	config.mixed_brains = true;
	config.predator_spawn_probability = 0.25f;
	config.telemetry_path = path.string();
	Simulation sim(12, 0, 100, config);
	std::ifstream csv(path);
	std::string line;
	CHECK(std::getline(csv, line) && line.ends_with(",feeder_small,feeder_medium,feeder_large,predator_small,predator_medium,predator_large,energy_per_extra_neuron,energy_trace_decay"));
	CHECK(std::getline(csv, line) && line.starts_with("0,9,3,") && line.ends_with(",3,3,3,1,1,1,2e-05,0.9"));
	std::filesystem::remove(path);
}

TEST_MAIN
