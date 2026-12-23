// Seeded worlds must replay exactly, including brain weights and gradients.

#include "Simulation.h"
#include "test_framework.h"

TEST_CASE(same_seed_replays_identical_worlds)
{
	SimulationConfig config;
	config.seed = 20261026;
	Simulation first(80, 100, 100.0f, config);
	Simulation second(80, 100, 100.0f, config);
	CHECK(first.state_checksum() == second.state_checksum());

	for(int tick = 0; tick < 120; ++tick)
	{
		first.tick();
		second.tick();
		CHECK(first.state_checksum() == second.state_checksum());
	}
}

TEST_CASE(serial_and_parallel_workers_replay_identically)
{
	SimulationConfig serial_config;
	serial_config.seed = 99173;
	serial_config.worker_count = 1;
	SimulationConfig parallel_config = serial_config;
	parallel_config.worker_count = 4;
	Simulation serial(100, 100, 100.0f, serial_config);
	Simulation parallel(100, 100, 100.0f, parallel_config);
	CHECK(serial.state_checksum() == parallel.state_checksum());
	for(int tick = 0; tick < 120; ++tick)
	{
		serial.tick();
		parallel.tick();
		CHECK(serial.state_checksum() == parallel.state_checksum());
	}
}

// TEST_CASE(batched_and_scalar_movement_training_replay_identically)
// {
// 	SimulationConfig scalar_config;
// 	scalar_config.seed = 7331;
// 	scalar_config.worker_count = 4;
// // 	scalar_config.use_batched_brains = false;
// 	SimulationConfig batched_config = scalar_config;
// // 	batched_config.use_batched_brains = true;
// 	Simulation scalar(100, 100, 100.0f, scalar_config);
// 	Simulation batched(100, 100, 100.0f, batched_config);
// 	CHECK(scalar.state_checksum() == batched.state_checksum());
// 	for(int tick = 0; tick < 120; ++tick)
// 	{
// 		scalar.tick();
// 		batched.tick();
// 		CHECK(scalar.state_checksum() == batched.state_checksum());
// 	}
// }

TEST_CASE(different_seeds_create_different_worlds)
{
	SimulationConfig first_config;
	first_config.seed = 1;
	SimulationConfig second_config;
	second_config.seed = 2;
	Simulation first(40, 50, 100.0f, first_config);
	Simulation second(40, 50, 100.0f, second_config);
	CHECK(first.state_checksum() != second.state_checksum());
}

TEST_CASE(configured_caps_and_spawn_ratio_are_respected)
{
	SimulationConfig config;
	config.seed = 7;
	config.max_agents = 12;
	config.max_food = 9;
	config.predator_spawn_probability = 1.0f;
	config.food_spawn_interval_ticks = 1;
	config.food_spawn_amount = 20;
	Simulation sim(30, 30, 50.0f, config);
	CHECK(sim.m_agents.size() == 12);
	CHECK(sim.m_food.size() == 9);
	for(const Agent& agent : sim.m_agents)
		CHECK(agent.m_type == Agent::AgentType::PREDATOR);
	sim.spawn_new_agents(10);
	sim.spawn_new_food(10);
	CHECK(sim.m_agents.size() == 12);
	CHECK(sim.m_food.size() == 9);
	sim.tick();
	CHECK(sim.m_agents.size() <= 12);
	CHECK(sim.m_food.size() <= 9);
}

TEST_CASE(mixed_founders_are_balanced_and_replay_across_workers)
{
	SimulationConfig config;
	config.seed = 42;
	config.mixed_brains = true;
	config.worker_count = 1;
// 	config.use_batched_brains = false;
	Simulation serial(100, 50, 100, config);
	config.worker_count = 4;
// 	config.use_batched_brains = true;
	Simulation parallel(100, 50, 100, config);
	const auto snapshot = serial.render_snapshot();
	CHECK(snapshot->mixed_brains);
	CHECK(snapshot->stats.feeders == 90);
	CHECK(snapshot->stats.predators == 10);
	for(const auto& agent : serial.m_agents)
	{
		CHECK(agent.m_brain.get_hidden_layer_dims() == movement_hidden_dims(agent.brain_tier()));
		CHECK(agent.get_state_brain_hidden_dim() == state_hidden_dim(agent.brain_tier()));
	}
	for(const auto tier : {BrainTier::SMALL, BrainTier::MEDIUM, BrainTier::LARGE})
	{
		const auto index = static_cast<std::size_t>(tier);
		CHECK(snapshot->stats.feeder_tiers[index] == 30);
		const auto predators = snapshot->stats.predator_tiers[index];
		CHECK(predators == 3 || predators == 4);
	}
	CHECK(serial.state_checksum() == parallel.state_checksum());
	// Founders no longer reproduce without eating. Fund the same predator
	// in both runs so this test still exercises newborns and compaction.
	for(auto* world : {&serial, &parallel})
		for(auto& a : world->m_agents)
			if(a.m_type == Agent::AgentType::PREDATOR)
			{
				a.consume_food_energy(110);
				break;
			}
	for(int i = 0; i < 65; ++i)
	{
		serial.tick();
		parallel.tick();
	}
	CHECK(serial.state_checksum() == parallel.state_checksum());
	const auto stats = parallel.ecology_stats();
	CHECK(stats.total_births > 0);
	std::size_t feeders = 0, predators = 0;
	for(std::size_t i = 1; i < BRAIN_TIER_COUNT; ++i)
	{
		CHECK(stats.feeder_tiers[i] + stats.predator_tiers[i] == stats.brain_tier_counts[i]);
		feeders += stats.feeder_tiers[i];
		predators += stats.predator_tiers[i];
	}
	CHECK(feeders == stats.feeders);
	CHECK(predators == stats.predators);
}

TEST_CASE(mixed_spawns_respect_caps_and_manual_selection)
{
	SimulationConfig config;
	config.seed = 31;
	config.worker_count = 1;
	config.max_agents = 12;
	config.predator_spawn_probability = 1.0f;
	config.mixed_brains = true;
	Simulation sim(0, 0, 100, config);
	sim.set_brain_tier(BrainTier::MEDIUM);
	sim.spawn_new_agents(3);
	sim.select_mixed_brains();
	sim.spawn_new_agents(20);
	const auto stats = sim.ecology_stats();
	CHECK(stats.feeders == 0);
	CHECK(stats.predators == 12);
	CHECK(stats.predator_tiers[static_cast<std::size_t>(BrainTier::SMALL)] == 3);
	CHECK(stats.predator_tiers[static_cast<std::size_t>(BrainTier::MEDIUM)] == 6);
	CHECK(stats.predator_tiers[static_cast<std::size_t>(BrainTier::LARGE)] == 3);
}

TEST_MAIN

TEST_CASE(incremental_and_alert_replay_across_workers)
{
	SimulationConfig config;
	config.seed = 170;
	config.worker_count = 1;
	config.bite_alerts = config.incremental_opponent = true;

	config.opponent_motion = VisualMotionMode::LEARN;
	config.mixed_brains = true;
	Simulation serial(20,0,3,config);
	config.worker_count = 3;
	Simulation parallel(20,0,3,config);
	for(int tick=0; tick<65; ++tick)
	{
		serial.tick();
		parallel.tick();
		CHECK(serial.state_checksum() == parallel.state_checksum());
	}
	CHECK(serial.ecology_stats().feeder_attacks > 0);
}
