// Run with stdout redirected to a fresh CSV. No GUI or live world is touched.
#include "Simulation.h"
#include "BodyPredictor.h"
#include <string_view>

#include <algorithm>
#include <iostream>
#include <stdexcept>

namespace
{
	constexpr int budget = 300;
	constexpr int attempts = 40;
	constexpr int probes = 16;

	void trial(Agent& agent, SimulationConfig config, int distance, const char* phase,
		int index, std::uint32_t stream, BodyPredictor* predictor)
	{
		Simulation world(0, 0, 100, config);
		const glm::vec3 target(0, 0, distance);
		agent.restart_trial(world, glm::mat4(1), stream);
		world.m_agents.push_back(std::move(agent));
		world.m_food.push_back({VEGETABLE, target});
		float closest = static_cast<float>(distance);
		float path = 0;
		double squared_error = 0, raw_error = 0;
		int contact = 0;
		int ticks = 0;
		while(ticks < budget && !world.m_food.empty())
		{
			world.tick();
			++ticks;
			if(world.m_agents.size() != 1) throw std::runtime_error("Unexpected population change");
			auto& feeder = world.m_agents.front();
			const glm::vec3 position(feeder.m_transform[3]);
			const auto displacement = position - glm::vec3(feeder.m_prev_transform[3]);
			path += glm::length(displacement);
			if(predictor)
			{
				const auto& sampled = feeder.sampled_movement();
				const glm::vec3 action(sampled.at(0), sampled.at(1), sampled.at(2));
				const auto predicted = predictor->predict(feeder.m_brain, action);
				const auto actual = glm::transpose(glm::mat3(feeder.m_prev_transform)) * displacement;
				const auto error = predicted - actual;
				squared_error += glm::dot(error, error);
				raw_error += glm::dot(action - actual, action - actual);
				if(config.energy_reward_learning) predictor->learn(feeder.m_brain, error);
			}
			closest = std::min(closest, glm::distance(position, target));
			if(!contact && closest < 1.0f) contact = ticks;
		}
		const auto stats = world.ecology_stats();
		if((contact > 0) != (stats.declined + stats.total_vegetables_eaten > 0))
			throw std::runtime_error("Contact and interaction counts disagree");
		auto& feeder = world.m_agents.front();
		std::cout << config.seed << ',' << distance << ',' << phase << ',' << index << ','
			<< stream << ',' << ticks << ',' << contact << ',' << stats.total_vegetables_eaten
			<< ',' << closest << ',' << path << ',' << feeder.m_energy;
		if(predictor) std::cout << ',' << squared_error << ',' << raw_error;
		std::cout << '\n';
		// Settle terminal credit while the feeder still belongs to this world.
		feeder.restart_trial(world, glm::mat4(1), stream);
		agent = std::move(feeder);
	}

	void evaluate(const Agent& source, SimulationConfig config, int distance, const char* phase, BodyPredictor* predictor)
	{
		config.energy_reward_learning = false;
		config.sample_frozen_policy = true;
		for(int i = 1; i <= probes; ++i)
		{
			Agent copy = source;
			trial(copy, config, distance, phase, i, config.seed * 1000u + 500u + i, predictor);
		}
	}
}

int main(int argc, char** argv)
{
	const bool auxiliary = argc == 2 && std::string_view(argv[1]) == "--self-supervised";
	if(argc != 1 && !auxiliary)
	{
		std::cerr << "Usage: golnn_single_feeder [--self-supervised]\n";
		return 1;
	}
	SimulationConfig config;
	config.linear_inertia = false; // Historical diagnostic uses direct displacement.
	config.max_agents = config.max_food = config.worker_count = 1;
	config.publish_render_snapshots = false;
	config.teachers_enabled = false;
	config.food_regrowth_mode = FoodRegrowthMode::FIXED;
	config.food_spawn_amount = config.food_lifetime_ticks = 0;
	config.observation_strength = 0;
	const auto tier = BrainTier::SMALL;
	std::cout << "seed,distance,phase,attempt,stream,ticks,first_contact,eaten,closest,path,energy";
	if(auxiliary) std::cout << ",prediction_sse,raw_command_sse";
	std::cout << '\n';
	for(int distance : {3, 10})
	for(config.seed = 42; config.seed <= 49; ++config.seed)
	{
		Agent agent(ls3DRNN(Agent::PERCEPTION_VECTOR_SIZE, movement_hidden_dims(tier), config.seed),
			glm::mat4(1), Agent::AgentType::FEEDER, -1, -1, state_hidden_dim(tier), config.seed, tier);
		BodyPredictor model(movement_hidden_dims(tier).back());
		auto* predictor = auxiliary ? &model : nullptr;
		evaluate(agent, config, distance, "before", predictor);
		for(int i = 1; i <= attempts; ++i)
			trial(agent, config, distance, "train", i, config.seed * 1000u + i, predictor);
		evaluate(agent, config, distance, "after", predictor);
	}
}
