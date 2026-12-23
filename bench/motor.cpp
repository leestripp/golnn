// Archived supervised navigation diagnostic. The live simulator now
// learns from its own experience and no longer produces teacher targets.
#include <iostream>
int main()
{
	std::cout << "Supervised motor diagnostic retired. Use golnn_single_feeder for autonomous trials.\n";
}

// // Isolated feeder motor test. The teacher selects HUNT and supplies its usual
// // goal. Reaching a plant here measures supervised steering, not foraging.
// #include "Simulation.h"

// #include <glm/gtc/matrix_transform.hpp>
// #include <cmath>
// #include <iostream>
// #include <random>

// namespace
// {
// 	struct Trial
// 	{
// 		glm::mat4 pose;
// 		glm::vec3 food;
// 	};

// 	Trial draw_trial(std::mt19937& rng)
// 	{
// 		std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
// 		const glm::vec3 start(20 * unit(rng), 20 * unit(rng), 20 * unit(rng));
// 		const auto pose = glm::rotate(glm::translate(glm::mat4(1), start),
// 			3.14159265f * unit(rng), glm::vec3(0, 1, 0));
// 		const float yaw = 2.0f * unit(rng);
// 		const float pitch = unit(rng);
// 		const glm::vec3 bearing(std::sin(yaw) * std::cos(pitch), std::sin(pitch),
// 			std::cos(yaw) * std::cos(pitch));
// 		return {pose, start + 10.0f * (glm::mat3(pose) * bearing)};
// 	}

// 	void place(Simulation& world, const Trial& trial, const ls3DRNN& brain)
// 	{
// 		world.m_agents.clear();
// 		world.m_agents.emplace_back(brain, trial.pose, Agent::AgentType::FEEDER, 0.05f,
// 			60.0f, 12, 7, BrainTier::SMALL);
// 		world.m_food = {{FoodType::VEGETABLE, trial.food}};
// 		world.rebuild_spatial_grids();
// 	}
// }

// int main()
// {
// 	SimulationConfig config;
// 	config.linear_inertia = false; // Historical diagnostic uses direct displacement.
// 	config.seed = 42;
// 	config.worker_count = 1;
// 	config.state_autonomy_ramp_ticks = 0;
// 	config.publish_render_snapshots = false;
// 	Simulation world(0, 0, 100, config);
// 	std::cout << "seed,hits,trials,mean_first_progress,mean_final_distance,mean_path_length\n";
// 	for(unsigned seed = 42; seed < 58; ++seed)
// 	{
// 		ls3DRNN brain(Agent::PERCEPTION_VECTOR_SIZE, movement_hidden_dims(BrainTier::SMALL), seed);
// 		std::mt19937 train(seed + 1000), held_out(seed + 2000);
// 		for(int episode = 0; episode < 60; ++episode)
// 		{
// 			place(world, draw_trial(train), brain);
// 			auto& agent = world.m_agents.front();
// 			for(int step = 0; step < 30; ++step) agent.update(world);
// 			// Agent normally commits on the following tick, after reward credit.
// 			brain = agent.m_brain;
// 			brain.apply_and_clear_gradients(agent.get_learning_rate(), 30);
// 		}
// 		int hits = 0;
// 		double first = 0, distance = 0, path = 0;
// 		constexpr int trials = 16;
// 		for(int trial = 0; trial < trials; ++trial)
// 		{
// 			const auto scenario = draw_trial(held_out);
// 			place(world, scenario, brain);
// 			auto& agent = world.m_agents.front();
// 			float remaining = 10;
// 			for(int step = 0; step < 120; ++step)
// 			{
// 				if(!agent.prepare_update(world)) return 1;
// 				agent.finish_update(world); // No motor gradients during evaluation.
// 				const glm::vec3 pos(agent.m_transform[3]);
// 				path += glm::distance(pos, glm::vec3(agent.m_prev_transform[3]));
// 				remaining = glm::distance(pos, scenario.food);
// 				if(step == 0) first += 10 - remaining;
// 				if(remaining < 1.0f)
// 				{
// 					++hits;
// 					break;
// 				}
// 			}
// 			distance += remaining;
// 		}
// 		std::cout << seed << ',' << hits << ',' << trials << ',' << first / trials << ','
// 			<< distance / trials << ',' << path / trials << '\n';
// 	}
// }
