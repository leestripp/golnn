#include "Simulation.h"
#include "SensorMotion.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <glm/gtc/constants.hpp>

namespace
{
	using Mode = SensorMotion::Mode;
	constexpr int probes = 16;

	void trial(SensorMotion& policy, const SimulationConfig& config, const Agent& source,
		std::string_view name, FoodType type, std::string_view phase, int index, int distance, bool mixed = false)
	{
		const bool training = phase == "train";
		const auto stream = config.seed * 1000u + (training ? 0u : 500u) + index;
		const auto projection = policy.begin(stream, training);
		const float azimuth = glm::two_pi<float>() * (index - 1) / probes;
		const float angle = training ? 0.0f : glm::pi<float>() / 3;
		glm::vec3 target = static_cast<float>(distance) * glm::vec3(
			std::sin(angle) * std::cos(azimuth), std::sin(angle) * std::sin(azimuth), std::cos(angle));
		if(mixed && !training)
		{
			std::mt19937 rng(stream ^ 0x710dfu);
			const float z = std::uniform_real_distribution<float>(-0.8f, 1.0f)(rng);
			const float phi = std::uniform_real_distribution<float>(0, glm::two_pi<float>())(rng);
			const float radius = std::sqrt(1 - z*z);
			target = static_cast<float>(distance) * glm::vec3(radius * std::cos(phi), radius * std::sin(phi), z);
		}
		Simulation sim(0, 0, 100, config);
		sim.m_agents.push_back(source);
		auto& agent = sim.m_agents.front();
		agent.restart_trial(sim, glm::mat4(1), stream);
		if(!mixed) agent.m_brain.set_translation_projection(perception::FOOD_DIRECTION, projection);
		sim.m_food.push_back({type, target});

		float gain = (projection[0][0] + projection[1][1] + projection[2][2]) / 3;
		float energy_return = 0;
		float closest = static_cast<float>(distance);
		int contact = 0, ticks = 0;
		while(ticks < 300 && !sim.m_food.empty())
		{
			const float before = agent.m_energy;
			sim.tick();
			if(sim.m_agents.size() != 1) throw std::runtime_error("Unexpected population change");
			++ticks;
			energy_return += std::clamp((agent.m_energy - before) / config.energy_reward_normalization,
				-1.0f, 1.0f);
			if(mixed && ticks == 1)
			{
				const auto& x = agent.movement_input();
				const auto i = perception::PLANT_VISUAL;
				if(x[i] + x[i+1] == 0) throw std::runtime_error("Missing initial visual observation");
				gain = policy.visual_gain({x[i], x[i+1]});
				agent.m_brain.set_translation_projection(perception::FOOD_DIRECTION, glm::mat3(gain));
			}
			if(training)
			{
				const auto& x = agent.movement_input();
				const auto& a = agent.sampled_movement();
				const auto i = perception::FOOD_DIRECTION;
				const glm::vec3 bearing(x[i], x[i + 1], x[i + 2]);
				policy.observe(bearing * (x[perception::FOOD_DISTANCE] * config.food_vision_radius),
					glm::mat3(agent.m_prev_transform), {a.at(0), a.at(1), a.at(2)});
			}
			closest = std::min(closest, glm::distance(glm::vec3(agent.m_transform[3]), target));
			if(!contact && closest < 1.0f) contact = ticks;
		}
		if(training) policy.finish(energy_return);
		const auto stats = sim.ecology_stats();
		if((contact > 0) != (stats.declined + stats.total_vegetables_eaten > 0))
			throw std::runtime_error("Contact and interaction counts disagree");
		std::cout << config.seed << ',' << name << ',' << (type == VEGETABLE ? "beneficial" : "harmful")
			<< ',' << phase << ',' << distance << ',' << index << ',' << stream << ',' << ticks
			<< ',' << contact << ',' << stats.total_vegetables_eaten << ',' << closest
			<< ',' << agent.m_energy << ',' << gain;
		if(mixed) std::cout << ',' << config.reverse_profiles_after;
		std::cout << '\n';
	}
}

namespace
{
	void lifetime(SimulationConfig config, const Agent& source, SensorMotion& policy,
		std::string_view name)
	{
		config.max_food = 150;
		config.spread_initial_food = true;
		Simulation sim(0, 150, 100, config);
		sim.m_agents.push_back(source);
		glm::vec2 traits(0);
		float sum = 0;
		int ticks = 0;
		while(ticks < 2400 && !sim.m_agents.empty())
		{
			if(ticks % 60 == 0)
			{
				policy.begin(config.seed * 1000u + ticks / 60, true);
				sum = 0;
			}
			auto& agent = sim.m_agents.front();
			const float gain = policy.visual_gain(traits);
			agent.m_brain.set_translation_projection(perception::FOOD_DIRECTION, glm::mat3(gain));
			const float before = agent.m_energy;
			sim.tick();
			++ticks;
			if(sim.m_agents.empty()) break;
			const auto& x = agent.movement_input();
			traits = {x[perception::PLANT_VISUAL], x[perception::PLANT_VISUAL + 1]};
			sum += std::clamp((agent.m_energy - before) / config.energy_reward_normalization, -1.0f, 1.0f);
			if(ticks % 60 == 0 && name != "exploration") policy.finish(sum);
		}
		const auto stats = sim.ecology_stats();
		std::cerr << config.seed << ',' << name << ',' << ticks << ','
			<< stats.total_vegetables_eaten - stats.total_toxic_vegetables_eaten << ','
			<< stats.total_toxic_vegetables_eaten << ',' << stats.mean_energy << '\n';
	}
}

int main(int argc, char** argv)
{
	const bool mixed = argc == 2 && std::string_view(argv[1]) == "--mixed";
	const bool continuous = argc == 2 && std::string_view(argv[1]) == "--lifetime";
	if(argc != 1 && !mixed && !continuous)
	{
		std::cerr << "Usage: golnn_sensor_motion [--mixed|--lifetime]\n";
		return 1;
	}
	SimulationConfig config;
	config.linear_inertia = false; // Historical diagnostic uses direct displacement.
	config.max_agents = config.max_food = config.worker_count = 1;
	config.publish_render_snapshots = config.teachers_enabled = config.energy_reward_learning = false;
	config.sample_frozen_policy = true;
	config.food_regrowth_mode = FoodRegrowthMode::FIXED;
	config.food_spawn_amount = config.food_lifetime_ticks = 0;
	config.observation_strength = 0;
	const auto tier = BrainTier::SMALL;
	std::cout << "seed,mode,outcome,phase,distance,attempt,stream,ticks,first_contact,eaten,closest,energy,gain";
	if(mixed || continuous) std::cout << ",reversed";
	std::cout << '\n';
	if(continuous) std::cerr << "seed,mode,ticks,beneficial,harmful,energy\n";
	const auto first = continuous ? 200u : (mixed ? 100u : 42u);
	const auto count = continuous ? 20u : (mixed ? 16u : 8u);
	for(config.seed = first; config.seed < first + count; ++config.seed)
	{
		const Agent source(ls3DRNN(Agent::PERCEPTION_VECTOR_SIZE, movement_hidden_dims(tier), config.seed),
			glm::mat4(1), Agent::AgentType::FEEDER, -1, -1, state_hidden_dim(tier), config.seed, tier);
		if(continuous)
		{
			for(auto [name, mode] : {std::pair{"frozen", Mode::FROZEN}, {"exploration", Mode::TRAITS},
				{"shared", Mode::TIED}, {"traits", Mode::TRAITS}})
			{
				SensorMotion policy(mode);
				lifetime(config, source, policy, name);
				for(auto type : {VEGETABLE, TOXIC_VEGETABLE})
					for(int i = 1; i <= probes; ++i)
						trial(policy, config, source, name, type, "after", i, 10, true);
			}
			continue;
		}
		if(mixed)
		{
			std::array<FoodType, 80> types{};
			std::fill_n(types.begin(), 40, TOXIC_VEGETABLE);
			std::mt19937 rng(config.seed);
			std::shuffle(types.begin(), types.end(), rng);
			for(auto reverse : {0u, 1u})
			for(auto [name, mode] : {std::pair{"shared", Mode::TIED}, {"traits", Mode::TRAITS}})
			{
				config.reverse_profiles_after = reverse;
				SensorMotion policy(mode);
				for(int i = 1; i <= 80; ++i)
					trial(policy, config, source, name, types[i-1], "train", i, 3, true);
				for(auto type : {VEGETABLE, TOXIC_VEGETABLE})
					for(int i = 1; i <= probes; ++i)
						trial(policy, config, source, name, type, "after", i, 10, true);
			}
			continue;
		}
		for(auto type : {VEGETABLE, TOXIC_VEGETABLE})
		for(auto [name, mode] : {std::pair{"frozen", Mode::FROZEN}, {"matrix", Mode::MATRIX},
			{"tied", Mode::TIED}, {"predictive", Mode::PREDICTIVE}})
		{
			SensorMotion policy(mode);
			for(auto phase : {std::string_view("before"), std::string_view("after")})
			{
				if(phase == "after")
					for(int i = 1; i <= 40; ++i) trial(policy, config, source, name, type, "train", i, 3);
				for(int distance : {3, 10})
					for(int i = 1; i <= probes; ++i) trial(policy, config, source, name, type, phase, i, distance);
			}
		}
	}
}
