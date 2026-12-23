// golnn headless benchmark.
// Runs Simulation::tick() without GTK/GL and reports timing and a replay hash.
// Positional usage: golnn_bench [ticks] [agents] [food] [world_size]
// Options: --samples N (fresh runs, default 1), --seed N (default 12345)

#include "Simulation.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{
	struct Options
	{
		std::size_t ticks = 1000;
		std::size_t agents = 100;
		std::size_t food = 50;
		float world = 100.0f;
		std::size_t samples = 1;
		std::uint32_t seed = 12345;
		std::size_t workers = 0;
		VoxelSettings voxels;
		bool swim_cost = false, thrust_cost = false;
		std::size_t max_food = 0;
		std::size_t max_agents = 0;
		std::size_t plant_warmup = 0;
		bool legacy_birth = false;
		bool legacy_feeder_birth = false;
		bool incremental_opponent = false, bite_alerts = false;
		std::size_t history_interval = 100;
		std::size_t feeder_window = 60, predator_window = 60;
		float intake_capacity = 0;
		float hit_gain = 5;
		ResponseMutation mutation = ResponseMutation::BASELINE;
		bool custom_environment = false;
		bool fixed_food = false;
		bool energy_learning = true;
		bool sample_frozen_policy = false;
		bool thermoregulation = true;
		bool observations = true;
		std::size_t reverse_after = 0;
		float predator_share = 0.1f;
		float toxic_probability = 0.25f;
		bool flat_metabolism = false;
		bool equal_basal_cost = false;
		bool one_step_credit = false;
// 		std::size_t teacher_ticks = SimulationConfig{}.state_teacher_ticks;
// 		std::size_t ramp_ticks = SimulationConfig{}.state_autonomy_ramp_ticks;
		float propulsion_cost = 0.02f;
		float predator_basal_cost = 0.03f, predator_endurance = 0, shared_endurance = 0;
		float predator_movement_multiplier = 1.0f;
		std::size_t food_lifetime = 1800;
		std::string telemetry_path, agent_log;
		bool mixed_brains = false;
		bool spread_food = false;
		float agent_radius = 0.45f;
		bool linear_inertia = true;
// 		bool teachers = true;
		VisualMotionMode motion = VisualMotionMode::OFF;
		VisualMotionMode opponent = VisualMotionMode::OFF;
		BrainTier brain_tier = BrainTier::SMALL;
// 		bool use_batched_brains = true;
	};

	std::size_t parse_size(const std::string_view value, const char* name)
	{
		std::size_t consumed = 0;
		const unsigned long parsed = std::stoul(std::string(value), &consumed);
		if(consumed != value.size() || parsed == 0)
			throw std::invalid_argument(std::string("invalid ") + name + ": " + std::string(value));
		return parsed;
	}

	std::size_t parse_size_allow_zero(const std::string_view value, const char* name)
	{
		std::size_t consumed = 0;
		const unsigned long parsed = std::stoul(std::string(value), &consumed);
		if(value.starts_with("-") || consumed != value.size()) throw std::invalid_argument(std::string("invalid ") + name);
		return parsed;
	}

	float parse_probability(const std::string_view value)
	{
		std::size_t consumed = 0;
		const float parsed = std::stof(std::string(value), &consumed);
		if(consumed != value.size() || !(parsed >= 0.0f && parsed <= 1.0f))
			throw std::invalid_argument("probability must be between 0 and 1");
		return parsed;
	}

	float parse_nonnegative_float(const std::string_view value, const char* name)
	{
		std::size_t consumed = 0;
		const float parsed = std::stof(std::string(value), &consumed);
		if(consumed != value.size() || parsed < 0.0f)
			throw std::invalid_argument(std::string(name) + " must be non-negative");
		return parsed;
	}

	float parse_world(const std::string_view value)
	{
		std::size_t consumed = 0;
		const float parsed = std::stof(std::string(value), &consumed);
		if(consumed != value.size() || parsed <= 0.0f)
			throw std::invalid_argument("world size must be positive");
		return parsed;
	}

	Options parse_options(int argc, char** argv)
	{
		Options options;
		std::vector<std::string_view> positional;
		for(int i = 1; i < argc; ++i)
		{
			const std::string_view arg(argv[i]);
			if(arg == "--help" || arg == "-h")
			{
				std::cout << "usage: golnn_bench [ticks] [agents] [food] [world_size] "
				             "[--samples N] [--seed N] [--workers N] [--fixed-food | --voxels SIDE] [--swim-cost] [--thrust-cost] [--max-food N] [--max-agents N (0 automatic)] [--plant-warmup TICKS] [--voxel-interval TICKS] [--nutrients MASS] [--light 0..1] [--bottom-temp C (cool patches)] [--surface-temp C (warm patches)] [--diffusion RATE] [--decomposition RATE] [--growth RATE] [--telemetry PATH] [--agent-log PATH] [--history-interval TICKS] [--legacy-predator-birth] [--legacy-feeder-birth] [--incremental-opponent] [--bite-alerts] [--feeder-window TICKS] [--predator-window TICKS] [--intake-capacity ENERGY] [--hit-gain 0..5] [--response-mutation baseline|standard|broad] [--brain-tier small|medium|large|mixed] [--no-teachers] [--spread-food] [--agent-radius R] [--instant-translation] [--visual-motion off|explore|learn] [--opponent-motion off|explore|learn] [--flat-metabolism] [--equal-basal-cost] [--one-step-credit] [--no-energy-learning | --sample-frozen-policy] [--no-thermoregulation] [--no-observation] [--reverse-after TICKS] [--predator-share 0..1] [--toxic-probability 0..1] [--food-lifetime TICKS] [--propulsion-cost ENERGY_PER_UNIT] [--predator-basal-cost RATE] [--predator-endurance ENERGY] [--shared-endurance ENERGY] [--predator-movement-multiplier FACTOR]\n";
				std::exit(0);
			}
			if(arg == "--equal-basal-cost") options.equal_basal_cost = true;
			else if(arg == "--flat-metabolism") options.flat_metabolism = true;
			else if(arg == "--no-teachers") continue; // All runs are autonomous.
			else if(arg == "--agent-radius")
			{
				if(++i >= argc) throw std::invalid_argument("Missing agent radius");
				options.agent_radius = parse_nonnegative_float(argv[i], "agent radius");
			}
			else if(arg == "--instant-translation") options.linear_inertia = false;
			else if(arg == "--spread-food") options.spread_food = true;
			else if(arg == "--visual-motion" || arg == "--opponent-motion")
			{
				auto& mode = arg == "--visual-motion" ? options.motion : options.opponent;
				if(++i >= argc) throw std::invalid_argument("Missing motion mode");
				const std::string_view value(argv[i]);
				if(value == "off") mode = VisualMotionMode::OFF;
				else if(value == "explore") mode = VisualMotionMode::EXPLORE;
				else if(value == "learn") mode = VisualMotionMode::LEARN;
				else throw std::invalid_argument("Unknown visual motion mode");
			}
			else if(arg == "--one-step-credit") options.one_step_credit = true;
// 			else if(arg == "--teacher-ticks" || arg == "--ramp-ticks")
// 			{
// 				if(++i >= argc || argv[i][0] == '-') throw std::invalid_argument("expected nonnegative tick count");
// 				if(arg == "--teacher-ticks") options.teacher_ticks = parse_size_allow_zero(argv[i], "teacher ticks");
// 				else options.ramp_ticks = parse_size(argv[i], "ramp ticks");
// 			}
// 			else if(arg == "--scalar-brains")
// 			{
// 				options.use_batched_brains = false;
// 			}
			else if(arg == "--teacher-ticks" || arg == "--ramp-ticks")
				throw std::invalid_argument("Teacher schedules retired. Use the historical revision for supervised tests.");
			else if(arg == "--scalar-brains") continue; // Compatibility with old scripts.
			else if(arg == "--no-energy-learning" || arg == "--sample-frozen-policy")
			{
				options.energy_learning = false;
				options.sample_frozen_policy = arg == "--sample-frozen-policy";
			}
			else if(arg == "--no-observation") options.observations = false;
			else if(arg == "--reverse-after")
			{
				if(++i >= argc) throw std::invalid_argument("--reverse-after requires a tick count");
				options.reverse_after = parse_size(argv[i], "reversal tick");
			}
			else if(arg == "--no-thermoregulation")
			{
				options.thermoregulation = false;
			}
			else if(arg == "--brain-tier")
			{
				if(++i >= argc) throw std::invalid_argument("--brain-tier requires a value");
				const std::string_view value(argv[i]);
				options.mixed_brains = value == "mixed";
				if(options.mixed_brains || value == "small") options.brain_tier = BrainTier::SMALL;
				else if(value == "medium") options.brain_tier = BrainTier::MEDIUM;
				else if(value == "large") options.brain_tier = BrainTier::LARGE;
				else throw std::invalid_argument("unknown brain tier: " + std::string(value));
			}
			else if(arg == "--fixed-food")
			{
				options.fixed_food = true;
			}
			else if(arg == "--predator-share")
			{
				if(++i >= argc) throw std::invalid_argument("Missing predator share");
				options.predator_share = parse_probability(argv[i]);
			}
			else if(arg == "--toxic-probability")
			{
				if(++i >= argc) throw std::invalid_argument("--toxic-probability requires a value");
				options.toxic_probability = parse_probability(argv[i]);
			}
			else if(arg == "--thrust-cost") options.thrust_cost = true;
			else if(arg == "--swim-cost") options.swim_cost = true;
			else if(arg == "--max-agents")
			{
				if(++i >= argc) throw std::invalid_argument("Missing population ceiling");
				options.max_agents = parse_size_allow_zero(argv[i], "population ceiling");
			}
			else if(arg == "--max-food")
			{
				if(++i >= argc) throw std::invalid_argument("Missing food capacity");
				options.max_food = parse_size_allow_zero(argv[i], "food capacity");
			}
			else if(arg == "--plant-warmup")
			{
				if(++i >= argc) throw std::invalid_argument("Missing plant warmup");
				options.plant_warmup = parse_size_allow_zero(argv[i], "plant warmup");
				options.custom_environment = true;
			}
			else if(arg == "--voxel-interval")
			{
				if(++i >= argc) throw std::invalid_argument("Missing voxel interval");
				options.voxels.interval = parse_size(argv[i], "voxel interval");
				options.custom_environment = true;
			}
			else if(arg == "--voxels")
			{
				if(++i >= argc) throw std::invalid_argument("Missing voxel side");
				options.voxels.side = parse_size(argv[i], "voxel side");
			}
			else if(arg == "--nutrients" || arg == "--light" || arg == "--bottom-temp" || arg == "--surface-temp" || arg == "--diffusion" || arg == "--decomposition" || arg == "--growth")
			{
				if(++i >= argc) throw std::invalid_argument("Missing environment value");
				std::size_t end = 0;
				const double value = std::stod(argv[i], &end);
				if(end != std::string_view(argv[i]).size()) throw std::invalid_argument("Invalid environment value");
				options.custom_environment = true;
				if(arg == "--nutrients") options.voxels.nutrients = value;
				else if(arg == "--light") options.voxels.light = value;
				else if(arg == "--bottom-temp") options.voxels.bottom = value;
				else if(arg == "--surface-temp") options.voxels.surface = value;
				else if(arg == "--diffusion") options.voxels.diffusion = value;
				else if(arg == "--decomposition") options.voxels.decomposition = value;
				else if(arg == "--growth") options.voxels.growth = value;
			}
			else if(arg == "--food-lifetime")
			{
				if(++i >= argc) throw std::invalid_argument("--food-lifetime requires a value");
				options.food_lifetime = parse_size_allow_zero(argv[i], "food lifetime");
			}
			else if(arg == "--predator-basal-cost" || arg == "--predator-endurance" || arg == "--shared-endurance")
			{
				if(++i >= argc) throw std::invalid_argument("Missing predator physiology value");
				const float value = parse_nonnegative_float(argv[i], "predator physiology");
				if(arg == "--predator-basal-cost") options.predator_basal_cost = value;
				else if(arg == "--shared-endurance") options.shared_endurance = value;
				else options.predator_endurance = value;
			}
			else if(arg == "--predator-movement-multiplier")
			{
				if(++i >= argc) throw std::invalid_argument("Missing predator movement multiplier");
				options.predator_movement_multiplier = parse_nonnegative_float(argv[i], "predator movement multiplier");
			}
			else if(arg == "--propulsion-cost")
			{
				if(++i >= argc) throw std::invalid_argument("--propulsion-cost requires a value");
				options.propulsion_cost = parse_nonnegative_float(argv[i], "propulsion cost");
			}
			else if(arg == "--response-mutation")
			{
				if(++i >= argc) throw std::invalid_argument("Missing mutation profile");
				options.mutation = parse_mutation(argv[i]);
			}
			else if(arg == "--legacy-feeder-birth") options.legacy_feeder_birth = true;
			else if(arg == "--legacy-predator-birth") options.legacy_birth = true;
			else if(arg == "--bite-alerts") options.bite_alerts = true;
			else if(arg == "--incremental-opponent") options.incremental_opponent = true;
			else if(arg == "--feeder-window" || arg == "--predator-window")
			{
				if(++i >= argc) throw std::invalid_argument("Missing opponent window");
				const auto ticks = parse_size(argv[i], "opponent window");
				if(arg == "--feeder-window") options.feeder_window = ticks;
				else options.predator_window = ticks;
			}
			else if(arg == "--intake-capacity")
			{
				if(++i >= argc) throw std::invalid_argument("Missing intake capacity");
				options.intake_capacity = parse_nonnegative_float(argv[i], "intake capacity");
			}
			else if(arg == "--hit-gain")
			{
				if(++i >= argc) throw std::invalid_argument("Missing hit gain");
				options.hit_gain = parse_nonnegative_float(argv[i], "hit gain");
			}
			else if(arg == "--history-interval")
			{
				if(++i >= argc) throw std::invalid_argument("Missing history interval");
				options.history_interval = parse_size_allow_zero(argv[i], "history interval");
				if(!options.history_interval) throw std::invalid_argument("History interval must be positive");
			}
			else if(arg == "--agent-log")
			{
				if(++i >= argc) throw std::invalid_argument("Missing individual history path");
				options.agent_log = argv[i];
			}
			else if(arg == "--telemetry")
			{
				if(++i >= argc) throw std::invalid_argument("--telemetry requires a path");
				options.telemetry_path = argv[i];
			}
			else if(arg == "--samples" || arg == "--seed" || arg == "--workers")
			{
				if(++i >= argc) throw std::invalid_argument(std::string(arg) + " requires a value");
				const std::string_view value(argv[i]);
				if(arg == "--samples") options.samples = parse_size(value, "sample count");
				else if(arg == "--workers") options.workers = parse_size(value, "worker count");
				else options.seed = static_cast<std::uint32_t>(parse_size(value, "seed"));
			}
			else if(!arg.empty() && arg[0] == '-')
				throw std::invalid_argument("unknown option: " + std::string(arg));
			else
				positional.push_back(arg);
		}
		if(positional.size() > 4) throw std::invalid_argument("too many positional arguments");
		if(!positional.empty()) options.ticks = parse_size(positional[0], "tick count");
		if(positional.size() > 1) options.agents = parse_size_allow_zero(positional[1], "agent count");
		if(positional.size() > 2) options.food = parse_size_allow_zero(positional[2], "food count");
		if(positional.size() > 3) options.world = parse_world(positional[3]);
		if((options.custom_environment && !options.voxels.side) || (options.voxels.side && options.fixed_food))
			throw std::invalid_argument("Use --voxels SIDE for voxel settings without --fixed-food");
		if(!options.agent_log.empty() && (options.samples != 1 || options.agent_log == options.telemetry_path))
			throw std::invalid_argument("Use one sample and separate individual and population paths");
		return options;
	}

	double run_sample(const Options& options, const std::size_t sample,
	                  state_checksum::type& checksum, std::size_t& final_agents,
	                  std::size_t& final_food)
	{
		SimulationConfig config;
		config.response_mutation = options.mutation;
		if(options.legacy_feeder_birth) config.feeder_birth = Agent::BirthMode::LEGACY;
		if(options.legacy_birth) config.predator_birth = Agent::BirthMode::LEGACY;
		config.bite_alerts = options.bite_alerts;
		config.incremental_opponent = options.incremental_opponent;
		config.feeder_window = options.feeder_window;
		config.predator_window = options.predator_window;
		config.intake_capacity = options.intake_capacity;
		config.predator_hit_gain = options.hit_gain;
		config.voxels = options.voxels;
		config.max_food = options.max_food;
		config.max_agents = options.max_agents;
		config.thrust_cost = options.thrust_cost;
		config.swim_cost = options.swim_cost && !options.thrust_cost;
		config.plant_warmup_ticks = options.plant_warmup;
		config.seed = options.seed;
		if(options.one_step_credit) config.energy_trace_decay = 0.0f;
// 		config.state_teacher_ticks = options.teacher_ticks;
// 		config.state_autonomy_ramp_ticks = options.ramp_ticks;
		if(!options.observations) config.observation_strength = 0;
		config.reverse_profiles_after = options.reverse_after;
		config.worker_count = options.workers;
		config.mixed_brains = options.mixed_brains;
// 		config.teachers_enabled = options.teachers;
		config.spread_initial_food = options.spread_food;
		config.agent_radius = options.agent_radius;
		config.linear_inertia = options.linear_inertia;
		config.visual_motion = options.motion;
		config.opponent_motion = options.opponent;
// 		if(options.teachers && (options.motion != VisualMotionMode::OFF || options.opponent != VisualMotionMode::OFF))
// 			throw std::invalid_argument("Directional motion requires --no-teachers");
		config.brain_tier = options.brain_tier;
// 		config.use_batched_brains = options.use_batched_brains;
		config.publish_render_snapshots = false;
		config.food_regrowth_mode = options.fixed_food ? FoodRegrowthMode::FIXED : FoodRegrowthMode::ADAPTIVE;
		config.energy_reward_learning = options.energy_learning;
		config.sample_frozen_policy = options.sample_frozen_policy;
		config.feeder_group_max_energy_saving = options.thermoregulation ? 0.15f : 0.0f;
		config.predator_spawn_probability = options.predator_share;
		config.toxic_vegetation_probability = options.toxic_probability;
		config.predator_basal_cost = options.equal_basal_cost ? 0.02f : options.predator_basal_cost;
		config.predator_endurance = options.predator_endurance;
		config.shared_endurance = options.shared_endurance;
		if(options.flat_metabolism) config.energy_per_extra_neuron = 0.0f;
		config.movement_energy_cost_per_unit = options.propulsion_cost;
		config.predator_movement_multiplier = options.predator_movement_multiplier;
		config.food_lifetime_ticks = options.food_lifetime;
		config.telemetry_interval_ticks = options.history_interval;
		config.telemetry_path = options.telemetry_path;
		Simulation sim(options.agents, options.food, options.world, config);
		if(!options.agent_log.empty() && !sim.start_agent_history(options.agent_log))
			throw std::runtime_error("Cannot create individual history " + options.agent_log);
		sim.tick(); // Warm caches; every sample starts from the same seeded state.

		const auto t0 = std::chrono::steady_clock::now();
		for(std::size_t i = 0; i < options.ticks; ++i) sim.tick();
		const auto t1 = std::chrono::steady_clock::now();

		const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
		sim.finish_agent_history();
		const EcologyStats stats = sim.ecology_stats();
		checksum = sim.state_checksum();
		final_agents = sim.m_agents.size();
		final_food = sim.m_food.size();
		const double ms_per_tick = total_ms / static_cast<double>(options.ticks);
		std::cout << "workers=" << sim.worker_count() << " sample=" << sample << " total_ms=" << total_ms
		          << " ms_per_tick=" << ms_per_tick
		          << " ticks_per_sec=" << 1000.0 / ms_per_tick
		          << " final_agents=" << final_agents
		          << " final_food=" << final_food
		          << " feeders=" << stats.feeders
		          << " predators=" << stats.predators
		          << " vegetation=" << stats.vegetables
		          << " toxic_vegetation=" << stats.toxic_vegetables
		          << " births=" << stats.total_births
		          << " deaths=" << stats.total_deaths
		          << " vegetation_eaten=" << stats.total_vegetables_eaten
		          << " toxic_vegetation_eaten=" << stats.total_toxic_vegetables_eaten
		          << " declined=" << stats.declined
		          << " toxic_declined=" << stats.toxic_declined
		          << " witnessed=" << stats.witnessed
		          << " food_decayed=" << stats.total_food_decayed
		          << " predation_events=" << stats.total_predation_events
		          << " meat_eaten=" << stats.total_meat_eaten
		          << " predator_turn_deg=" << stats.mean_predator_turn_angle * 180.0 / 3.14159265358979323846
		          << " mean_age=" << stats.mean_age
		          << " mean_energy=" << stats.mean_energy
		          << " nearest_feeder=" << stats.mean_feeder_nearest_distance
		          << " grouped_feeders=" << stats.grouped_feeder_fraction
		          << " autonomy=" << stats.mean_autonomy
		          << " energy_reward=" << stats.mean_energy_reward
		          << " energy_advantage=" << stats.mean_energy_advantage
		          << " rest=" << stats.state_counts[4]
		          << " graze=" << stats.state_counts[5]
		          << " explore=" << stats.state_counts[6]
		          << " investigate=" << stats.state_counts[7];
		for(const auto tier : {BrainTier::SMALL, BrainTier::MEDIUM, BrainTier::LARGE})
		{
			const auto index = static_cast<std::size_t>(tier);
			std::cout << " feeder_" << brain_tier_name(tier) << '=' << stats.feeder_tiers[index]
			          << " predator_" << brain_tier_name(tier) << '=' << stats.predator_tiers[index];
		}
		std::cout << " checksum=0x" << std::hex << checksum << std::dec << '\n';
		return ms_per_tick;
	}
}

int main(int argc, char** argv)
{
	try
	{
		const Options options = parse_options(argc, argv);
		std::cout << "bench: ticks=" << options.ticks
		          << " agents=" << options.agents
		          << " food=" << options.food
		          << " world=" << options.world
		          << " samples=" << options.samples
		          << " seed=" << options.seed
		          << " one_step_credit=" << options.one_step_credit
		          << " teachers=" << 0 << " spread_food=" << options.spread_food
		          << " linear_inertia=" << options.linear_inertia
		          << " opponent_motion=" << visual_motion_name(options.opponent)
		          << " visual_motion=" << visual_motion_name(options.motion)
		          << " teacher_ticks=" << 0 << " ramp_ticks=" << 0
		          << " sample_frozen_policy=" << options.sample_frozen_policy
		          << " energy_learning=" << (options.energy_learning ? "on" : "off")
		          << " thermoregulation=" << (options.thermoregulation ? "on" : "off")
		          << " toxic_probability=" << options.toxic_probability
		          << " observations=" << options.observations
		          << " reverse_after=" << options.reverse_after
		          << " food_lifetime=" << options.food_lifetime
		          << " brain_tier=" << (options.mixed_brains ? "mixed" : brain_tier_name(options.brain_tier))
		          << " batched=" << "no" << '\n';

		std::vector<double> times;
		times.reserve(options.samples);
		state_checksum::type first_checksum = 0;
		bool checksums_match = true;
		for(std::size_t sample = 0; sample < options.samples; ++sample)
		{
			state_checksum::type checksum = 0;
			std::size_t final_agents = 0;
			std::size_t final_food = 0;
			times.push_back(run_sample(options, sample, checksum, final_agents, final_food));
			if(sample == 0) first_checksum = checksum;
			else checksums_match = checksums_match && checksum == first_checksum;
		}

		std::sort(times.begin(), times.end());
		const double median = times.size() % 2 == 0
			? (times[times.size() / 2 - 1] + times[times.size() / 2]) / 2.0
			: times[times.size() / 2];
		std::cout << std::fixed << std::setprecision(4)
		          << "result: median_ms_per_tick=" << median
		          << " min_ms_per_tick=" << times.front()
		          << " max_ms_per_tick=" << times.back()
		          << " median_ticks_per_sec=" << 1000.0 / median
		          << " reproducible=" << (checksums_match ? "yes" : "NO") << '\n';
		return checksums_match ? 0 : 2;
	}
	catch(const std::exception& error)
	{
		std::cerr << "golnn_bench: " << error.what() << '\n';
		return 1;
	}
}
