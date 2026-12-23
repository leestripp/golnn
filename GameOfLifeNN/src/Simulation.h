#ifndef SIMULATION_H
#define SIMULATION_H

#include <vector>
#include <glm/glm.hpp>
#include <mutex>
#include <memory>
#include <atomic>
#include <array>
#include <iosfwd>
#include <random>

#include "SimulationConfig.h"
#include "StateChecksum.h"
#include "Agent.h"
#include "RenderSnapshot.h"

class ThreadPool;

#include "SpatialGrid.h"

// Define food types
enum FoodType : size_t {
    VEGETABLE = 0,
    MEAT = 1,
    TOXIC_VEGETABLE = 2
};

// A simple struct to represent food in the world
struct Food {
	size_t m_food_type;
    glm::vec3 position;
	std::size_t age_ticks = 0;
	float variation = 0.0f;
	double minerals = 1;
};

// A simple struct to represent a sound event in the world for one tick
struct SoundEvent {
    glm::vec3 position;
    float intensity;
    bool distress = false;
};

class Simulation
{
public:
	// Call before starting the tick thread and after joining it.
	bool start_history(const std::string& path);
	void finish_history();
	bool start_agent_history(const std::string& path);
	void finish_agent_history();
    Simulation(size_t initial_agents, size_t initial_food, float world_size, SimulationConfig config = {});
	~Simulation();
	
    // The main function that runs one step of the simulation
    void tick();
	
    // Spawns a specified number of new agents during runtime
    void spawn_new_agents(size_t count);
    // Spawns a specified number of new food items during runtime
    void spawn_new_food(size_t count, float food_area_scale = 0.8f);
	
    // Public State
    // Agents and food are public so the main loop can access them for rendering
    std::vector<Agent> m_agents;
    std::vector<Food> m_food;
    std::vector<SoundEvent> m_sound_events; // New events from this tick's interactions
    std::vector<SoundEvent> m_audible_sound_events; // Previous tick, sensed now
    const float m_world_size;
    std::mutex m_data_mutex; // Mutex to protect agent/food vectors during access

    // Spatial indices over agents and food, partitioned by type and rebuilt
    // each tick. Agents query these instead of linearly scanning m_agents /
    // m_food, and each sensor only visits the grid holding the types it can
    // actually detect. Cell size matches the largest local sensor radius
    // (scent/sound = 30 units).
    SpatialGrid m_feeder_grid;
    SpatialGrid m_predator_grid;
    SpatialGrid m_vegetable_grid;
    SpatialGrid m_meat_grid;
    SpatialGrid m_sound_grid;
    static constexpr float SPATIAL_CELL_SIZE = 30.0f;
    void rebuild_spatial_grids();
	state_checksum::type state_checksum() const;
	const VoxelWorld& environment() const { return m_voxels; } // Headless, between ticks only.
	const SimulationConfig& get_config() const { return m_config; }
	std::size_t worker_count() const;
	EcologyStats ecology_stats() const;
	glm::vec2 plant_visual(const Food& food) const;
	glm::vec2 plant_odor(const Food& food, float distance_sq) const;
	glm::vec2 plant_taste(const Food& food) const;
	std::shared_ptr<const WorldSnapshot> render_snapshot() const
	{
		return m_render_snapshot.load();
	}
	void set_brain_tier(BrainTier tier);
	void select_mixed_brains();
	// Runtime experiment controls. Setters serialize with tick() so GUI changes
	// cannot race worker brains, food spawning, or metabolism.
	void set_energy_reward_learning(bool enabled);
	void set_toxic_vegetation_probability(float probability);
	void set_feeder_group_energy_saving(float maximum_fraction);
	void set_food_lifetime_ticks(std::size_t ticks);
	const glm::mat4& sensed_agent_transform(std::size_t index) const
	{
		return m_agent_transform_snapshot[index];
	}
	
private:
    // Helper functions for the simulation loop
	void update_food_decay();
	void update_food_regrowth();
// 	void train_movement_brains();
	void write_telemetry(bool force = false);
	void write_header();
	void record_agent(const Agent& agent, const char* event, std::size_t tick);
	void sample_agents();
	std::unique_ptr<std::ofstream> m_agent_log;
	std::size_t m_next_id = 1;
	bool m_history = false;
	void publish_render_snapshot();
	void rebuild_agent_grids();
	void resolve_contacts(bool swept);
	SpatialGrid m_contact_grid;
	std::size_t m_contact_corrections = 0;
	bool m_new_bodies = true;
	void rebuild_food_grids();
    void handle_agent_interactions();
    void cleanup_dead_agents_and_spawn_offspring();
    void spawn_food(size_t count, float food_area_scale, FoodType type = FoodType::VEGETABLE,
		bool mix_vegetation = false, bool stratified = false);
    void spawn_agents_internal(size_t count);
    void spawn_initial_agents(size_t count);
	
    size_t m_food_spawn_timer; // Timer for food regrowth
	
	// S	tatic variables for simulation parameters
	static constexpr float MIN_DIST_TO_EAT_SQ = 1.0f;			// Squared distance to eat food (1 unit)
	static constexpr float PREDATION_DISTANCE_SQ = 1.0f;			// Squared distance for a predator to attack (1 unit)
	// Predation is now a direct energy transfer. The drain from prey equals the gain for the predator.
	static constexpr float PREDATION_DAMAGE = 5.0f;	// Feeder damage independent of intake
	SimulationConfig m_config;
	std::size_t m_memory_ceiling = 0;
	std::size_t m_blocked_births = 0;
	std::size_t m_blocked_spawns = 0;
	VoxelWorld m_voxels;
	std::size_t m_grown = 0, m_initial_plants = 0;
	std::mt19937 m_rng;
	std::mt19937 m_plant_rng;
	bool m_profiles_swapped = false;
	struct Meal
	{
		std::size_t food_index = 0;
		float outcome = 0;
		bool occurred = false;
	};
	std::vector<Meal> m_meals;
	void observe_meals();
	std::size_t m_declined = 0;
	std::size_t m_toxic_declined = 0;
	std::size_t m_witnessed = 0;
	std::unique_ptr<ThreadPool> m_thread_pool;

	// Frozen before the parallel update phase. Agents sense other agents from
	// this snapshot, never from transforms being mutated by other workers.
	std::vector<glm::mat4> m_agent_transform_snapshot;

	// Reused interaction-phase scratch; capacities persist across ticks.
	std::vector<bool> m_food_eaten_scratch;
	std::vector<Agent*> m_predator_scratch;
	std::vector<Agent*> m_feeder_scratch;

// 	struct MovementBatch
// 	{
// 		std::vector<Agent*> agents;
// 		std::vector<ls3DRNN*> brains;
// 		std::vector<const std::vector<float>*> commands;
// 		std::vector<const std::vector<float>*> targets;
// 	};
// 	std::array<MovementBatch, BRAIN_TIER_COUNT> m_movement_batches;
	std::vector<Agent> m_offspring_scratch;

	std::size_t m_tick_count = 0;
	std::size_t m_total_births = 0;
	std::size_t m_total_deaths = 0;
	std::size_t m_total_vegetables_eaten = 0;
	std::size_t m_total_toxic_vegetables_eaten = 0;
	std::size_t m_total_food_decayed = 0;
	std::size_t m_total_predation_events = 0;
	std::size_t m_feeder_attacks = 0;
	OpponentMotionStats m_feeder_motion, m_predator_motion;
	std::size_t m_total_meat_eaten = 0;
	double m_total_predator_turn_angle = 0.0;
	std::size_t m_predator_turn_samples = 0;
	std::size_t m_vegetables_eaten_since_balance = 0;
	std::unique_ptr<std::ofstream> m_telemetry_output;

	// Two reusable slots avoid steady-state render allocation. If a renderer
	// still holds the next slot, allocate a replacement instead of mutating it.
	std::array<std::shared_ptr<WorldSnapshot>, 2> m_render_snapshot_storage{
		std::make_shared<WorldSnapshot>(), std::make_shared<WorldSnapshot>()};
	std::size_t m_render_write_index = 0;
	std::atomic<std::shared_ptr<const WorldSnapshot>> m_render_snapshot;
};

#endif // SIMULATION_H
