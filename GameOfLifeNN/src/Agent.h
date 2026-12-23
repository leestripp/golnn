#ifndef AGENT_H
#define AGENT_H

#include "ls3DRNN.h"
#include "lsRNN.h"
#include "lsVecTokenizer.h"
#include <glm/glm.hpp>
#include <vector>
#include <cstdint>
#include <random>

#include "StateChecksum.h"
#include "BrainCatalog.h"
#include "Perception.h"
#include "FoodPolicy.h"
#include "VisualMotion.h"

// Forward declaration
class Simulation;

using namespace std;

class Agent
{
public:
	// Define agent types
	enum class BirthMode { SURPLUS, LEGACY };
	enum class AgentType {
		FEEDER,
		PREDATOR
	};
	
	// Define agent states
	enum class State {
		IDLE,
		ROAM,
		HUNT,
		FLEE,
		REST,
		GRAZE,
		EXPLORE,
		INVESTIGATE
	};
	
	Agent(ls3DRNN brain, const glm::mat4& initial_transform, AgentType type, float learning_rate = -1.0f, float initial_energy = -1.0f, size_t state_hidden_dim = 0, std::uint32_t random_seed = std::random_device{}(), BrainTier brain_tier = BrainTier::CUSTOM);
 	
	void update(const Simulation& world);
	bool prepare_update(const Simulation& world);
	void train_movement();
	void clear_policy_credit();
	void finish_update(const Simulation& world, bool defer_cost = false);
	void settle_motion(const Simulation& world);
	bool movement_pending() const { return m_movement_pending; }
	bool has_movement_teacher_target() const { return m_teachers_enabled && m_type == AgentType::FEEDER; }
	BrainTier brain_tier() const { return m_brain_tier; }
	static constexpr float movement_rotation_weight() { return ROTATION_WEIGHT; }
	const std::vector<float>& sampled_movement() const { return m_previous_movement_action; }
	const std::vector<float>& movement_input() const { return m_movement_input; }
	const std::vector<float>& movement_target() const { return m_movement_target; }
	
	bool isDead() const;
	float satiation_energy() const;
	float hunger() const;
	// Intake load is separate from usable energy and reproductive savings.
	float intake_load() const { return m_intake_load; }
	void consume_food_energy(float amount, BirthMode birth = BirthMode::SURPLUS, float capacity = 0);
	float offspring_reserve() const { return m_offspring_reserve; }
	FoodPolicy food_policy;
	bool opponent_visible() const { return m_opponent_visible; }
	float opponent_weight() const { return m_opponent_motion.weights().x; }
	glm::vec2 visual_weights() const { return m_visual_motion.weights(); }
	void remember_meal(glm::vec3 position, float outcome);
	bool accepts_plant(glm::vec2 taste);
	bool sees(glm::vec3 offset) const;
	bool canReproduce(BirthMode birth = BirthMode::SURPLUS) const;
	Agent reproduce(ResponseMutation mode = ResponseMutation::BASELINE, BirthMode birth = BirthMode::SURPLUS);
	// Isolated trials only. Credit the final action and restart without mutation.
	void restart_trial(const Simulation& world, const glm::mat4& start, std::uint32_t seed);
	
	float get_learning_rate() const;
	size_t get_state_brain_hidden_dim() const;
	state_checksum::type checksum() const;
	
	// -- Public State --
	ls3DRNN m_brain;
	glm::mat4 m_transform;
	glm::mat4 m_prev_transform;
	glm::vec3 m_angular_velocity{0.0f}; // Body-local radians per tick
	float m_fatigue = 0;
	float m_thrust_units = 0;
	float m_precontact_speed = 0;
	glm::vec3 m_velocity{0.0f}; // Last accepted world-space movement / MAX_SPEED
	// Observational only. No policy input, inherited credit or RNG draws.
	struct LifeRecord
	{
		std::size_t id = 0, parent = 0, generation = 0, birth = 0;
		std::size_t sightings = 0, first_sight = 0, first_hit = 0, hits = 0;
		std::size_t last_hit = 0, meals = 0, children = 0;
		std::size_t motor_credits = 0, positive_credits = 0;
		double positive_advantage = 0, negative_advantage = 0;
		std::size_t alert_ticks = 0;
		double visible_propulsion = 0, visible_thrust_fraction = 0;
		double overload_cost = 0;
		double projected = 0, travel = 0, propulsion = 0;
		float initial_weight = 0;
		float opponent_delta = 0, plant_delta = 0;
		int changed_weights = 0;
		glm::vec3 displacement{0};
		const char* cause = "energy";
	};
	LifeRecord m_life;
	bool past_lifespan() const { return m_age > MAX_AGE; }
	float m_energy;
	double m_minerals = 1; // Separate from usable energy. Split at birth.
	int m_age;
	State m_state;	 // The current state of the agent
	float m_autonomy = 0.0f; // 0 = teacher-selected, 1 = network-selected
	// Generic outcome telemetry for the previous policy transition. These are
	// energy deltas only: no food-type or social-behaviour labels are involved.
	float m_last_energy_reward = 0.0f;
	float m_last_energy_advantage = 0.0f;
	glm::vec3 m_color; // Final color for visualization, adjusted for energy
	AgentType m_type;  // The type of agent
 	
	// Versioned layout is documented in Perception.h. v3 preserves v1 channels
	// and appends motion, goal, energy-trend, density, and proximity signals.
	static constexpr size_t PERCEPTION_VECTOR_SIZE = perception::COUNT;

	// State Brain Parameters
	static constexpr size_t NUM_ENERGY_BINS = 4;
	static constexpr size_t NUM_DISTANCE_BINS = 4;		// For enemy distance
	static constexpr size_t NUM_FOOD_DISTANCE_BINS = 4;   // For food distance
	static constexpr size_t STATE_BRAIN_INPUT_DIM = perception::STATE_INPUT_COUNT;
	static constexpr size_t NUM_STATES = 8;
	static constexpr float FRIEND_DETECTION_RADIUS_SQ = 100.0f;
	// State brain hidden layer size is now randomized on creation
	static constexpr size_t MIN_STATE_NEURONS = 4;
	static constexpr size_t MAX_STATE_NEURONS = 32;
	
	std::vector<float> m_perception; // scratch, reused every tick by perceive()
	std::vector<float> m_state_input_scratch; // scratch, reused every tick by train_state_brain()

private:
	State update_state_transitions(const Simulation& world);
	void prepare_state_input(const Simulation& world);
	State select_state(const Simulation& world, State teacher_state);
	void prepare_brain_target(std::vector<float>& perception_vector);
	void train_state_brain(State teacher_state);
	float metabolic_energy_decay(const Simulation& world);
	void learn_from_energy_reward(const Simulation& world, float energy_delta);
	// Fills and returns the reused m_perception scratch buffer. update() writes
	// the state one-hot indices [27-30] into it after calling this.
	std::vector<float>& perceive(const Simulation& world);

	// These are the target positions for the RNN inputs, updated each tick.
	// They are set to zero if no target is available in the current state.
	// The world origin is a valid observation.
	static constexpr int MEAL_MEMORY_TICKS = 30;
	glm::vec3 m_meal_position{0.0f};
	float m_meal_outcome = 0.0f;
	int m_meal_ticks = 0;
	bool m_found_food = false;
	bool m_found_threat = false;
	glm::vec3 m_food_pos;
	glm::vec3 m_threat_pos;	   // Position of predator to flee from, or prey to hunt
	BrainTier m_brain_tier;
	VisualMotion m_visual_motion;
	VisualMotion m_opponent_motion;
	bool m_opponent_visible = false;
	bool m_teachers_enabled = true;
	bool m_movement_pending = false;
	void prepare_movement_input(const Simulation& world);
	std::vector<float> m_movement_input;
	std::vector<float> m_movement_target;
	
	glm::vec3 m_base_color;	  // Base color determined by agent type
	std::size_t m_extra_neurons = 0;
	float m_energy_trend = 0.0f; // Smoothed energy delta, normalized in perception
	float m_intake_load = 0;
	float m_offspring_reserve = 0;
	float m_previous_tick_energy = 0.0f;
	float m_learning_rate;	 // Each agent has its own learning rate
	std::mt19937 m_rng; // Per-agent stream: safe for parallel updates and reproduction
	size_t m_state_brain_hidden_dim; // Number of neurons in the state brain's hidden layer
	lsRNN m_state_brain;	   // New state-selection brain

	// One-transition policy memory. The action is selected from the state-policy
	// softmax, then reinforced/discouraged by the next tick's actual energy delta.
	std::vector<float> m_previous_policy_input;
	std::size_t m_previous_policy_action = 0;
	bool m_policy_action_pending = false;
	// Predator movement uses the same energy outcome as the state policy, but
	// credits the previously sampled continuous action instead of a teacher target.
	std::vector<float> m_previous_movement_input;
	std::vector<float> m_previous_movement_action;
	glm::mat4 m_previous_movement_state{1.0f};
	bool m_movement_action_pending = false;
	float m_energy_reward_baseline = 0.0f;
	std::vector<std::size_t> m_group_neighbour_scratch;
	
	// batch learning
	size_t m_gradient_accumulation_step;
	static constexpr size_t BATCH_SIZE = 30; // Collect gradients for 30 ticks before updating
	
	// Simulation Parameters
	static constexpr float INITIAL_ENERGY = 100.0f;
	static constexpr int MAX_AGE = 5000;
	static constexpr float MAX_SPEED = 1.0f;
	static constexpr float ROTATION_LERP_FACTOR = 0.25f;
	
	static constexpr float ROTATION_WEIGHT = 0.25f;
	
	// --- Mutation Parameters ---
	static constexpr float MUTATION_RATE = 0.02f;   // 2% chance for a weight/bias to mutate
	static constexpr float MUTATION_AMOUNT = 0.01f; // Max change during mutation
	
	// Agent Type Specific Parameters
	static constexpr float FEEDER_ENERGY_DECAY = 0.02f;
	
	static constexpr float FEEDER_ENERGY_TO_REPRODUCE = 110.0f;
	static constexpr float PREDATOR_ENERGY_TO_REPRODUCE = 130.0f;
	float newborn_energy() const
	{
		return (m_type == AgentType::PREDATOR ? PREDATOR_ENERGY_TO_REPRODUCE : FEEDER_ENERGY_TO_REPRODUCE) / 2;
	}
	static constexpr float SATIATION_RESERVE_MULTIPLIER = 1.5f;
	static constexpr float OVEREATING_EXCESS_PENALTY = 0.25f;
	

	
	// New Sensor Parameters
	static constexpr float BOUNDARY_THRESHOLD = 1.0f;
	static constexpr float DENSITY_RADIUS_SQ = 1.0f;
	static constexpr float FOOD_DENSITY_RADIUS_SQ = 100.0f;
	static constexpr float BOUNDARY_AWARENESS_DISTANCE = 10.0f;
};

#endif // AGENT_H
