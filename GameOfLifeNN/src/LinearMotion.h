#ifndef LINEAR_MOTION_H
#define LINEAR_MOTION_H

#include "SimulationConfig.h"
#include <algorithm>
#include <glm/glm.hpp>

namespace linear_motion
{
	inline float endurance(const SimulationConfig& config, bool predator)
	{
		if(config.shared_endurance > 0) return config.shared_endurance;
		return predator ? config.predator_endurance : 0.f;
	}

	// Recent propulsion work limits available thrust. Recovery never
	// refunds metabolic energy. Neither target identity nor state enters.
	inline float fatigue_after(float fatigue, float cost, float capacity, float recovery = 0.04f)
	{
		return capacity > 0 ? std::clamp(fatigue + cost - recovery, 0.f, capacity) : 0.f;
	}

	inline float thrust_fraction(float fatigue, float energy, float capacity)
	{
		if(capacity <= 0) return 1.f;
		return (1.f - std::clamp(fatigue / capacity, 0.f, 1.f))
			* std::clamp(energy / 30.f, 0.f, 1.f);
	}

	// Price the active motor force before passive drag, contact and walls.
	// One unit is the default full thrust (0.05 world units/tick squared).
	inline float thrust_units(glm::vec3 request, float speed_limit, const SimulationConfig& config)
	{
		const float throttle = std::min(1.f, glm::length(request) / speed_limit);
		return config.linear_inertia
			? throttle * (std::max(0.f, config.max_linear_acceleration) / 0.05f)
			: throttle;
	}

	// Unit mass, one tick, speed limit one. Price positive kinetic work
	// plus quadratic resistance times distance. Normalize at half speed
	// so cruise costs match the flat rate there. No braking refunds.
	inline float swim_units(float previous, float speed)
	{
		constexpr float resistance = 0.05f;
		const float kinetic = 0.5f * (speed * speed - previous * previous);
		return std::max(0.0f, kinetic + resistance * speed * speed * speed)
			/ (resistance * 0.25f);
	}

	// Work in world axes so a turn cannot rotate existing momentum instantly.
	// A full throttle request produces maximum thrust. Drag acts on the last
	// accepted velocity. Limit the combined change, including during braking.
	inline glm::vec3 advance(glm::vec3 velocity, glm::vec3 request, float speed_limit,
		const SimulationConfig& config)
	{
		const float acceleration = std::max(0.0f, config.max_linear_acceleration);
		const float drag = std::clamp(config.linear_drag, 0.0f, 1.0f);
		const auto thrust = request * (acceleration / speed_limit);
		auto change = thrust - drag * velocity;
		const float magnitude = glm::length(change);
		if(magnitude > acceleration) change *= acceleration / magnitude;
		velocity += change;
		const float speed = glm::length(velocity);
		if(speed > speed_limit) velocity *= speed_limit / speed;
		return velocity;
	}
}

#endif
