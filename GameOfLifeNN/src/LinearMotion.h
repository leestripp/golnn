#ifndef LINEAR_MOTION_H
#define LINEAR_MOTION_H

#include "SimulationConfig.h"
#include <algorithm>
#include <glm/glm.hpp>

namespace linear_motion
{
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
