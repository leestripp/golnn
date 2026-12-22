#ifndef ANGULAR_MOTION_H
#define ANGULAR_MOTION_H

#include "SimulationConfig.h"
#include <algorithm>
#include <cmath>
#include <glm/gtc/quaternion.hpp>

namespace angular_motion
{
	inline glm::vec3 limit(glm::vec3 value, float maximum)
	{
		const float length = glm::length(value);
		return length > maximum ? value * (maximum / length) : value;
	}

	// The network requests a local turn. Integrate the shortest rotation in
	// radians per tick, capping the combined vector rather than each axis.
	inline void advance(const glm::mat4& previous, glm::mat4& proposed,
		glm::vec3& velocity, const SimulationConfig& config)
	{
		const auto orientation = glm::normalize(glm::quat_cast(glm::mat3(previous)));
		auto turn = glm::normalize(glm::conjugate(orientation) * glm::quat_cast(glm::mat3(proposed)));
		if(turn.w < 0.0f) turn = -turn;
		const glm::vec3 axis(turn.x, turn.y, turn.z);
		const float sine = glm::length(axis);
		const glm::vec3 request = sine > 1e-7f
			? axis * (2.0f * std::atan2(sine, turn.w) / sine) : glm::vec3(0.0f);

		const float drag = std::clamp(config.angular_drag, 0.0f, 1.0f);
		const float acceleration = glm::radians(std::max(0.0f, config.max_angular_acceleration_deg));
		const float speed = glm::radians(std::max(0.0f, config.max_angular_speed_deg));
		// Include braking in the acceleration budget, even during a reversal.
		velocity += limit(request - drag * velocity, acceleration);
		velocity = limit(velocity, speed);
		const float angle = glm::length(velocity);
		auto next = orientation;
		if(angle > 1e-7f)
			next = glm::normalize(orientation * glm::angleAxis(angle, velocity / angle));
		else velocity = glm::vec3(0.0f);

		// Preserve the motor's translation exactly.
		const auto rotation = glm::mat4_cast(next);
		for(int i = 0; i < 3; ++i) proposed[i] = rotation[i];
	}
}

#endif
