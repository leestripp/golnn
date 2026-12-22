#ifndef SENSOR_MOTION_H
#define SENSOR_MOTION_H

#include <algorithm>
#include <array>
#include <cmath>
#include <glm/glm.hpp>
#include <random>

// Experimental controller for a single visible landmark. The model never
// sees the landmark's world coordinates, nutritional label or contact flag.
class SensorMotion
{
public:
	enum class Mode { FROZEN, MATRIX, TIED, PREDICTIVE, TRAITS };

	explicit SensorMotion(Mode mode) : m_mode(mode) {}

	glm::mat3 begin(std::uint32_t stream, bool training)
	{
		m_previous_visible = false;
		m_noise.fill(0);
		if(m_mode == Mode::FROZEN) return glm::mat3(0);
		const bool matrix = m_mode == Mode::MATRIX;
		const int dimensions = matrix ? 9 : (m_mode == Mode::TRAITS ? 2 : 1);
		const float sigma = matrix ? 0.2f / std::sqrt(3.0f) : 0.2f;
		if(training)
		{
			std::mt19937 rng(stream ^ 0xa13fe49u);
			std::normal_distribution<float> normal;
			for(int i = 0; i < dimensions; ++i) m_noise[i] = normal(rng);
		}
		if(m_mode == Mode::TRAITS) return glm::mat3(0);
		if(matrix)
		{
			glm::mat3 projection(0);
			for(int i = 0; i < 9; ++i)
				projection[i / 3][i % 3] = m_parameters[i] + sigma * m_noise[i];
			return projection;
		}
		const auto basis = m_mode == Mode::TIED ? glm::mat3(1) : glm::transpose(m_model);
		return basis * (m_parameters[0] + sigma * m_noise[0]);
	}

	float visual_gain(glm::vec2 traits) const
	{
		const glm::vec2 weights(m_parameters[0] + 0.2f * m_noise[0], m_parameters[1] + 0.2f * m_noise[1]);
		return m_mode == Mode::TRAITS ? glm::dot(weights, traits) : weights.x;
	}

	// Compare two successive sensor readings in the earlier body's axes.
	// The action at the current tick can only be scored on the next tick.
	void observe(glm::vec3 relative, glm::mat3 orientation, glm::vec3 action)
	{
		if(m_mode != Mode::PREDICTIVE) return;
		const bool visible = glm::dot(relative, relative) > 0;
		if(visible && m_previous_visible)
		{
			const auto change = glm::transpose(m_orientation) * orientation * relative - m_relative;
			const auto error = change - m_model * m_action;
			m_model += glm::outerProduct(error, m_action)
				* (0.25f / (0.01f + glm::dot(m_action, m_action)));
		}
		m_previous_visible = visible;
		m_orientation = orientation;
		m_relative = relative;
		m_action = action;
	}

	void finish(float energy_return)
	{
		if(m_mode == Mode::FROZEN) return;
		const float advantage = energy_return - m_baseline;
		m_baseline += 0.1f * advantage;
		for(std::size_t i = 0; i < m_parameters.size(); ++i)
			m_parameters[i] = std::clamp(m_parameters[i] + 0.1f * advantage * m_noise[i], -1.0f, 1.0f);
	}

private:
	Mode m_mode;
	std::array<float, 9> m_parameters{}, m_noise{};
	float m_baseline = 0;
	glm::mat3 m_model{0}, m_orientation{1};
	glm::vec3 m_relative{0}, m_action{0};
	bool m_previous_visible = false;
};

#endif
