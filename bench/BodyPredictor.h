#ifndef BODY_PREDICTOR_H
#define BODY_PREDICTOR_H

#include "ls3DRNN.h"
#include <glm/glm.hpp>
#include <algorithm>
#include <stdexcept>

// Experimental forward model. Its own weights persist across trials, and its
// prediction errors also train the motor network's shared hidden layers.
class BodyPredictor
{
	std::vector<glm::vec3> m_weights;
	std::vector<float> m_input;
	std::vector<float> m_gradient;

public:
	explicit BodyPredictor(std::size_t hidden)
		: m_weights(hidden + 3, glm::vec3(0)), m_input(hidden + 3), m_gradient(hidden) {}

	glm::vec3 predict(const ls3DRNN& brain, glm::vec3 action)
	{
		const auto features = brain.last_motor_features();
		if(features.size() != m_gradient.size()) throw std::logic_error("Wrong motor feature count");
		std::copy(features.begin(), features.end(), m_input.begin());
		for(int i = 0; i < 3; ++i) m_input[features.size() + i] = 5.0f * action[i];
		glm::vec3 prediction(0);
		for(std::size_t i = 0; i < m_input.size(); ++i) prediction += m_input[i] * m_weights[i];
		return prediction;
	}

	void learn(ls3DRNN& brain, glm::vec3 error)
	{
		for(std::size_t i = 0; i < m_gradient.size(); ++i)
			m_gradient[i] = glm::dot(m_weights[i], error);
		brain.accumulate_feature_gradient(m_gradient);
		float norm = 1.0f;
		for(float value : m_input) norm += value * value;
		for(std::size_t i = 0; i < m_input.size(); ++i)
			m_weights[i] -= (0.05f / norm) * m_input[i] * error;
	}
};

#endif
