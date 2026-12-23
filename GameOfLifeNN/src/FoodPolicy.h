#ifndef FOOD_POLICY_H
#define FOOD_POLICY_H

#include <algorithm>
#include <array>
#include <cmath>
#include <glm/glm.hpp>
#include "StateChecksum.h"
#include "ResponseMutation.h"

// A two-input value predictor shared by taste and observational learning.
// It never receives plant types, teacher actions, or an observer reward.
class FoodPolicy
{
public:
	float probability(glm::vec2 taste) const
	{
		return 1.0f / (1.0f + std::exp(-4.0f * glm::dot(m_weights, taste)));
	}

	void taste(glm::vec2 profile, float outcome, float rate)
	{
		m_weights += update(profile, outcome, rate);
	}

	// Retain a bounded trace of witnessed prediction errors. The full credit
	// for each sighting is distributed evenly over the following 30 ticks.
	void witness(glm::vec2 smell, float outcome, float rate)
	{
		m_trace[m_cursor] += update(smell, outcome, rate) / static_cast<float>(m_trace.size());
		m_remaining = m_trace.size();
	}

	void advance(bool learning)
	{
		if(!m_remaining) return;
		if(!learning)
		{
			m_trace.fill(glm::vec2(0));
			m_remaining = 0;
			return;
		}
		for(const auto& delta : m_trace) m_weights += delta;
		m_weights = glm::clamp(m_weights, -1.0f, 1.0f);
		m_cursor = (m_cursor + 1) % m_trace.size();
		m_trace[m_cursor] = glm::vec2(0);
		--m_remaining;
	}

	glm::vec2 weights() const { return m_weights; }
	void mutate(ResponseMutation mode, std::mt19937& rng)
	{
		mutate_response(m_weights.x, mode, rng);
		mutate_response(m_weights.y, mode, rng);
	}

	void inherit(const FoodPolicy& parent) { m_weights = parent.m_weights; }

	void checksum(state_checksum::type& hash) const
	{
		state_checksum::add(hash, m_weights.x);
		state_checksum::add(hash, m_weights.y);
		state_checksum::add(hash, m_remaining);
		if(!m_remaining) return;
		state_checksum::add(hash, m_cursor);
		for(const auto& delta : m_trace)
		{
			state_checksum::add(hash, delta.x);
			state_checksum::add(hash, delta.y);
		}
	}

private:
	glm::vec2 update(glm::vec2 profile, float outcome, float rate) const
	{
		return rate * (outcome - glm::dot(m_weights, profile)) * profile;
	}

	glm::vec2 m_weights{0};
	std::array<glm::vec2, 30> m_trace{};
	std::size_t m_cursor = 0;
	std::size_t m_remaining = 0;
};

#endif
