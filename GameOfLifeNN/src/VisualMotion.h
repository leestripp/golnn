#ifndef VISUAL_MOTION_H
#define VISUAL_MOTION_H

#include "StateChecksum.h"
#include "ResponseMutation.h"
#include <glm/glm.hpp>
#include <random>
#include <string_view>

enum class VisualMotionMode { OFF, EXPLORE, LEARN };

inline std::string_view visual_motion_name(VisualMotionMode mode)
{
	switch(mode)
	{
		case VisualMotionMode::LEARN: return "learn";
		case VisualMotionMode::EXPLORE: return "explore";
		default: return "off";
	}
}

// One perturbation per window. Keep its RNG independent of bites and the
// neural policies, and keep it out of the weights inherited by children.
class VisualMotion
{
public:
	explicit VisualMotion(std::uint32_t seed) : m_seed(seed) {}

private:
	void start_window(bool learning, bool scalar)
	{
		if(m_ticks == 0)
		{
			std::mt19937 rng((m_seed + m_window++) ^ 0xa13fe49u);
			std::normal_distribution<float> normal;
			m_noise.x = normal(rng);
			m_noise.y = scalar ? 0.0f : normal(rng);
		}
		m_learning = learning;
		++m_ticks;
	}

public:
	float begin_opponent_step(bool visible, bool learning)
	{
		// No parameter was sampled until an opponent was seen. Once started,
		// finish the window even if contact ends before the outcome arrives.
		if(!visible && !m_ticks) return 0.0f;
		start_window(learning, true);
		m_visible = visible;
		return visible ? m_weights.x + 0.2f * m_noise.x : 0.0f;
	}

	float begin_step(glm::vec2 traits, bool learning)
	{
		start_window(learning, false);
		// As in the continuous pilot, use the last observed profile to
		// weight the current local bearing. No observation means no bias.
		const float gain = glm::dot(m_weights + 0.2f * m_noise, m_previous);
		m_previous = traits;
		return gain;
	}

	void credit(float reward, std::size_t window_ticks = 60,
		bool incremental = false, float decay = 0.9f)
	{
		if(!m_ticks) return;
		m_return += reward;
		if(incremental && m_learning)
		{
			// The same noise drives every visible step of this experiment.
			// Fade its eligibility after sight is lost. Spread the prior
			// window baseline over steps and never credit the return twice.
			m_trace = m_visible ? 1.f : m_trace * std::clamp(decay, 0.f, 1.f);
			const float advantage = reward - m_baseline / static_cast<float>(window_ticks);
			m_weights.x = std::clamp(m_weights.x + 0.1f * advantage * m_noise.x * m_trace, -1.f, 1.f);
		}
		if(m_ticks < window_ticks) return;
		if(m_learning)
		{
			const float advantage = m_return - m_baseline;
			m_baseline += 0.1f * advantage;
			if(!incremental) m_weights = glm::clamp(m_weights + 0.1f * advantage * m_noise, -1.0f, 1.0f);
		}
		m_ticks = 0;
		m_return = m_trace = 0;
		m_visible = false;
	}

	void discard_pending()
	{
		m_visible = false;
		m_trace = 0;
		m_ticks = 0;
		m_return = 0;
		m_previous = glm::vec2(0);
		m_noise = glm::vec2(0);
		m_learning = false;
	}

	glm::vec2 weights() const { return m_weights; }
	void mutate(ResponseMutation mode, std::mt19937& rng, bool scalar)
	{
		mutate_response(m_weights.x, mode, rng);
		if(!scalar) mutate_response(m_weights.y, mode, rng);
	}

	void inherit(const VisualMotion& parent) { m_weights = parent.m_weights; }

	void checksum(state_checksum::type& hash) const
	{
		if(m_trace != 0) state_checksum::add(hash, m_trace);
		if(m_visible) state_checksum::add(hash, std::uint64_t{1});
		if(!m_window && m_weights == glm::vec2(0)) return;
		for(float value : {m_weights.x, m_weights.y, m_noise.x, m_noise.y,
			m_previous.x, m_previous.y, m_return, m_baseline})
			state_checksum::add(hash, value);
		for(auto value : {m_seed, m_window, m_ticks, static_cast<std::uint32_t>(m_learning)})
			state_checksum::add(hash, static_cast<std::uint64_t>(value));
	}

private:
	std::uint32_t m_seed, m_window = 0, m_ticks = 0;
	glm::vec2 m_weights{0}, m_previous{0}, m_noise{0};
	float m_return = 0, m_baseline = 0;
	bool m_learning = false, m_visible = false;
	float m_trace = 0;
};

#endif
