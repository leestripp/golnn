#ifndef RESPONSE_MUTATION_H
#define RESPONSE_MUTATION_H

#include <algorithm>
#include <random>
#include <stdexcept>
#include <string_view>

enum class ResponseMutation { BASELINE, STANDARD, BROAD };

inline std::string_view mutation_name(ResponseMutation mode)
{
	if(mode == ResponseMutation::STANDARD) return "standard";
	if(mode == ResponseMutation::BROAD) return "broad";
	return "baseline";
}

inline ResponseMutation parse_mutation(std::string_view name)
{
	for(auto mode : {ResponseMutation::BASELINE, ResponseMutation::STANDARD, ResponseMutation::BROAD})
		if(name == mutation_name(mode)) return mode;
	throw std::invalid_argument("Expected mutation profile baseline, standard or broad");
}

// Use two draws per eligible weight even when skipped, so matched profiles
// share both the selection draw and the direction of any change.
inline void mutate_response(float& weight, ResponseMutation mode, std::mt19937& rng)
{
	if(mode == ResponseMutation::BASELINE) return;
	const bool broad = mode == ResponseMutation::BROAD;
	const float draw = std::uniform_real_distribution<float>(0,1)(rng);
	const float delta = std::uniform_real_distribution<float>(-1,1)(rng);
	if(draw < (broad ? 0.10f : 0.02f))
		weight = std::clamp(weight + delta*(broad ? 0.05f : 0.01f), -1.0f, 1.0f);
}
#endif
