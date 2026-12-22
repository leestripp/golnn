#ifndef POLICY_TRACE_H
#define POLICY_TRACE_H

#include "StateChecksum.h"
#include <algorithm>
#include <vector>

// Accumulating eligibility trace for the negative log-policy gradient.
// Reuse the network's backward pass by temporarily directing its additions
// into the trace. Teacher gradients and optimizer batches remain separate.
class PolicyTrace
{
	using Block = std::vector<float>;
	std::vector<Block> m_blocks;

public:
	template<class Visit, class Backward>
	void credit(float decay, float advantage, bool sampled, Visit visit, Backward backward)
	{
		if(m_blocks.empty())
		{
			if(!sampled) return;
			visit([&](Block& batch) { m_blocks.emplace_back(batch.size(), 0.0f); });
		}

		std::size_t index = 0;
		visit([&](Block& batch) {
			auto& trace = m_blocks[index++];
			for(float& value : trace) value *= decay;
			batch.swap(trace);
		});
		auto restore = [&] {
			index = 0;
			visit([&](Block& batch) { batch.swap(m_blocks[index++]); });
		};
		try
		{
			if(sampled) backward();
		}
		catch(...)
		{
			restore();
			throw;
		}
		restore();

		// Normalize the geometric weights to keep steady-state gain bounded.
		const float scale = (1.0f - decay) * advantage;
		if(scale == 0.0f) return;
		index = 0;
		visit([&](Block& batch) {
			const auto& trace = m_blocks[index++];
			for(std::size_t i = 0; i < batch.size(); ++i) batch[i] += scale * trace[i];
		});
	}

	void clear() { m_blocks.clear(); }

	void hash_into(state_checksum::type& hash) const
	{
		for(const auto& block : m_blocks)
			state_checksum::add(hash, std::span<const float>(block));
	}
};

#endif
