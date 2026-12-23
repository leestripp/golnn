#ifndef VOXEL_WORLD_H
#define VOXEL_WORLD_H

#include "StateChecksum.h"
#include <glm/glm.hpp>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

struct VoxelSettings
{
	std::size_t side = 0; // Zero keeps the legacy environment.
	std::size_t interval = 30; // Simulation ticks. Rates below are per 30 ticks.
	double nutrients = 8000;
	double bottom = 4, surface = 24, light = 1;
	double diffusion = 0.08, decomposition = 0.05, growth = 0.04;
};

class VoxelWorld
{
public:
	struct Cell
	{
		double dissolved = 0, organic = 0, biomass = 0;
		double temperature = 0, light = 0;
	};

	VoxelWorld(VoxelSettings settings, float width, unsigned seed)
		: m_settings(settings), m_width(width), m_rng(seed ^ 0xcde2335u)
	{
		const auto n = settings.side;
		if(!n) return;
		auto valid = [](double v, double lo, double hi) { return v >= lo && v <= hi; };
		if(settings.interval < 1 || settings.interval > 30 || n > 64 || !(width > 0 && std::isfinite(width)) || !valid(settings.nutrients, 0, 1e9)
			|| !valid(settings.bottom,-50,100) || !valid(settings.surface,-50,100)
			|| !valid(settings.light,0,1) || !valid(settings.diffusion,0,1.0/6)
			|| !valid(settings.decomposition,0,1) || !valid(settings.growth,0,1))
			throw std::invalid_argument("Invalid voxel settings");
		// At most one reference step keeps the six-face diffusion bound stable.
		const double dt = double(settings.interval)/30;
		m_settings.diffusion *= dt;
		m_settings.growth *= dt;
		if(settings.interval != 30)
			m_settings.decomposition = 1-std::pow(1-settings.decomposition,dt);
		m_cells.resize(n*n*n);
		m_delta.resize(m_cells.size());
		for(std::size_t i=0; i<m_cells.size(); ++i)
		{
			auto& c = m_cells[i];
			const double y = (double(i/n%n)+0.5)/double(n);
			c.temperature = std::lerp(settings.bottom, settings.surface, y);
			c.light = settings.light * y;
			c.dissolved = settings.nutrients / double(m_cells.size());
		}
	}

	const auto& cells() const { return m_cells; }
	bool active() const { return !m_cells.empty(); }
	std::size_t index(glm::vec3 pos) const
	{
		const auto n = m_settings.side;
		auto axis = [&](float x) {
			return std::min(n-1, std::size_t(std::clamp(x/m_width+0.5f,0.f,1.f)*float(n)));
		};
		return axis(pos.x)+n*(axis(pos.y)+n*axis(pos.z));
	}
	void deposit(glm::vec3 pos, double amount) { m_cells.at(index(pos)).organic += amount; }

	// One environmental step. Each internal face carries equal and opposite flux.
	template<class Emit>
	void advance(Emit emit)
	{
		if(!active()) return;
		const auto n = m_settings.side;
		std::fill(m_delta.begin(), m_delta.end(), 0.0);
		for(std::size_t i=0; i<m_cells.size(); ++i)
		{
			auto exchange = [&](std::size_t j) {
				const double flux = (m_cells[i].dissolved-m_cells[j].dissolved)*m_settings.diffusion;
				m_delta[i] -= flux;
				m_delta[j] += flux;
			};
			if(i%n) exchange(i-1);
			if(i/n%n) exchange(i-n);
			if(i/(n*n)) exchange(i-n*n);
		}
		// Rotate allocation order so a full food buffer does not favour low indices.
		const auto start = std::uniform_int_distribution<std::size_t>(0,m_cells.size()-1)(m_rng);
		for(std::size_t k=0; k<m_cells.size(); ++k)
		{
			const auto i = (start+k)%m_cells.size();
			auto& c = m_cells[i];
			const double released = c.organic*m_settings.decomposition;
			c.organic -= released;
			c.dissolved = std::max(0.0,c.dissolved+m_delta[i]+released);
			const double offset = (c.temperature-22)/18;
			const double suitability = c.light*std::max(0.0,1-offset*offset);
			// Sparse germination lets nearby cells supply a growing plant by diffusion.
			if(c.biomass == 0 && (suitability == 0 || c.dissolved == 0 ||
				std::uniform_real_distribution<double>(0,1)(m_rng) >=
					m_settings.growth*suitability*std::min(c.dissolved,1.0))) continue;
			const double uptake = std::min({1-c.biomass,c.dissolved,m_settings.growth*suitability});
			c.dissolved -= uptake;
			c.biomass += uptake;
			if(c.biomass < 1) continue;
			auto coord = [&](std::size_t a) {
				return ((float(a)+std::uniform_real_distribution<float>(0.01f,0.99f)(m_rng))/float(n)-0.5f)*m_width;
			};
			const glm::vec3 pos{coord(i%n),coord(i/n%n),coord(i/(n*n))};
			if(emit(pos)) c.biomass = 0;
		}
	}
	void hash(state_checksum::type& h) const
	{
		for(const auto& c : m_cells)
			for(double v : {c.dissolved,c.organic,c.biomass,c.temperature,c.light}) state_checksum::add(h,v);
	}
private:
	VoxelSettings m_settings;
	float m_width;
	std::mt19937 m_rng;
	std::vector<Cell> m_cells;
	std::vector<double> m_delta;
};
#endif
