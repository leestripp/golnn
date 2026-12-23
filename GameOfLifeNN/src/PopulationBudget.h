#ifndef POPULATION_BUDGET_H
#define POPULATION_BUDGET_H

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

namespace population_budget
{
	using Bytes = std::uint64_t;
	constexpr Bytes mib = 1024 * 1024;

	// Emergency memory protection only. Never steer population dynamics using
	// species ratios, frame rate or survival. Freeze the estimate at startup.
	// Large brains measured ~316 KiB/agent. Allow roughly twice that for
	// offspring, scratch space and allocation peaks. Recheck after brain changes.
	inline std::size_t ceiling(std::optional<Bytes> ram, std::optional<Bytes> vram)
	{
		// Leave three quarters free for other processes and non-agent costs.
		Bytes limit = ram ? *ram / 4 / (640 * 1024) : 1000;
		// Two 144-byte instance buffers plus growth/upload headroom.
		if(vram) limit = std::min(limit, *vram / 4 / 1024);
		return static_cast<std::size_t>(limit);
	}

	// Separate small food allowance. Include spatial grid, snapshot and upload
	// overhead. This is a memory guard, independent of the animal population.
	inline std::size_t food_ceiling(std::optional<Bytes> ram, std::optional<Bytes> vram)
	{
		Bytes limit = ram ? *ram / 64 / 1024 : 2000;
		if(vram) limit = std::min(limit, *vram / 64 / 256);
		return static_cast<std::size_t>(limit);
	}

	inline std::optional<Bytes> read_bytes(const std::filesystem::path& path)
	{
		Bytes value;
		if(std::ifstream(path) >> value) return value;
		return {};
	}

	inline std::optional<Bytes> available_ram()
	{
		std::optional<Bytes> available;
		std::ifstream info("/proc/meminfo");
		std::string key, rest;
		Bytes kb;
		while(info >> key >> kb)
		{
			if(key == "MemAvailable:") { available = kb * 1024; break; }
			std::getline(info, rest);
		}
		// A container or desktop slice can have less room than the host.
		const std::filesystem::path root("/sys/fs/cgroup");
		auto dir = root;
		std::ifstream groups("/proc/self/cgroup");
		while(std::getline(groups, rest))
			if(rest.starts_with("0::/"))
				dir = root / std::filesystem::path(rest.substr(3)).lexically_normal().relative_path();
		for(;; dir = dir.parent_path())
		{
			const auto cap = read_bytes(dir / "memory.max");
			if(cap)
				if(const auto used = read_bytes(dir / "memory.current"))
				{
					const Bytes room = *cap - std::min(*cap, *used);
					available = std::min(available.value_or(room), room);
				}
			if(dir == root || dir == dir.root_path()) break;
		}
		return available;
	}

	inline std::optional<Bytes> available_vram()
	{
		// AMD DRM reports VRAM separately. Never add shared GTT memory to RAM.
		// On multiple cards we cannot identify the renderer here, so skip VRAM.
		std::optional<Bytes> free;
		std::error_code error;
		std::filesystem::directory_iterator it("/sys/class/drm", error), end;
		bool found = false;
		for(; !error && it != end; it.increment(error))
		{
			const auto name = it->path().filename().string();
			if(!name.starts_with("card") || name.size() == 4 ||
			   name.find_first_not_of("0123456789", 4) != std::string::npos) continue;
			if(found) return {};
			found = true;
			const auto device = it->path() / "device";
			const auto total = read_bytes(device / "mem_info_vram_total");
			const auto used = read_bytes(device / "mem_info_vram_used");
			if(total && *total && used) free = *total - std::min(*total, *used);
		}
		return free;
	}
}

#endif
