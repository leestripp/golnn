#ifndef PERCEPTION_H
#define PERCEPTION_H

#include <cstddef>

// Layout v6 adds observed meals and learned plant estimates to movement.
namespace perception
{
	inline constexpr std::size_t VERSION = 6;
	inline constexpr std::size_t FOOD_DIRECTION = 0;
	inline constexpr std::size_t FOOD_DISTANCE = 3;
	inline constexpr std::size_t THREAT_DIRECTION = 4;
	inline constexpr std::size_t THREAT_DISTANCE = 7;
	inline constexpr std::size_t FRIEND_DIRECTION = 8;
	inline constexpr std::size_t FRIEND_DISTANCE = 11;
	inline constexpr std::size_t SCENT_DIRECTION = 12;
	inline constexpr std::size_t SCENT_INTENSITY = 15;
	inline constexpr std::size_t SOUND_DIRECTION = 16;
	inline constexpr std::size_t SOUND_INTENSITY = 19;
	inline constexpr std::size_t BOUNDARY_DIRECTION = 20;
	inline constexpr std::size_t FRIENDLY_DENSITY = 23;
	inline constexpr std::size_t HOSTILE_DENSITY = 24;
	inline constexpr std::size_t ENERGY = 25;
	inline constexpr std::size_t AGE = 26;
	inline constexpr std::size_t STATE_ONE_HOT = 27;
	inline constexpr std::size_t VELOCITY = 35;
	inline constexpr std::size_t HEADING = 38;
	// Feeder teacher-goal channels; deliberately zero for predator policies.
	inline constexpr std::size_t GOAL_DIRECTION = 41;
	inline constexpr std::size_t ENERGY_TREND = 44;
	inline constexpr std::size_t FOOD_DENSITY = 45;
	inline constexpr std::size_t BOUNDARY_PROXIMITY = 46;
	inline constexpr std::size_t THREAT_PROXIMITY = 47;
	inline constexpr std::size_t GOAL_ALIGNMENT = 48;
	inline constexpr std::size_t AUTONOMY = 49;
	inline constexpr std::size_t HUNGER = 50;
	inline constexpr std::size_t PLANT_VISUAL = 51; // two channels for nearest visible plant
	inline constexpr std::size_t PLANT_ODOR = 53;   // two for strongest scent
	inline constexpr std::size_t MEAL_OFFSET = 55; // xyz relative to the observer
	inline constexpr std::size_t MEAL_OUTCOME = 58;
	inline constexpr std::size_t VISUAL_ESTIMATE = 59;
	inline constexpr std::size_t ODOR_ESTIMATE = 60;
	inline constexpr std::size_t COUNT = 61;

	// The state brain keeps its original 12 one-hot bins and adds six compact
	// normalized context channels rather than copying the whole movement input.
	inline constexpr std::size_t STATE_BINNED_COUNT = 12;
	inline constexpr std::size_t STATE_ENERGY_TREND = 12;
	inline constexpr std::size_t STATE_FOOD_DENSITY = 13;
	inline constexpr std::size_t STATE_BOUNDARY_PROXIMITY = 14;
	inline constexpr std::size_t STATE_GOAL_ALIGNMENT = 15;
	inline constexpr std::size_t STATE_SPEED = 16;
	inline constexpr std::size_t STATE_AUTONOMY = 17;
	inline constexpr std::size_t STATE_HUNGER = 18;
	inline constexpr std::size_t STATE_PLANT_VISUAL = 19;
	inline constexpr std::size_t STATE_PLANT_ODOR = 21;
	inline constexpr std::size_t STATE_INPUT_COUNT = 23;
}

#endif // PERCEPTION_H
