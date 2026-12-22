// Unit tests for ls3DRNN: process_step shape/clamping, prediction dim,
// copy independence, training keeps state finite.

#include "ls3DRNN.h"
#include "BrainCatalog.h"
#include "test_framework.h"

TEST_CASE(process_step_returns_finite_transform_with_clamped_translation)
{
	ls3DRNN brain(10, {8, 8});
	const vector<float> command(10, 0.5f);

	const glm::mat4& t = brain.process_step(command, 2.0f);
	for(int i = 0; i < 4; ++i)
		for(int j = 0; j < 4; ++j)
			CHECK(std::isfinite(t[i][j]));

	const glm::vec3 translation(t[3]);
	CHECK(glm::length(translation) <= 2.0f + 1e-5f); // max_speed clamp
	float angle = glm::angle(glm::quat_cast(t));
	if(angle > glm::pi<float>()) angle = 2.0f * glm::pi<float>() - angle;
	CHECK(angle < glm::radians(45.0f)); // shared identity-anchored rotation
}

TEST_CASE(get_prediction_has_seven_params)
{
	ls3DRNN brain(10, {6});
	const vector<float> command(10, -0.25f);
	const vector<float> params = brain.get_prediction(command);
	CHECK(params.size() == 7); // 3 translation + 4 quaternion
	for(float v : params) CHECK(std::isfinite(v));
}

TEST_CASE(copy_constructor_is_deep)
{
	ls3DRNN a(8, {5, 5});
	const vector<float> command(8, 0.1f);
	a.process_step(command, 1.0f);

	ls3DRNN b(a); // deep copy via copy ctor
	const glm::mat4 before = b.get_state();

	// Mutating the original must not touch the copy's state or behavior.
	const vector<float> different(8, -0.9f);
	a.process_step(different, 1.0f);
	CHECK(b.get_state() == before);
}

TEST_CASE(train_and_apply_keeps_prediction_finite)
{
	ls3DRNN brain(10, {8, 8});
	const vector<float> command(10, 0.3f);
	const vector<float> target(7, 0.1f);

	for(int i = 0; i < 5; ++i)
	{
		brain.train_step(command, target, 1.0f);
	}
	brain.apply_and_clear_gradients(0.01f, 5);

	const vector<float> params = brain.get_prediction(command);
	for(float v : params) CHECK(std::isfinite(v));
}

TEST_CASE(batched_training_matches_scalar_reference_exactly)
{
	constexpr std::size_t count = 4;
	std::vector<ls3DRNN> scalar;
	std::vector<ls3DRNN> batched;
	std::vector<ls3DRNN*> brains;
	std::vector<const vector<float>*> commands;
	std::vector<const vector<float>*> targets;
	std::vector<vector<float>> input_values;
	std::vector<vector<float>> target_values;
	scalar.reserve(count);
	batched.reserve(count);
	brains.reserve(count);
	commands.reserve(count);
	targets.reserve(count);
	input_values.reserve(count);
	target_values.reserve(count);
	for(std::size_t i = 0; i < count; ++i)
	{
		scalar.emplace_back(5, movement_hidden_dims(BrainTier::SMALL), static_cast<std::uint32_t>(100 + i));
		batched.emplace_back(5, movement_hidden_dims(BrainTier::SMALL), static_cast<std::uint32_t>(100 + i));
		input_values.emplace_back(5, 0.1f * static_cast<float>(i + 1));
		target_values.emplace_back(7, -0.05f * static_cast<float>(i));
		brains.push_back(&batched.back());
		commands.push_back(&input_values.back());
		targets.push_back(&target_values.back());
		scalar[i].train_step(input_values[i], target_values[i], 0.25f);
	}
	ls3DRNN::train_batch(brains, commands, targets, 0.25f);
	for(std::size_t i = 0; i < count; ++i)
	{
		CHECK(scalar[i].checksum() == batched[i].checksum());
		const vector<float> expected = scalar[i].get_prediction(input_values[i]);
		const vector<float> actual = batched[i].get_prediction(input_values[i]);
		for(std::size_t j = 0; j < expected.size(); ++j) CHECK_NEAR(actual[j], expected[j], 0.0f);
		scalar[i].apply_and_clear_gradients(0.01f, 1);
		batched[i].apply_and_clear_gradients(0.01f, 1);
		scalar[i].process_step(input_values[i], 1.0f);
		batched[i].process_step(input_values[i], 1.0f);
		CHECK(scalar[i].checksum() == batched[i].checksum());
	}
}

TEST_CASE(continuous_policy_sampling_is_deterministic_and_speed_bounded)
{
	ls3DRNN first(3, {5}, 123);
	ls3DRNN second(3, {5}, 123);
	const vector<float> command{0.2f, -0.1f, 0.4f};
	std::mt19937 first_rng(7);
	std::mt19937 second_rng(7);
	vector<float> first_action;
	vector<float> second_action;
	const glm::mat4 first_transform = first.process_policy_step(command, 1.0f, 0.1f, 0.02f, first_rng, first_action);
	const glm::mat4 second_transform = second.process_policy_step(command, 1.0f, 0.1f, 0.02f, second_rng, second_action);
	CHECK(first_action == second_action);
	CHECK(first_transform == second_transform);
	CHECK(first_action.size() == 7);
	CHECK(glm::length(glm::vec3(first_transform[3])) <= 1.0f + 1e-5f);
	for(const float value : first_action) CHECK(std::isfinite(value));
}

TEST_CASE(policy_rotation_is_identity_anchored_with_small_turns)
{
	ls3DRNN brain(3, {5}, 123);
	const vector<float> command{0.2f, -0.1f, 0.4f};
	std::mt19937 rng(7);
	vector<float> sampled_action;
	const glm::mat4 transform = brain.process_policy_step(command, 1.0f, 0.1f, 0.02f, rng, sampled_action);
	float angle = glm::angle(glm::quat_cast(transform));
	if(angle > glm::pi<float>()) angle = 2.0f * glm::pi<float>() - angle;
	CHECK(angle < glm::radians(45.0f));
	for(std::size_t i = 3; i < sampled_action.size(); ++i)
		CHECK(std::abs(sampled_action[i]) < 0.25f);
}

TEST_CASE(movement_policy_gradient_follows_the_energy_advantage_sign)
{
	const vector<float> command{0.2f, -0.1f, 0.4f};
	ls3DRNN positive(3, {5}, 99);
	ls3DRNN negative(3, {5}, 99);
	const vector<float> initial_mean = positive.get_prediction(command);
	vector<float> sampled_action = initial_mean;
	sampled_action[0] += 0.5f;
	positive.policy_gradient_step(command, sampled_action, 0.1f, 0.02f, 0.5f);
	negative.policy_gradient_step(command, sampled_action, 0.1f, 0.02f, -0.5f);
	positive.apply_and_clear_gradients(0.01f, 1);
	negative.apply_and_clear_gradients(0.01f, 1);
	const vector<float> positive_mean = positive.get_prediction(command);
	const vector<float> negative_mean = negative.get_prediction(command);
	CHECK(positive_mean[0] > initial_mean[0]);
	CHECK(negative_mean[0] < initial_mean[0]);
	for(const float value : positive_mean) CHECK(std::isfinite(value));
	for(const float value : negative_mean) CHECK(std::isfinite(value));
}

TEST_CASE(position_scaling_only_affects_neural_inputs)
{
	ls3DRNN scaled(3, {8}, 42);
	auto reference = scaled;
	glm::mat4 pose(1);
	pose[3] = glm::vec4(32, -16, 8, 1);
	scaled.set_state(pose);
	const vector<float> command{1, 0, 0};
	const auto original = scaled.get_prediction(command);
	scaled.set_position_scale(1.0f / 64);
	auto normalized = pose;
	normalized[3] = glm::vec4(0.5f, -0.25f, 0.125f, 1);
	reference.set_state(normalized);
	CHECK(scaled.get_prediction(command) == reference.get_prediction(command));
	CHECK(scaled.get_prediction(command) != original);
	CHECK(scaled.get_state() == pose);
	CHECK(ls3DRNN(scaled).get_prediction(command) == reference.get_prediction(command));
}

TEST_CASE(motor_brain_learns_opposite_commands_without_a_fixed_mapping)
{
	ls3DRNN brain(3, movement_hidden_dims(BrainTier::SMALL), 42);
	const vector<float> left{-1, 0, 0}, right{1, 0, 0};
	for(int step = 0; step < 30; ++step)
	{
		// An arbitrary mapping from the first input to the second output.
		brain.train_step(left, {0, 1, 0, 0, 0, 0, 0}, 0.25f);
		brain.train_step(right, {0, -1, 0, 0, 0, 0, 0}, 0.25f);
		brain.apply_and_clear_gradients(0.05f, 2);
	}
	CHECK(brain.get_prediction(left)[1] > 0.6f);
	CHECK(brain.get_prediction(right)[1] < -0.6f);
}

TEST_MAIN
