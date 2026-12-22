// Unit tests for ls3DRNN: process_step shape/clamping, prediction dim,
// copy independence, training keeps state finite.

#include "ls3DRNN.h"
#include "BrainCatalog.h"
#include "../bench/BodyPredictor.h"
#include "../bench/SensorMotion.h"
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

TEST_CASE(delayed_motor_outcome_credits_earlier_action_even_if_latest_residual_is_zero)
{
	const vector<float> command{0.2f, -0.1f, 0.4f};
	for(float sign : {-1.0f, 1.0f})
	{
		ls3DRNN traced(3, {5}, 99);
		auto reference = traced;
		const auto mean = traced.get_prediction(command);
		auto action = mean;
		action[0] += 0.1f;
		traced.policy_gradient_step(command, action, 0.1f, 0.02f, 0.0f, 0.5f);
		traced.apply_and_clear_gradients(0.01f, 1);
		traced.policy_gradient_step(command, mean, 0.1f, 0.02f, sign, 0.5f);
		reference.policy_gradient_step(command, action, 0.1f, 0.02f, sign * 0.25f);
		traced.apply_and_clear_gradients(0.01f, 1);
		reference.apply_and_clear_gradients(0.01f, 1);
		const auto actual = traced.get_prediction(command);
		const auto expected = reference.get_prediction(command);
		CHECK((actual[0] - mean[0]) * sign > 0);
		for(size_t i = 0; i < actual.size(); ++i) CHECK_NEAR(actual[i], expected[i], 1e-6f);
		traced.clear_policy_trace();
		CHECK(traced.checksum() == reference.checksum());
	}
}

TEST_CASE(body_prediction_learns_and_updates_shared_features)
{
	ls3DRNN brain(3, {5}, 17);
	BodyPredictor model(5);
	const vector<float> command{0.4f, -0.1f, 0.2f};
	const auto original = brain.get_prediction(command);
	const glm::vec3 action(0.1f, -0.2f, 0.05f);
	CHECK(model.predict(brain, action) == glm::vec3(0));
	for(int i = 0; i < 200; ++i)
	{
		brain.get_prediction(command);
		const auto error = model.predict(brain, action) - action;
		model.learn(brain, error);
		brain.apply_and_clear_gradients(0.01f, 1);
	}
	const auto updated = brain.get_prediction(command);
	CHECK(original != updated);
	CHECK(glm::length(model.predict(brain, action) - action) < 0.01f);
	const auto hash = brain.checksum();
	model.predict(brain, action);
	CHECK(brain.checksum() == hash);
}

TEST_CASE(translation_projection_updates_cached_local_outputs_only)
{
	ls3DRNN brain(5, {8}, 42);
	const vector<float> x{0, 1, 2, 3, 0};
	const auto initial = brain.get_prediction(x);
	glm::mat3 projection(0);
	projection[2][0] = -0.5f;
	brain.set_translation_projection(1, projection);
	const auto updated = brain.get_prediction(x);
	CHECK_NEAR(updated[0] - initial[0], -1.5f, 1e-6f);
	for(int i = 1; i < 7; ++i) CHECK(updated[i] == initial[i]);
}

TEST_CASE(sensor_projection_learns_opposite_signs_from_opposite_returns)
{
	SensorMotion good(SensorMotion::Mode::TIED), bad(SensorMotion::Mode::TIED);
	CHECK(good.begin(42, false) == glm::mat3(0));
	const auto attempt = good.begin(43, true);
	CHECK(bad.begin(43, true) == attempt);
	good.finish(1);
	bad.finish(-1);
	const auto positive = good.begin(44, false);
	CHECK(positive == -bad.begin(44, false));
	CHECK(positive[0][0] * attempt[0][0] > 0);
	CHECK(good.begin(45, false) == positive);
}

TEST_CASE(predictive_projection_requires_two_consecutive_visible_readings)
{
	SensorMotion policy(SensorMotion::Mode::PREDICTIVE);
	policy.begin(17, true);
	policy.observe({1,0,0}, glm::mat3(1), {0.1f,0,0});
	policy.observe({0,0,0}, glm::mat3(1), {0.1f,0,0});
	policy.observe({0.8f,0,0}, glm::mat3(1), {0.1f,0,0});
	CHECK(policy.begin(18, true) == glm::mat3(0));
	policy.observe({1,0,0}, glm::mat3(1), {0.1f,0,0});
	policy.observe({0.9f,0,0}, glm::mat3(1), {0.1f,0,0});
	CHECK(policy.begin(19, true)[0][0] != 0);
}

TEST_CASE(visual_projection_preserves_the_sample_for_policy_credit_and_obeys_speed_limits)
{
	ls3DRNN a(3, {4}, 7), b = a;
	std::mt19937 rng1(12), rng2(12);
	vector<float> first, second;
	const vector<float> input(3, 0.0f);
	a.process_policy_step(input, 1, 0.1f, 0.02f, rng1, first);
	b.process_policy_step(input, 1, 0.1f, 0.02f, rng2, second, glm::vec3(2, 0, 0));
	CHECK(first == second);
	CHECK(glm::mat3(a.get_state()) == glm::mat3(b.get_state()));
	CHECK(b.get_state()[3].x > 0.9f);
	CHECK_NEAR(glm::length(glm::vec3(b.get_state()[3])), 1.0f, 1e-6f);
}

TEST_MAIN
