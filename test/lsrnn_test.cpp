// Unit tests for lsRNN: normalization round-trips, forward shape,
// single-step training reduces classification loss, finite state.

#include "lsRNN.h"
#include "test_framework.h"

TEST_CASE(find_min_max_handles_positive_and_negative)
{
	lsRNN rnn(3, 4, 2, Task::CLASSIFICATION);
	const auto [mn, mx] = rnn.find_min_max({5.0f, -3.0f, 9.0f, 0.0f});
	CHECK_NEAR(mn, -3.0f, 1e-6f);
	CHECK_NEAR(mx, 9.0f, 1e-6f);
}

TEST_CASE(normalize_denormalize_roundtrip)
{
	lsRNN rnn(3, 4, 2, Task::CLASSIFICATION);
	const vector<float> data = {1.0f, 2.5f, -4.0f, 10.0f};
	const auto [mn, mx] = rnn.find_min_max(data);
	const vector<float> norm = rnn.normalize_data(data, mn, mx);

	CHECK_NEAR(norm[2], 0.0f, 1e-6f);          // data[2] = -4 is the min -> 0
	CHECK_NEAR(norm[3], 1.0f, 1e-6f);          // data[3] = 10 is the max -> 1

	for(size_t i = 0; i < data.size(); ++i)
	{
		CHECK_NEAR(rnn.denormalize_value(norm[i], mn, mx), data[i], 1e-4f);
	}
}

TEST_CASE(forward_pass_output_shape_and_finiteness)
{
	lsRNN rnn(6, 8, 4, Task::CLASSIFICATION);
	const vector<float> input(6, 0.5f);
	const vector<float>& out = rnn.forward_pass(input);

	CHECK(out.size() == 4);
	float sum = 0.0f;
	for(float v : out)
	{
		CHECK(std::isfinite(v));
		CHECK(v >= 0.0f && v <= 1.0f); // softmax probabilities
		sum += v;
	}
	CHECK_NEAR(sum, 1.0f, 1e-4f);
}

TEST_CASE(train_step_reduces_classification_loss)
{
	lsRNN rnn(4, 12, 3, Task::CLASSIFICATION);
	const vector<float> input = {1.0f, 0.0f, 0.5f, -0.5f};
	const vector<float> target = {0.0f, 1.0f, 0.0f}; // class 1

	auto loss_now = [&]() {
		const vector<float>& pred = rnn.forward_pass(input);
		return rnn.get_loss_cross_entropy(pred, target);
	};

	const float initial = loss_now();
	for(int i = 0; i < 60; ++i)
	{
		rnn.train_step(input, target);
		rnn.apply_and_clear_gradients(0.05f, 1);
	}
	const float after = loss_now();

	CHECK(std::isfinite(after));
	CHECK(after < initial);
}

TEST_CASE(regression_train_step_reduces_mse)
{
	lsRNN rnn(3, 10, 2, Task::REGRESSION, 123);
	const vector<float> input = {0.25f, -0.5f, 1.0f};
	const vector<float> target = {0.8f, -0.3f};

	auto mse_now = [&]() {
		const vector<float>& pred = rnn.forward_pass(input);
		return rnn.get_loss_mse(pred, target);
	};

	const float initial = mse_now();
	for(int i = 0; i < 80; ++i)
	{
		rnn.train_step(input, target);
		rnn.apply_and_clear_gradients(0.02f, 1);
	}
	const float after = mse_now();

	CHECK(std::isfinite(after));
	CHECK(after < initial);
}

TEST_CASE(history_ring_supports_latest_step_after_wraparound)
{
	lsRNN rnn(3, 5, 2, Task::REGRESSION, 123);
	const vector<float> input = {0.25f, -0.5f, 1.0f};
	const vector<float> target = {0.8f, -0.3f};
	for(int i = 0; i < 1100; ++i) rnn.forward_pass(input);

	const vector<float> output = rnn.forward_pass(input);
	// backpropagate reads only the requested trailing sequence, even though
	// older states have been overwritten by the bounded ring.
	rnn.backpropagate({input}, {output}, {target});
	rnn.apply_and_clear_gradients(0.001f, 1);
	for(const float value : rnn.forward_pass(input)) CHECK(std::isfinite(value));
}

TEST_CASE(state_brain_mutation_is_bounded_and_deterministic)
{
	lsRNN original(3, 5, 8, Task::CLASSIFICATION, 123);
	lsRNN unchanged = original;
	lsRNN mutated = original;
	std::mt19937 rng(42);
	unchanged.mutate(0.0f, 0.01f, rng);
	CHECK(unchanged.checksum() == original.checksum());
	mutated.mutate(1.0f, 0.001f, rng);
	CHECK(mutated.checksum() != original.checksum());
	const vector<float> output = mutated.forward_pass({0.25f, -0.5f, 1.0f});
	for(const float value : output) CHECK(std::isfinite(value));
}


TEST_CASE(policy_gradient_follows_positive_and_negative_energy_advantage)
{
	const vector<float> input = {0.25f, -0.5f, 1.0f, 0.75f};
	constexpr size_t action = 1;
	auto probability = [&](lsRNN& rnn) {
		rnn.reset_state();
		return rnn.forward_pass(input)[action];
	};

	lsRNN encouraged(4, 10, 3, Task::CLASSIFICATION, 123);
	const float encouraged_before = probability(encouraged);
	for(int i = 0; i < 30; ++i)
	{
		encouraged.policy_gradient_step(input, action, 0.5f);
		encouraged.apply_and_clear_gradients(0.05f, 1);
	}
	CHECK(probability(encouraged) > encouraged_before);

	lsRNN discouraged(4, 10, 3, Task::CLASSIFICATION, 123);
	const float discouraged_before = probability(discouraged);
	for(int i = 0; i < 30; ++i)
	{
		discouraged.policy_gradient_step(input, action, -0.5f);
		discouraged.apply_and_clear_gradients(0.05f, 1);
	}
	CHECK(probability(discouraged) < discouraged_before);
}

TEST_CASE(zero_policy_advantage_does_not_change_network)
{
	lsRNN rnn(4, 10, 3, Task::CLASSIFICATION, 123);
	const auto before = rnn.checksum();
	rnn.policy_gradient_step({0.25f, -0.5f, 1.0f, 0.75f}, 1, 0.0f);
	rnn.apply_and_clear_gradients(0.05f, 1);
	CHECK(rnn.checksum() == before);
}

TEST_CASE(online_credit_matches_backprop_on_the_actual_last_transition)
{
	lsRNN online(2, 4, 2, Task::CLASSIFICATION, 41);
	auto reference = online;
	const vector<float> first{1, 0}, second{0, 1};
	online.advance_state(first);
	online.advance_state(second);
	online.credit_last_action(second, 1, 1.0f);
	reference.forward_pass(first);
	const auto output = reference.forward_pass(second);
	reference.backpropagate({second}, {output}, {{0, 1}});
	online.apply_and_clear_gradients(0.1f, 1);
	reference.apply_and_clear_gradients(0.1f, 1);
	CHECK(online.checksum() == reference.checksum());
}

TEST_CASE(delayed_state_credit_decays_across_exploration_and_optimizer_steps)
{
	const vector<float> input{1, 0};
	for(float sign : {-1.0f, 1.0f})
	{
		lsRNN traced(2, 4, 2, Task::CLASSIFICATION, 41);
		auto reference = traced;
		traced.advance_state(input);
		reference.advance_state(input);
		traced.credit_policy_trace(input, 1, true, 0.0f, 0.5f);
		traced.apply_and_clear_gradients(0.1f, 1);
		auto cleared = traced;
		cleared.clear_policy_trace();
		const auto before = cleared.checksum();
		cleared.credit_policy_trace({}, 0, false, sign, 0.5f);
		CHECK(cleared.checksum() == before);
		traced.credit_policy_trace({}, 0, false, 0.0f, 0.5f);
		traced.credit_policy_trace({}, 0, false, sign, 0.5f);
		reference.credit_last_action(input, 1, sign * 0.125f);
		traced.apply_and_clear_gradients(0.1f, 1);
		reference.apply_and_clear_gradients(0.1f, 1);
		const auto actual = traced.advance_state(input);
		const auto expected = reference.advance_state(input);
		CHECK_NEAR(actual[1], expected[1], 1e-6f);
	}
}

TEST_MAIN
