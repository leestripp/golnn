#include "ls3DRNN.h"
#include "PolicyTrace.h"

#include <stdexcept>
#include <numeric>
#include <cmath>
#include <ctime>
#include <algorithm>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <random>

// Internal MLP Cell.
// Weights are stored as one flat row-major array per layer:
//   layer i has dims m_layer_dims[i] -> m_layer_dims[i+1], and the weight
//   connecting input k to output j lives at m_weights[i][j * in_dim + k].
// This replaces the old vector<vector<vector<float>>>: one allocation per
// layer, contiguous rows, and a layout the auto-vectorizer likes.
class ls3DRNN_MLP_Private
{
public:
	ls3DRNN_MLP_Private(size_t input_dim, size_t output_dim, const vector<size_t>& hidden_dims, std::mt19937& rng,
		size_t command_dim) :
		m_command_dim(command_dim), m_direct(output_dim * command_dim, 0.0f),
		m_direct_gradients(output_dim * command_dim, 0.0f)
	{
		m_layer_dims.push_back(input_dim);
		m_layer_dims.insert(m_layer_dims.end(), hidden_dims.begin(), hidden_dims.end());
		m_layer_dims.push_back(output_dim);

		const size_t layer_count = m_layer_dims.size() - 1;
		m_weights.resize(layer_count);
		m_biases.resize(layer_count);
		m_accumulated_weight_gradients.resize(layer_count);
		m_accumulated_bias_gradients.resize(layer_count);
		m_layer_inputs.resize(layer_count + 1);  // per-layer activation cache

		std::uniform_real_distribution<float> weight_dist(-0.1f, 0.1f);
		for(size_t i = 0; i < layer_count; i++)
		{
			const size_t in_features = m_layer_dims[i];
			const size_t out_features = m_layer_dims[i + 1];

			vector<float>& weights = m_weights[i];
			weights.resize(out_features * in_features);
			for(float& val : weights)
			{
				val = weight_dist(rng);
			}
			m_biases[i].assign(out_features, 0.0f);
			m_accumulated_weight_gradients[i].assign(out_features * in_features, 0.0f);
			m_accumulated_bias_gradients[i].assign(out_features, 0.0f);
			m_layer_inputs[i].resize(in_features);
		}
		m_layer_inputs[layer_count].resize(output_dim);
	}

	void clear_gradients()
	{
		fill(m_direct_gradients.begin(), m_direct_gradients.end(), 0.0f);
		for (auto& layer_w_grad : m_accumulated_weight_gradients) {
			fill(layer_w_grad.begin(), layer_w_grad.end(), 0.0f);
		}
		for (auto& layer_b_grad : m_accumulated_bias_gradients) {
			fill(layer_b_grad.begin(), layer_b_grad.end(), 0.0f);
		}
	}

	// Zero-initialized linear residual from every command channel to every
	// action. No initial steering bias or fixed directional mapping.
	size_t m_command_dim;
	vector<float> m_direct;
	PolicyTrace m_policy_trace;
	mutable vector<float> m_direct_gradients;
	float m_position_scale = 1.0f;
	vector<size_t> m_layer_dims;
	vector<vector<float>> m_weights;                        // flat, row-major per layer
	vector<vector<float>> m_biases;
	mutable vector<vector<float>> m_layer_inputs;           // activations per layer (incl. input)
	mutable vector<vector<float>> m_accumulated_weight_gradients;  // flat, row-major per layer
	mutable vector<vector<float>> m_accumulated_bias_gradients;
	mutable vector<float> m_delta_a;
	mutable vector<float> m_delta_z;
	mutable vector<float> m_next_delta_a;

	state_checksum::type checksum() const
	{
		auto hash = state_checksum::initial;
	m_policy_trace.hash_into(hash);
		state_checksum::add(hash, std::span<const float>(m_direct));
		state_checksum::add(hash, std::span<const float>(m_direct_gradients));
		state_checksum::add(hash, m_position_scale);
		state_checksum::add(hash, m_layer_dims.size());
		for(const size_t dim : m_layer_dims) state_checksum::add(hash, dim);
		for(size_t i = 0; i < m_weights.size(); ++i)
		{
			state_checksum::add(hash, std::span<const float>(m_weights[i]));
			state_checksum::add(hash, std::span<const float>(m_biases[i]));
			state_checksum::add(hash, std::span<const float>(m_accumulated_weight_gradients[i]));
			state_checksum::add(hash, std::span<const float>(m_accumulated_bias_gradients[i]));
		}
		return hash;
	}

	// Forward memoization: Agent calls train_step() then process_step() with
	// the SAME input every tick. The second forward is pure waste, so we
	// remember the last input and skip the recompute when it repeats.
	// Invalidated whenever weights change (optimizer_step/mutate).
	mutable vector<float> m_last_input;
	mutable bool m_forward_cache_valid = false;

	void begin_forward(const vector<float>& input) const
	{
		m_last_input = input;
		m_layer_inputs[0] = input;
		m_forward_cache_valid = true;
	}

	void forward_layer(const size_t layer) const
	{
		const size_t in_dim = m_layer_dims[layer];
		const size_t out_dim = m_layer_dims[layer + 1];
		const vector<float>& prev = m_layer_inputs[layer];
		vector<float>& current = m_layer_inputs[layer + 1];
		const vector<float>& weights = m_weights[layer];
		const vector<float>& biases = m_biases[layer];
		const size_t layer_count = m_weights.size();
		for(size_t j = 0; j < out_dim; j++)
		{
			const float* row = &weights[j * in_dim];
			float z = biases[j];
			for(size_t k = 0; k < in_dim; k++) z += row[k] * prev[k];
			if(layer + 1 == layer_count)
				for(size_t k = 0; k < m_command_dim; ++k)
					z += m_direct[j * m_command_dim + k] * m_layer_inputs.front()[k];
			// tanh on hidden layers only; output layer stays linear.
			current[j] = (layer < layer_count - 1) ? tanh(z) : z;
		}
	}

	const vector<float>& forward(const vector<float>& input) const
	{
		if (m_forward_cache_valid && m_last_input == input) return m_layer_inputs.back();
		begin_forward(input);
		for(size_t layer = 0; layer < m_weights.size(); ++layer) forward_layer(layer);
		return m_layer_inputs.back();
	}

	void begin_backward(const vector<float>& target_output, const float rotation_weight) const
	{
		const size_t out_dim = target_output.size();
		m_delta_a.resize(out_dim);
		for(size_t i = 0; i < 3; ++i) m_delta_a[i] = m_layer_inputs.back()[i] - target_output[i];
		for(size_t i = 3; i < 7; ++i)
			m_delta_a[i] = rotation_weight * (m_layer_inputs.back()[i] - target_output[i]);
	}

	void backward_layer(const int layer) const
	{
		const size_t in_dim = m_layer_dims[layer];
		const size_t out_dim = m_layer_dims[layer + 1];
		const vector<float>& current_activations = m_layer_inputs[layer + 1];
		const int layer_count = static_cast<int>(m_weights.size());

		m_delta_z = m_delta_a;
		if(layer < layer_count - 1)
		{
			for(size_t j = 0; j < out_dim; ++j)
				m_delta_z[j] *= 1.0f - current_activations[j] * current_activations[j];
		}

		const vector<float>& prev_activations = m_layer_inputs[layer];
		vector<float>& w_grads = m_accumulated_weight_gradients[layer];
		vector<float>& b_grads = m_accumulated_bias_gradients[layer];
		for(size_t j = 0; j < out_dim; ++j)
		{
			b_grads[j] += m_delta_z[j];
			float* grad_row = &w_grads[j * in_dim];
			const float dz = m_delta_z[j];
			// Both supervised and Gaussian policy updates use this output delta.
			if(layer == layer_count - 1)
				for(size_t k = 0; k < m_command_dim; ++k)
					m_direct_gradients[j * m_command_dim + k] += dz * m_layer_inputs.front()[k];
			for(size_t k = 0; k < in_dim; ++k) grad_row[k] += dz * prev_activations[k];
		}

		if(layer > 0)
		{
			m_next_delta_a.assign(in_dim, 0.0f);
			const vector<float>& weights = m_weights[layer];
			for(size_t j = 0; j < out_dim; ++j)
			{
				const float dz = m_delta_z[j];
				const float* row = &weights[j * in_dim];
				for(size_t k = 0; k < in_dim; ++k) m_next_delta_a[k] += row[k] * dz;
			}
			m_delta_a.swap(m_next_delta_a);
		}
	}

	void backward(const vector<float>& target_output, const float rotation_weight) const
	{
		begin_backward(target_output, rotation_weight);
		for(int layer = static_cast<int>(m_weights.size()) - 1; layer >= 0; --layer)
			backward_layer(layer);
	}

	void policy_backward(const vector<float>& sampled_action, const float translation_stddev,
		const float rotation_stddev, const float advantage) const
	{
		// Existing optimizer_step performs gradient descent. For a Gaussian
		// policy, descending by -advantage * (action - mean) / variance
		// therefore ascends advantage * log(policy_probability).
		m_delta_a.resize(sampled_action.size());
		for(size_t i = 0; i < sampled_action.size(); ++i)
		{
			const float stddev = i < 3 ? translation_stddev : rotation_stddev;
			const float standardized_residual = std::clamp(
				(sampled_action[i] - m_layer_inputs.back()[i]) / stddev, -5.0f, 5.0f);
			m_delta_a[i] = -advantage * standardized_residual / stddev;
		}
		for(int layer = static_cast<int>(m_weights.size()) - 1; layer >= 0; --layer)
			backward_layer(layer);
	}

	void optimizer_step(float learning_rate, size_t batch_size)
	{
		if (batch_size == 0) return;
		m_forward_cache_valid = false; // weights are about to change
		const float lr_per_sample = learning_rate / static_cast<float>(batch_size);
		for(size_t i = 0; i < m_direct.size(); ++i)
			m_direct[i] -= lr_per_sample * m_direct_gradients[i];

		const size_t layer_count = m_weights.size();
		for(size_t i = 0; i < layer_count; ++i)
		{
			vector<float>& weights = m_weights[i];
			vector<float>& biases = m_biases[i];
			const vector<float>& w_grads = m_accumulated_weight_gradients[i];
			const vector<float>& b_grads = m_accumulated_bias_gradients[i];
			for(size_t n = 0; n < weights.size(); ++n)
			{
				weights[n] -= lr_per_sample * w_grads[n];
			}
			for(size_t n = 0; n < biases.size(); ++n)
			{
				biases[n] -= lr_per_sample * b_grads[n];
			}
		}
		clear_gradients();
	}

	// Adjusts weights and biases by a random amount.
	void mutate(float mutation_rate, float mutation_amount, std::mt19937& rng)
	{
		m_forward_cache_valid = false; // weights are about to change
		std::uniform_real_distribution<float> mutation_dist(-mutation_amount, mutation_amount);
		std::uniform_real_distribution<float> chance_dist(0.0f, 1.0f);
		auto random_mutation = [&]() { return mutation_dist(rng); };
		for(float& weight : m_direct)
			if(chance_dist(rng) < mutation_rate) weight += random_mutation();

		const size_t layer_count = m_weights.size();
		for (size_t i = 0; i < layer_count; ++i) {
			for (float& weight : m_weights[i]) {
				if (chance_dist(rng) < mutation_rate) {
					weight += random_mutation();
				}
			}
			for (float& bias : m_biases[i]) {
				if (chance_dist(rng) < mutation_rate) {
					bias += random_mutation();
				}
			}
		}
	}
};

// ls3DRNN Method Implementations

ls3DRNN::ls3DRNN(size_t command_dim, const vector<size_t>& hidden_dims, std::uint32_t random_seed)
{
	std::mt19937 rng(random_seed);
	const size_t total_input_dim = command_dim + STATE_DIM;
	m_cell = make_unique<ls3DRNN_MLP_Private>(total_input_dim, MLP_OUTPUT_DIM, hidden_dims, rng, command_dim);
	reset();
}

ls3DRNN::ls3DRNN(size_t command_dim, const vector<size_t>& hidden_dims, std::mt19937& rng)
{
	const size_t total_input_dim = command_dim + STATE_DIM;
	m_cell = make_unique<ls3DRNN_MLP_Private>(total_input_dim, MLP_OUTPUT_DIM, hidden_dims, rng, command_dim);
	reset();
}

ls3DRNN::~ls3DRNN() = default;
ls3DRNN::ls3DRNN(ls3DRNN&& other) noexcept = default;
ls3DRNN& ls3DRNN::operator=(ls3DRNN&& other) noexcept = default;

ls3DRNN::ls3DRNN(const ls3DRNN& other) : m_hidden_state(other.m_hidden_state)
{
	m_cell = make_unique<ls3DRNN_MLP_Private>(*other.m_cell);
}

ls3DRNN& ls3DRNN::operator=(const ls3DRNN& other)
{
	if (this != &other)
	{
		m_hidden_state = other.m_hidden_state;
		m_cell = make_unique<ls3DRNN_MLP_Private>(*other.m_cell);
	}
	return *this;
}

// Assemble [command | flattened transform] into the reused scratch buffer:
// no heap allocation per step.
void ls3DRNN::prepare_mlp_input(const vector<float>& command, vector<float>& out) const
{
	out.clear();
	out.reserve(command.size() + STATE_DIM);
	out.insert(out.end(), command.begin(), command.end());
	const float* mat_ptr = glm::value_ptr(m_hidden_state);
	out.insert(out.end(), mat_ptr, mat_ptr + STATE_DIM);
	for(size_t axis = 0; axis < 3; ++axis)
		out[command.size() + 12 + axis] *= m_cell->m_position_scale;
}

void ls3DRNN::set_translation_projection(size_t first, const glm::mat3& weights)
{
	if(first >= m_cell->m_command_dim || m_cell->m_command_dim - first < 3)
		throw std::out_of_range("Translation projection exceeds command dimension");
	for(int row = 0; row < 3; ++row)
		for(int col = 0; col < 3; ++col)
			m_cell->m_direct[row * m_cell->m_command_dim + first + col] = weights[col][row];
	m_cell->m_forward_cache_valid = false;
}

void ls3DRNN::set_position_scale(float scale)
{
	m_cell->m_position_scale = scale;
}

void ls3DRNN::clear_gradients()
{
	m_cell->clear_gradients();
}

// Public method for ls3DRNN that calls the internal MLP mutation
void ls3DRNN::mutate(float mutation_rate, float mutation_amount, std::mt19937& rng)
{
    m_cell->mutate(mutation_rate, mutation_amount, rng);
}

const glm::mat4& ls3DRNN::process_step(const vector<float>& command, float max_speed)
{
	prepare_mlp_input(command, m_mlp_input);
	const vector<float>& params = m_cell->forward(m_mlp_input);
	glm::mat4 delta_transform = create_transform_from_params(params, max_speed);
	m_hidden_state = m_hidden_state * delta_transform;
	return m_hidden_state;
}

const glm::mat4& ls3DRNN::process_policy_step(const vector<float>& command, const float max_speed,
	const float translation_stddev, const float rotation_stddev, std::mt19937& rng,
	vector<float>& sampled_action, glm::vec3 translation_bias)
{
	if(!(translation_stddev > 0.0f) || !std::isfinite(translation_stddev)
		|| !(rotation_stddev > 0.0f) || !std::isfinite(rotation_stddev))
		throw std::invalid_argument("ls3DRNN::process_policy_step: invalid exploration stddev");
	prepare_mlp_input(command, m_mlp_input);
	const vector<float>& mean_action = m_cell->forward(m_mlp_input);
	sampled_action.resize(mean_action.size());
	std::normal_distribution<float> translation_noise(0.0f, translation_stddev);
	std::normal_distribution<float> rotation_noise(0.0f, rotation_stddev);
	for(size_t i = 0; i < mean_action.size(); ++i)
		sampled_action[i] = mean_action[i] + (i < 3 ? translation_noise(rng) : rotation_noise(rng));
	// Preserve the unshifted sample for the neural policy gradient. The
	// separate visual projection acts before the same physical speed cap.
	const glm::mat4 delta_transform = create_transform_from_params(sampled_action, max_speed, translation_bias);
	m_hidden_state = m_hidden_state * delta_transform;
	return m_hidden_state;
}

vector<float> ls3DRNN::get_prediction(const vector<float>& command) const
{
	prepare_mlp_input(command, m_mlp_input);
	return m_cell->forward(m_mlp_input);
}

void ls3DRNN::train_step(const vector<float>& command, const vector<float>& target_params, float rotation_weight)
{
	prepare_mlp_input(command, m_mlp_input);
	m_cell->forward(m_mlp_input);
	m_cell->backward(target_params, rotation_weight);
}

void ls3DRNN::policy_gradient_step(const vector<float>& command, const vector<float>& sampled_action,
	const float translation_stddev, const float rotation_stddev, const float advantage, const float decay)
{
	if(sampled_action.size() != MLP_OUTPUT_DIM)
		throw std::invalid_argument("ls3DRNN::policy_gradient_step: action dimension mismatch");
	if(!(translation_stddev > 0.0f) || !std::isfinite(translation_stddev)
		|| !(rotation_stddev > 0.0f) || !std::isfinite(rotation_stddev))
		throw std::invalid_argument("ls3DRNN::policy_gradient_step: invalid exploration stddev");
	prepare_mlp_input(command, m_mlp_input);
	m_cell->forward(m_mlp_input);
	if(decay == 0.0f)
	{
		m_cell->policy_backward(sampled_action, translation_stddev, rotation_stddev, advantage);
		return;
	}
	m_cell->m_policy_trace.credit(decay, advantage, true, [&](auto visit) {
		visit(m_cell->m_direct_gradients);
		for(auto& block : m_cell->m_accumulated_weight_gradients) visit(block);
		for(auto& block : m_cell->m_accumulated_bias_gradients) visit(block);
	}, [&] { m_cell->policy_backward(sampled_action, translation_stddev, rotation_stddev, 1.0f); });
}

std::span<const float> ls3DRNN::last_motor_features() const
{
	if(!m_cell->m_forward_cache_valid || m_cell->m_weights.size() < 2)
		throw std::logic_error("Motor features require a current hidden activation");
	return m_cell->m_layer_inputs[m_cell->m_weights.size() - 1];
}

void ls3DRNN::accumulate_feature_gradient(std::span<const float> gradient)
{
	if(gradient.size() != last_motor_features().size())
		throw std::invalid_argument("Motor feature gradient dimension mismatch");
	// Skip the output layer and direct action path. Neither is a prediction target.
	m_cell->m_delta_a.assign(gradient.begin(), gradient.end());
	for(int layer = static_cast<int>(m_cell->m_weights.size()) - 2; layer >= 0; --layer)
		m_cell->backward_layer(layer);
}

void ls3DRNN::clear_policy_trace()
{
	m_cell->m_policy_trace.clear();
}

void ls3DRNN::train_batch(std::span<ls3DRNN* const> brains,
                          std::span<const vector<float>* const> commands,
                          std::span<const vector<float>* const> targets,
                          const float rotation_weight)
{
	if(brains.size() != commands.size() || brains.size() != targets.size())
		throw std::invalid_argument("ls3DRNN::train_batch: mismatched batch sizes");
	if(brains.empty()) return;
	for(std::size_t i = 1; i < brains.size(); ++i)
	{
		if(brains[i]->m_cell->m_layer_dims != brains[0]->m_cell->m_layer_dims)
			throw std::invalid_argument("ls3DRNN::train_batch: brains have different dimensions");
	}

	for(std::size_t i = 0; i < brains.size(); ++i)
	{
		brains[i]->prepare_mlp_input(*commands[i], brains[i]->m_mlp_input);
		brains[i]->m_cell->begin_forward(brains[i]->m_mlp_input);
	}
	for(std::size_t layer = 0; layer < brains[0]->m_cell->m_weights.size(); ++layer)
		for(ls3DRNN* brain : brains) brain->m_cell->forward_layer(layer);

	for(std::size_t i = 0; i < brains.size(); ++i)
		brains[i]->m_cell->begin_backward(*targets[i], rotation_weight);
	for(int layer = static_cast<int>(brains[0]->m_cell->m_weights.size()) - 1; layer >= 0; --layer)
		for(ls3DRNN* brain : brains) brain->m_cell->backward_layer(layer);
}

void ls3DRNN::apply_and_clear_gradients(float learning_rate, size_t batch_size)
{
	m_cell->optimizer_step(learning_rate, batch_size);
}

void ls3DRNN::set_state(const glm::mat4& new_state)
{
	m_hidden_state = new_state;
}

void ls3DRNN::reset()
{
	m_hidden_state = glm::mat4(1.0f);
}

const glm::mat4& ls3DRNN::get_state() const
{
	return m_hidden_state;
}

glm::mat4 ls3DRNN::create_transform_from_params(const vector<float>& params, const float max_speed, glm::vec3 translation_bias) const
{
	// params[0, 1, 2] are for translation
	glm::vec3 translation(params[0], params[1], params[2]);
	translation += translation_bias;

	// --- MAX_SPEED Enforcement ---
	// The raw output from the MLP for translation is unconstrained and can be very large,
	// causing agents to "teleport". We must enforce the maximum speed limit here.
	float speed = glm::length(translation);
	if (speed > max_speed)
	{
		// If the desired movement exceeds max_speed, scale it down.
		// glm::normalize is safe for zero-length vectors (it returns a zero vector).
		translation = glm::normalize(translation) * max_speed;
	}

	// params[3, 4, 5, 6] are for the quaternion components (x, y, z, w)
	// Create a quaternion from the MLP's output.
	// IMPORTANT: The MLP output is unconstrained, so we must normalize it
	// to ensure it represents a valid, pure rotation.
	const float rotation_w = params[6] + 1.0f;
	glm::quat rotation_quat = glm::normalize(glm::quat(rotation_w, params[3], params[4], params[5])); // (w, x, y, z) constructor

	// Create a translation matrix
	glm::mat4 translation_matrix = glm::translate(glm::mat4(1.0f), translation);

	// Convert the normalized quaternion to a 4x4 rotation matrix
	glm::mat4 rotation_matrix = glm::mat4_cast(rotation_quat);

	// Combine translation and rotation. Note: Order matters.
	// This order first rotates the object, then translates it in world space.
	glm::mat4 transform = translation_matrix * rotation_matrix;

	return transform;
}


vector<size_t> ls3DRNN::get_hidden_layer_dims() const
{
    const auto& all_dims = m_cell->m_layer_dims;
    if (all_dims.size() <= 2)
	{
		return {}; // No hidden layers
	}
    // Return a sub-vector excluding the first (input) and last (output) elements.
    return vector<size_t>(all_dims.begin() + 1, all_dims.end() - 1);
}

state_checksum::type ls3DRNN::checksum() const
{
	auto hash = m_cell->checksum();
	const float* values = glm::value_ptr(m_hidden_state);
	state_checksum::add(hash, std::span<const float>(values, STATE_DIM));
	return hash;
}
