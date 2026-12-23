#include "ls3DGraph.h"
#include "Simulation.h"

#ifdef GOLNN_HAS_VULKAN
#include "Vulkan/VulkanRenderer.h"
#include "Vulkan/WaylandSubsurface.h"
#include <gdk/wayland/gdkwayland.h>
#include <cstdlib>
#include <string_view>
#endif

#include <gtkmm/application.h>
#include <gtkmm/window.h>
#include <gtkmm/eventcontrollerkey.h>
#include <gtkmm/gesturedrag.h>
#include <glibmm/main.h>
#include <gtkmm/box.h>
#include <gtkmm/label.h>
#include <gtkmm/grid.h>
#include <gtkmm/adjustment.h>
#include <gtkmm/button.h>
#include <gtkmm/scale.h>
#include <gtkmm/scrolledwindow.h>
#include <gtkmm/separator.h>
#include <gtkmm/settings.h>
#include <gtkmm/switch.h>
#include <gdkmm/graphene_point.h>

#include <sigc++/connection.h>
#include <gdk/gdkkeysyms.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <string_view>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <filesystem>
#include <ctime>
#include <sstream>
#include <stop_token>
#include <thread>

namespace
{
	std::string fixed_number(const double value, const int digits = 1)
	{
		std::ostringstream text;
		text << std::fixed << std::setprecision(digits) << value;
		return text.str();
	}

	// Replay a headless pilot without changing normal interactive defaults.
	template<typename T>
	void read_setting(const char* name, T& setting, T minimum = 0)
	{
		const char* raw = std::getenv(name);
		if(!raw) return;
		const std::string_view value(raw);
		T parsed{};
		const auto result = std::from_chars(value.begin(), value.end(), parsed);
		if(result.ec != std::errc{} || result.ptr != value.end() || parsed < minimum)
		{
			std::cerr << "Invalid " << name << '\n';
			std::exit(EXIT_FAILURE);
		}
		setting = parsed;
	}

	SimulationConfig gui_config()
	{
		SimulationConfig config;
		if(const char* mode = std::getenv("GOLNN_RESPONSE_MUTATION"))
			config.response_mutation = parse_mutation(mode);
		read_setting("GOLNN_PREDATOR_SHARE", config.predator_spawn_probability);
		if(!(config.predator_spawn_probability <= 1.0f))
		{
			std::cerr << "GOLNN_PREDATOR_SHARE must be between 0 and 1\n";
			std::exit(EXIT_FAILURE);
		}
		read_setting("GOLNN_AGENT_RADIUS", config.agent_radius);
		read_setting("GOLNN_HIT_GAIN", config.predator_hit_gain);
		const auto birth_mode = [](const char* name) {
			const char* raw = std::getenv(name);
			if(!raw || std::string_view(raw) == "surplus") return Agent::BirthMode::SURPLUS;
			if(std::string_view(raw) == "legacy") return Agent::BirthMode::LEGACY;
			throw std::invalid_argument(std::string(name) + " must be legacy or surplus");
		};
		config.feeder_birth = birth_mode("GOLNN_FEEDER_BIRTH");
		config.predator_birth = birth_mode("GOLNN_PREDATOR_BIRTH");
		read_setting("GOLNN_VOXELS", config.voxels.side);
		if(config.voxels.side)
		{
			config.plant_warmup_ticks = 750;
			config.intake_capacity = 100;
			config.predator_movement_multiplier = 1.25f;
			config.shared_endurance = 1;
			config.voxels.growth = 0.044;
			config.voxels.nutrients = 10000;
		}
		read_setting("GOLNN_PREDATOR_BASAL_COST", config.predator_basal_cost);
		read_setting("GOLNN_PREDATOR_MOVEMENT_MULTIPLIER", config.predator_movement_multiplier);
		read_setting("GOLNN_SHARED_ENDURANCE", config.shared_endurance);
		read_setting("GOLNN_INTAKE_CAPACITY", config.intake_capacity);
		unsigned alerts = 0;
		unsigned incremental = 0;
		read_setting("GOLNN_BITE_ALERTS", alerts);
		read_setting("GOLNN_INCREMENTAL_OPPONENT", incremental);
		if(alerts > 1 || incremental > 1) throw std::invalid_argument("Alert and credit switches require 0 or 1");
		config.bite_alerts = alerts != 0;
		config.incremental_opponent = incremental != 0;
		read_setting("GOLNN_MAX_FOOD", config.max_food);
		read_setting("GOLNN_MAX_AGENTS", config.max_agents);
		unsigned swim = config.voxels.side ? 1 : 0;
		read_setting("GOLNN_SWIM_COST", swim);
		if(swim > 1) throw std::invalid_argument("GOLNN_SWIM_COST must be 0 or 1");
		unsigned thrust = config.voxels.side ? 1 : 0;
		read_setting("GOLNN_THRUST_COST", thrust);
		if(thrust > 1) throw std::invalid_argument("GOLNN_THRUST_COST must be 0 or 1");
		config.thrust_cost = thrust != 0;
		config.swim_cost = swim != 0 && !config.thrust_cost;
		read_setting("GOLNN_PLANT_WARMUP", config.plant_warmup_ticks);
		read_setting("GOLNN_VOXEL_INTERVAL", config.voxels.interval, std::size_t{1});
		read_setting("GOLNN_NUTRIENTS", config.voxels.nutrients);
		read_setting("GOLNN_BOTTOM_TEMP", config.voxels.bottom, -50.0);
		read_setting("GOLNN_SURFACE_TEMP", config.voxels.surface, -50.0);
		read_setting("GOLNN_LIGHT", config.voxels.light);
		read_setting("GOLNN_GROWTH", config.voxels.growth);
		read_setting("GOLNN_DIFFUSION", config.voxels.diffusion);
		read_setting("GOLNN_DECOMPOSITION", config.voxels.decomposition);
		config.mixed_brains = true;
		config.spread_initial_food = true;
// 		if(const char* value = std::getenv("GOLNN_TEACHERS"))
// 		{
// 			const std::string_view mode(value);
// 			if(mode == "off") config.teachers_enabled = false;
// 			else if(mode != "on")
// 			{
// 				std::cerr << "GOLNN_TEACHERS must be on or off\n";
// 				std::exit(EXIT_FAILURE);
// 			}
// 		}
		// Keep old teacher-free launchers compatible, reject supervised runs.
		if(const char* value = std::getenv("GOLNN_TEACHERS"); value && std::string_view(value) != "off")
		{
			std::cerr << "Teachers are retired. Remove GOLNN_TEACHERS or use off.\n";
			std::exit(EXIT_FAILURE);
		}
		const auto motion_mode = [&](const char* key) {
			const char* raw = std::getenv(key);
			if(!raw) return VisualMotionMode::LEARN;
			const std::string_view mode(raw);
			if(mode == "off") return VisualMotionMode::OFF;
			if(mode == "explore") return VisualMotionMode::EXPLORE;
			if(mode == "learn") return VisualMotionMode::LEARN;
			std::cerr << key << " must be off, explore or learn\n";
			std::exit(EXIT_FAILURE);
		};
		config.visual_motion = motion_mode("GOLNN_VISUAL_MOTION");
		config.opponent_motion = motion_mode("GOLNN_OPPONENT_MOTION");
		read_setting("GOLNN_SEED", config.seed);
// 		read_setting("GOLNN_TEACHER_TICKS", config.state_teacher_ticks);
// 		read_setting("GOLNN_RAMP_TICKS", config.state_autonomy_ramp_ticks, std::size_t{1});
		return config;
	}

	// The voxel tank needs a mature food supply while the first crop grows.
	std::size_t starting_plants()
	{
		std::size_t side = 0;
		read_setting("GOLNN_VOXELS", side);
		std::size_t plants = side ? 300 : 150;
		read_setting("GOLNN_INITIAL_PLANTS", plants);
		return plants;
	}

	std::size_t initial_count(const char* name, std::size_t count)
	{
		read_setting(name, count);
		return count;
	}
}

class Game
{
public:
	Game();
	int run();

private:
	void on_startup();
	bool on_timer_tick();
	bool on_key_pressed(guint keyval, guint, Gdk::ModifierType state);
	void on_key_released(guint keyval, guint, Gdk::ModifierType state);
	void setup_world_bounds();
	void setup_experiment_panel();
	void add_section_heading(const Glib::ustring& text);
	void add_switch_row(const Glib::ustring& text, Gtk::Switch& control);
	void update_experiment_metrics(const EcologyStats& stats);
	void run_simulation(std::stop_token stop_token);
	void stop_simulation();
#ifdef GOLNN_HAS_VULKAN
	void update_vulkan();
	void fallback_to_opengl(std::string_view reason);
#endif

	Glib::RefPtr<Gtk::Application> m_app;
	Gtk::Window m_window;
	Gtk::Box m_main_box;
	Gtk::Box m_content_box;
	Gtk::Box m_side_panel;
	Gtk::ScrolledWindow m_side_scroller;
	Gtk::Switch m_energy_learning_switch;
	Gtk::Switch m_thermoregulation_switch;
	Gtk::Scale m_toxic_probability_scale;
	Gtk::Scale m_food_lifetime_scale;
	Gtk::Button m_pause_button;
	std::array<Gtk::Label, 3> m_feeder_counts;
	std::array<Gtk::Label, 3> m_predator_counts;
	Gtk::Label m_cohesion_label;
	Gtk::Label m_food_outcomes_label;
	Gtk::Label m_survival_label;
	Gtk::Label m_learning_label;
	Gtk::Label m_info_label;
	Gtk::Label m_stats_label;
	ls3DGraph m_graph;
	std::vector<glm::vec3> m_grid_data;
#ifdef GOLNN_HAS_VULKAN
	Gtk::Box m_vulkan_placeholder;
	WaylandSubsurface m_wayland_subsurface;
	VulkanRenderer m_vulkan_renderer;
	bool m_use_vulkan = false;
	bool m_vulkan_ready = false;
	int m_vulkan_x = 0;
	int m_vulkan_y = 0;
	double m_drag_offset_x = 0.0;
	double m_drag_offset_y = 0.0;
	int m_vulkan_width = 0;
	int m_vulkan_height = 0;
#endif
	Simulation m_simulation;
	sigc::connection m_timer_connection;
	std::jthread m_simulation_thread;

	bool m_key_w = false;
	bool m_key_a = false;
	bool m_key_s = false;
	bool m_key_d = false;
	bool m_key_shift = false;
	std::atomic<bool> m_paused{false};
	static constexpr int TICK_RATE_MS = 33;
};

Game::Game()
	: m_app(Gtk::Application::create("com.lscppdev.golnn", Gio::Application::Flags::DEFAULT_FLAGS)),
	m_simulation(initial_count("GOLNN_INITIAL_AGENTS", 100), starting_plants(), 100.0f, gui_config())
{
	m_app->signal_startup().connect(sigc::mem_fun(*this, &Game::on_startup));
#ifdef GOLNN_HAS_VULKAN
	const char* requested = std::getenv("GOLNN_RENDERER");
	m_use_vulkan = requested == nullptr
		|| (std::string_view(requested) != "opengl" && std::string_view(requested) != "gl");
#endif
}

void Game::on_startup()
{
	// The simulation is a dark 3D scene; request the matching GTK variant so
	// fallback decorations, switches, scales, and the side panel agree with it.
	if(const auto settings = Gtk::Settings::get_default())
		settings->property_gtk_interface_color_scheme() = Gtk::InterfaceColorScheme::DARK;
	m_window.set_size_request(1100, 650);
	m_window.set_default_size(1440, 800);
	m_main_box.set_orientation(Gtk::Orientation::VERTICAL);
	m_main_box.set_spacing(5);
	m_content_box.set_orientation(Gtk::Orientation::HORIZONTAL);
	m_content_box.set_expand(true);
	setup_experiment_panel();
	m_info_label.set_text("Controls: [W][A][S][D] Camera | [LMB+Drag] Look | [Shift] Sprint | "
		"[E] Spawn Agents | [R] Spawn Food | [0] Mixed | [1/2/3] Brain Tier | [Esc] Quit");
	m_info_label.set_wrap(true);
	m_info_label.set_selectable(true);
#ifdef GOLNN_HAS_VULKAN
	if(m_use_vulkan)
	{
		m_window.set_title("GameOfLifeNN - Vulkan");
		m_vulkan_placeholder.set_expand(true);
		m_content_box.append(m_vulkan_placeholder);
	}
	else
#endif
	{
		m_window.set_title("GameOfLifeNN - OpenGL");
		m_graph.set_expand(true);
		m_content_box.append(m_graph);
	}
	m_content_box.append(m_side_scroller);
	m_main_box.append(m_content_box);
	m_main_box.append(m_info_label);
	m_stats_label.set_wrap(true);
	m_main_box.append(m_stats_label);
	m_window.set_child(m_main_box);
	m_app->add_window(m_window);
	m_window.set_can_focus();
	m_window.grab_focus();

	auto controller = Gtk::EventControllerKey::create();
	controller->signal_key_pressed().connect(sigc::mem_fun(*this, &Game::on_key_pressed), false);
	controller->signal_key_released().connect(sigc::mem_fun(*this, &Game::on_key_released), false);
	m_window.add_controller(controller);
#ifdef GOLNN_HAS_VULKAN
	auto drag = Gtk::GestureDrag::create();
	drag->set_button(1);
	drag->set_exclusive(true);
	drag->signal_drag_begin().connect([this](double, double) {
		m_drag_offset_x = 0.0;
		m_drag_offset_y = 0.0;
	});
	drag->signal_drag_update().connect([this](const double x, const double y) {
		if(!m_use_vulkan) return;
		m_vulkan_renderer.mouse_drag_delta(x - m_drag_offset_x, y - m_drag_offset_y);
		m_drag_offset_x = x;
		m_drag_offset_y = y;
	});
	drag->signal_drag_end().connect([this](double, double) {
		m_drag_offset_x = 0.0;
		m_drag_offset_y = 0.0;
	});
	m_vulkan_placeholder.add_controller(drag);
#endif
	setup_world_bounds();

	// Only the primary GUI instance reaches startup. Keep each session separate.
	const auto directory = std::filesystem::path(g_get_user_state_dir()) / "golnn" / "history";
	std::error_code error;
	std::filesystem::create_directories(directory, error);
	const auto now = std::time(nullptr);
	std::ostringstream filename;
	filename << std::put_time(std::localtime(&now), "%Y-%m-%d_%H-%M-%S")
		<< "_" << m_simulation.get_config().seed << ".csv";
	const auto path = directory / filename.str();
	if(error || !m_simulation.start_history(path.string()))
		std::cerr << "Cannot save simulation history to " << path << '\n';
	else
	{
		std::clog << "Saving simulation history to " << path << '\n';
		const auto agents = directory / (path.stem().string() + ".agents.csv");
		if(!m_simulation.start_agent_history(agents.string()))
			std::cerr << "Cannot save individual history to " << agents << '\n';
	}

	m_window.signal_realize().connect([this]() {
		m_timer_connection = Glib::signal_timeout().connect(
			sigc::mem_fun(*this, &Game::on_timer_tick), 4);
		m_simulation_thread = std::jthread([this](const std::stop_token stop_token) {
			run_simulation(stop_token);
		});
	});
	m_window.signal_unrealize().connect([this]() {
		m_timer_connection.disconnect();
#ifdef GOLNN_HAS_VULKAN
		m_vulkan_renderer.shutdown();
		m_wayland_subsurface.shutdown();
#endif
		stop_simulation();
	});
	m_window.show();
#ifdef GOLNN_HAS_VULKAN
	// Optional smoke-test hooks: normal interactive runs leave both unset.
	if(const char* value = std::getenv("GOLNN_TEST_RESIZE_MS"))
	{
		const int delay = std::atoi(value);
		if(delay > 0) Glib::signal_timeout().connect([this]() {
			m_window.set_default_size(900, 600);
			return false;
		}, static_cast<unsigned int>(delay));
	}
	if(const char* value = std::getenv("GOLNN_AUTO_CLOSE_MS"))
	{
		const int delay = std::atoi(value);
		if(delay > 0) Glib::signal_timeout().connect([this]() {
			m_window.close();
			return false;
		}, static_cast<unsigned int>(delay));
	}
#endif
}

int Game::run()
{
	const int result = m_app->run();
	stop_simulation();
	m_simulation.finish_history();
	return result;
}

void Game::stop_simulation()
{
	if(m_simulation_thread.joinable())
	{
		m_simulation_thread.request_stop();
		m_simulation_thread.join();
	}
}

void Game::run_simulation(const std::stop_token stop_token)
{
	using Clock = std::chrono::steady_clock;
	constexpr auto tick_duration = std::chrono::milliseconds(TICK_RATE_MS);
	auto next_tick = Clock::now();
	try
	{
		while(!stop_token.stop_requested())
		{
			if(!m_paused.load(std::memory_order_relaxed)) m_simulation.tick();
			next_tick += tick_duration;
			const auto now = Clock::now();
			if(now - next_tick > tick_duration * 4) next_tick = now + tick_duration;
			std::this_thread::sleep_until(next_tick);
		}
	}
	catch(const std::exception& error)
	{
		std::cerr << "Simulation thread stopped after an error: " << error.what() << '\n';
	}
	catch(...)
	{
		std::cerr << "Simulation thread stopped after an unknown error.\n";
	}
}

void Game::add_section_heading(const Glib::ustring& text)
{
	auto* label = Gtk::make_managed<Gtk::Label>(text);
	label->set_xalign(0.0f);
	label->add_css_class("title-4");
	m_side_panel.append(*label);
}

void Game::add_switch_row(const Glib::ustring& text, Gtk::Switch& control)
{
	auto* row = Gtk::make_managed<Gtk::Box>(Gtk::Orientation::HORIZONTAL, 8);
	auto* label = Gtk::make_managed<Gtk::Label>(text);
	label->set_xalign(0.0f);
	control.set_halign(Gtk::Align::END);
	control.set_tooltip_text(text);
	row->append(*label);
	row->append(control);
	m_side_panel.append(*row);
}

void Game::setup_experiment_panel()
{
	m_side_panel.set_orientation(Gtk::Orientation::VERTICAL);
	m_side_panel.set_spacing(7);
	m_side_panel.set_margin(12);
	m_side_scroller.set_child(m_side_panel);
	m_side_scroller.set_size_request(324, -1);
	m_side_scroller.set_policy(Gtk::PolicyType::NEVER, Gtk::PolicyType::AUTOMATIC);
	m_side_scroller.set_propagate_natural_width(false);
	m_side_scroller.set_hexpand(false);
	m_side_panel.set_valign(Gtk::Align::START);

	add_section_heading("Experiment controls");
	m_pause_button.set_label("Pause simulation");
	m_pause_button.signal_clicked().connect([this]() {
		const bool paused = !m_paused.load(std::memory_order_relaxed);
		m_paused.store(paused, std::memory_order_relaxed);
		m_pause_button.set_label(paused ? "Resume simulation" : "Pause simulation");
	});
	m_side_panel.append(m_pause_button);

	m_energy_learning_switch.set_active(m_simulation.get_config().energy_reward_learning);
	add_switch_row("Energy-outcome learning", m_energy_learning_switch);
	m_energy_learning_switch.property_active().signal_changed().connect([this]() {
		m_simulation.set_energy_reward_learning(m_energy_learning_switch.get_active());
	});
	m_thermoregulation_switch.set_active(m_simulation.get_config().feeder_group_max_energy_saving > 0.0f);
	add_switch_row("Group thermoregulation", m_thermoregulation_switch);
	m_thermoregulation_switch.property_active().signal_changed().connect([this]() {
		m_simulation.set_feeder_group_energy_saving(m_thermoregulation_switch.get_active() ? 0.15f : 0.0f);
	});

	auto* toxic_label = Gtk::make_managed<Gtk::Label>("Toxic vegetation on new spawns (%)");
	toxic_label->set_xalign(0.0f);
	m_side_panel.append(*toxic_label);
	const auto toxic_adjustment = Gtk::Adjustment::create(
		m_simulation.get_config().toxic_vegetation_probability * 100.0, 0.0, 100.0, 1.0, 5.0);
	m_toxic_probability_scale.set_adjustment(toxic_adjustment);
	m_toxic_probability_scale.set_digits(0);
	m_toxic_probability_scale.set_draw_value(true);
	toxic_adjustment->signal_value_changed().connect([this, adjustment = toxic_adjustment.get()]() {
		m_simulation.set_toxic_vegetation_probability(static_cast<float>(adjustment->get_value() / 100.0));
	});
	m_side_panel.append(m_toxic_probability_scale);

	auto* lifetime_label = Gtk::make_managed<Gtk::Label>("Food lifetime (ticks, 0 = no decay)");
	lifetime_label->set_xalign(0.0f);
	m_side_panel.append(*lifetime_label);
	const auto lifetime_adjustment = Gtk::Adjustment::create(
		static_cast<double>(m_simulation.get_config().food_lifetime_ticks), 0.0, 5000.0, 100.0, 500.0);
	m_food_lifetime_scale.set_adjustment(lifetime_adjustment);
	m_food_lifetime_scale.set_digits(0);
	m_food_lifetime_scale.set_draw_value(true);
	lifetime_adjustment->signal_value_changed().connect([this, adjustment = lifetime_adjustment.get()]() {
		m_simulation.set_food_lifetime_ticks(static_cast<std::size_t>(std::llround(adjustment->get_value())));
	});
	m_side_panel.append(m_food_lifetime_scale);

	auto* control_note = Gtk::make_managed<Gtk::Label>(
		"Changes apply on the next tick. Existing food ages and learned policies are preserved.");
	control_note->set_xalign(0.0f);
	control_note->set_wrap(true);
	control_note->add_css_class("dim-label");
	m_side_panel.append(*control_note);
	m_side_panel.append(*Gtk::make_managed<Gtk::Separator>(Gtk::Orientation::HORIZONTAL));

	add_section_heading("Population by brain size");
	auto* grid = Gtk::make_managed<Gtk::Grid>();
	grid->set_column_spacing(10);
	grid->set_row_spacing(3);
	const std::array names{"Small", "Medium", "Large"};
	for(int row = 1; row <= 2; ++row)
	{
		auto* label = Gtk::make_managed<Gtk::Label>(row == 1 ? "Feeders" : "Predators");
		label->set_xalign(0.0f);
		grid->attach(*label, 0, row);
	}
	for(int i = 0; i < 3; ++i)
	{
		auto* header = Gtk::make_managed<Gtk::Label>(names[i]);
		header->add_css_class("dim-label");
		header->set_hexpand(true);
		grid->attach(*header, i + 1, 0);
		grid->attach(m_feeder_counts[i], i + 1, 1);
		grid->attach(m_predator_counts[i], i + 1, 2);
	}
	m_side_panel.append(*grid);
	add_section_heading("Live measurements");
	for(Gtk::Label* label : {&m_cohesion_label, &m_food_outcomes_label, &m_survival_label, &m_learning_label})
	{
		label->set_xalign(0.0f);
		label->set_wrap(true);
		label->set_selectable(true);
		m_side_panel.append(*label);
	}
	auto* evidence_note = Gtk::make_managed<Gtk::Label>(
		"These are observations, not an A/B result. Use tools/ab_experiment.py for matched-seed comparisons.");
	evidence_note->set_xalign(0.0f);
	evidence_note->set_wrap(true);
	evidence_note->add_css_class("dim-label");
	m_side_panel.append(*evidence_note);
}

void Game::update_experiment_metrics(const EcologyStats& stats)
{
	for(std::size_t i = 0; i < m_feeder_counts.size(); ++i)
	{
		const auto tier = static_cast<std::size_t>(BrainTier::SMALL) + i;
		m_feeder_counts[i].set_text(std::to_string(stats.feeder_tiers[tier]));
		m_predator_counts[i].set_text(std::to_string(stats.predator_tiers[tier]));
	}
	m_cohesion_label.set_text(
		"Cohesion\nMean nearest feeder: "
		+ (stats.feeders > 1 ? fixed_number(stats.mean_feeder_nearest_distance) + " units" : "—")
		+ "\nGrouped (<" + fixed_number(stats.feeder_group_radius) + " units): "
		+ std::to_string(stats.grouped_feeders) + "/" + std::to_string(stats.feeders)
		+ " (" + fixed_number(stats.grouped_feeder_fraction * 100.0) + "%)");

	const std::size_t toxic_eaten = stats.total_toxic_vegetables_eaten;
	const std::size_t beneficial_eaten = stats.total_vegetables_eaten - toxic_eaten;
	const double toxic_share = stats.total_vegetables_eaten > 0
		? 100.0 * static_cast<double>(toxic_eaten) / static_cast<double>(stats.total_vegetables_eaten) : 0.0;
	m_food_outcomes_label.set_text(
		"Food outcomes\nBeneficial eaten: " + std::to_string(beneficial_eaten)
		+ " | Toxic eaten: " + std::to_string(toxic_eaten)
		+ " (" + fixed_number(toxic_share) + "%)\nFood spoiled: " + std::to_string(stats.total_food_decayed)
		+ "\nDeclined contacts: " + std::to_string(stats.declined)
		+ " (" + std::to_string(stats.toxic_declined) + " toxic)"
		+ "\nWitnessed meals: " + std::to_string(stats.witnessed)
		+ "\nPredation hits: " + std::to_string(stats.total_predation_events)
		+ " | Meat eaten: " + std::to_string(stats.total_meat_eaten)
		+ "\nPredator turn: " + fixed_number(stats.mean_predator_turn_angle * 180.0 / 3.14159265358979323846)
		+ " deg/tick");

	m_survival_label.set_text(
		"Survival\nMean age: " + fixed_number(stats.mean_age) + " ticks"
		+ " | Mean energy: " + fixed_number(stats.mean_energy)
		+ "\nBirths: " + std::to_string(stats.total_births)
		+ " | Deaths: " + std::to_string(stats.total_deaths));

	m_learning_label.set_text(
		"Learning and states\nAutonomy: " + fixed_number(stats.mean_autonomy * 100.0) + "%"
		+ " | Reward: " + fixed_number(stats.mean_energy_reward, 3)
		+ "\nRest " + std::to_string(stats.state_counts[4])
		+ " | Graze " + std::to_string(stats.state_counts[5])
		+ " | Explore " + std::to_string(stats.state_counts[6])
		+ " | Investigate " + std::to_string(stats.state_counts[7]));
}

void Game::setup_world_bounds()
{
	const float half = m_simulation.m_world_size / 2.0f;
	m_grid_data.clear();
	m_grid_data.reserve(24); // 12 cube edges, two vertices each
	// Four edges parallel to each axis. No central floor grid or wall mesh:
	// the agents' universe is outlined without obscuring the scene.
	for(const float y : {-half, half}) for(const float z : {-half, half})
	{
		m_grid_data.push_back({-half, y, z});
		m_grid_data.push_back({half, y, z});
	}
	for(const float x : {-half, half}) for(const float z : {-half, half})
	{
		m_grid_data.push_back({x, -half, z});
		m_grid_data.push_back({x, half, z});
	}
	for(const float x : {-half, half}) for(const float y : {-half, half})
	{
		m_grid_data.push_back({x, y, -half});
		m_grid_data.push_back({x, y, half});
	}
	m_graph.set_grid_data(m_grid_data);
#ifdef GOLNN_HAS_VULKAN
	m_vulkan_renderer.set_grid_data(m_grid_data);
#endif
}

#ifdef GOLNN_HAS_VULKAN
void Game::fallback_to_opengl(const std::string_view reason)
{
	if(!reason.empty()) std::cerr << "Vulkan unavailable; using OpenGL: " << reason << '\n';
	m_vulkan_renderer.shutdown();
	m_wayland_subsurface.shutdown();
	m_use_vulkan = false;
	m_vulkan_ready = false;
	m_content_box.remove(m_vulkan_placeholder);
	m_graph.set_expand(true);
	m_content_box.prepend(m_graph);
	m_graph.set_grid_data(m_grid_data);
	m_graph.set_render_snapshot(m_simulation.render_snapshot());
	m_window.set_title("GameOfLifeNN - OpenGL");
}

void Game::update_vulkan()
{
	const auto widget_origin = m_vulkan_placeholder.compute_point(
		m_window, Gdk::Graphene::Point(0.0f, 0.0f));
	if(!widget_origin) return;
	double surface_transform_x = 0.0;
	double surface_transform_y = 0.0;
	m_window.get_surface_transform(surface_transform_x, surface_transform_y);
	const int scene_x = static_cast<int>(std::lround(widget_origin->get_x() + surface_transform_x));
	const int scene_y = static_cast<int>(std::lround(widget_origin->get_y() + surface_transform_y));
	if(!m_vulkan_ready)
	{
		const int width = m_vulkan_placeholder.get_width();
		const int height = m_vulkan_placeholder.get_height();
		if(width <= 1 || height <= 1) return;
		auto gdk_display = Gdk::Display::get_default();
		auto gdk_surface = m_window.get_surface();
		if(!gdk_display || !gdk_surface
			|| !GDK_IS_WAYLAND_DISPLAY(gdk_display->gobj())
			|| !GDK_IS_WAYLAND_SURFACE(gdk_surface->gobj()))
		{
			fallback_to_opengl("a native Wayland surface is required");
			return;
		}
		wl_display* display = gdk_wayland_display_get_wl_display(gdk_display->gobj());
		wl_compositor* compositor = gdk_wayland_display_get_wl_compositor(gdk_display->gobj());
		wl_surface* parent = gdk_wayland_surface_get_wl_surface(gdk_surface->gobj());
		if(display == nullptr || compositor == nullptr || parent == nullptr)
		{
			fallback_to_opengl("native Wayland handles are unavailable");
			return;
		}
		std::string error;
		if(!m_wayland_subsurface.initialize(*display, *compositor, *parent, error)
			|| !m_vulkan_renderer.initialize(*display, m_wayland_subsurface.surface(),
				static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), error))
		{
			fallback_to_opengl(error);
			return;
		}
		m_wayland_subsurface.set_position(scene_x, scene_y);
		m_wayland_subsurface.set_logical_size(width, height);
		m_vulkan_x = scene_x;
		m_vulkan_y = scene_y;
		m_vulkan_width = width;
		m_vulkan_height = height;
		m_vulkan_ready = true;
		std::cout << "Renderer: native Vulkan/Wayland subsurface\n";
		std::cout << "Vulkan scene geometry: position=" << scene_x << ',' << scene_y
			<< " size=" << width << 'x' << height
			<< " surface=" << gdk_surface_get_width(gdk_surface->gobj()) << 'x'
			<< gdk_surface_get_height(gdk_surface->gobj())
			<< " transform=" << surface_transform_x << ',' << surface_transform_y
			<< " scale=" << gdk_surface_get_scale(gdk_surface->gobj()) << '\n';
	}
	if(scene_x != m_vulkan_x || scene_y != m_vulkan_y)
	{
		m_vulkan_x = scene_x;
		m_vulkan_y = scene_y;
		m_wayland_subsurface.set_position(scene_x, scene_y);
	}
	const int width = m_vulkan_placeholder.get_width();
	const int height = m_vulkan_placeholder.get_height();
	if(width > 1 && height > 1 && (width != m_vulkan_width || height != m_vulkan_height))
	{
		m_vulkan_width = width;
		m_vulkan_height = height;
		m_wayland_subsurface.set_logical_size(width, height);
		m_vulkan_renderer.resize(static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height));
	}
	m_vulkan_renderer.update_scene(m_key_w, m_key_s, m_key_a, m_key_d, m_key_shift);
	std::string error;
	if(!m_vulkan_renderer.render(error)) fallback_to_opengl(error);
}


#endif

bool Game::on_key_pressed(const guint keyval, guint, Gdk::ModifierType)
{
	switch(keyval)
	{
		case GDK_KEY_w: case GDK_KEY_W: m_key_w = true; break;
		case GDK_KEY_s: case GDK_KEY_S: m_key_s = true; break;
		case GDK_KEY_a: case GDK_KEY_A: m_key_a = true; break;
		case GDK_KEY_d: case GDK_KEY_D: m_key_d = true; break;
		case GDK_KEY_Shift_L:
		case GDK_KEY_Shift_R: m_key_shift = true; break;
		case GDK_KEY_0: m_simulation.select_mixed_brains(); break;
		case GDK_KEY_1: m_simulation.set_brain_tier(BrainTier::SMALL); break;
		case GDK_KEY_2: m_simulation.set_brain_tier(BrainTier::MEDIUM); break;
		case GDK_KEY_3: m_simulation.set_brain_tier(BrainTier::LARGE); break;
		case GDK_KEY_e: case GDK_KEY_E: m_simulation.spawn_new_agents(20); break;
		case GDK_KEY_r: case GDK_KEY_R: m_simulation.spawn_new_food(100, 0.1f); break;
		case GDK_KEY_Escape: m_window.close(); break;
	}
	return true;
}

void Game::on_key_released(const guint keyval, guint, Gdk::ModifierType)
{
	switch(keyval)
	{
		case GDK_KEY_w: case GDK_KEY_W: m_key_w = false; break;
		case GDK_KEY_s: case GDK_KEY_S: m_key_s = false; break;
		case GDK_KEY_a: case GDK_KEY_A: m_key_a = false; break;
		case GDK_KEY_d: case GDK_KEY_D: m_key_d = false; break;
		case GDK_KEY_Shift_L:
		case GDK_KEY_Shift_R: m_key_shift = false; break;
	}
}

bool Game::on_timer_tick()
{
#ifdef GOLNN_HAS_VULKAN
	if(m_use_vulkan) update_vulkan();
	else
#endif
		m_graph.update_scene(m_key_w, m_key_s, m_key_a, m_key_d, m_key_shift);
	const auto snapshot = m_simulation.render_snapshot();
	if(!snapshot) return true;
#ifdef GOLNN_HAS_VULKAN
	if(m_use_vulkan) m_vulkan_renderer.set_render_snapshot(snapshot);
	else
#endif
		m_graph.set_render_snapshot(snapshot);

	const EcologyStats& stats = snapshot->stats;
	update_experiment_metrics(stats);
	m_stats_label.set_text(
		"Tick " + std::to_string(stats.tick) +
		" | Feeders " + std::to_string(stats.feeders) +
		" | Predators " + std::to_string(stats.predators) +
		" | Vegetation " + std::to_string(stats.vegetables) +
		" (Toxic " + std::to_string(stats.toxic_vegetables) + ")" +
		" | Meat " + std::to_string(stats.meat) +
		" | Births " + std::to_string(stats.total_births) +
		" | Deaths " + std::to_string(stats.total_deaths) +
		" | Workers " + std::to_string(snapshot->worker_count) +
		" | Autonomy " + std::to_string(static_cast<int>(stats.mean_autonomy * 100.0)) + "%" +
		" | Reward " + std::to_string(stats.mean_energy_reward).substr(0, 5) +
		" | Rest " + std::to_string(stats.state_counts[4]) +
		" Graze " + std::to_string(stats.state_counts[5]) +
		" Explore " + std::to_string(stats.state_counts[6]) +
		" Investigate " + std::to_string(stats.state_counts[7]) +
		" | Next brain " + std::string(snapshot->mixed_brains ? "mixed" : brain_tier_name(snapshot->selected_brain_tier)) +
		" [S " + std::to_string(stats.brain_tier_counts[static_cast<std::size_t>(BrainTier::SMALL)]) +
		" M " + std::to_string(stats.brain_tier_counts[static_cast<std::size_t>(BrainTier::MEDIUM)]) +
		" L " + std::to_string(stats.brain_tier_counts[static_cast<std::size_t>(BrainTier::LARGE)]) + "]"
#ifdef GOLNN_HAS_VULKAN
		+ (m_use_vulkan ? " | Vulkan" : " | OpenGL")
#endif
	);
	return true;
}

int main()
{
	try
	{
		Game game;
		return game.run();
	}
	catch(const std::exception& error)
	{
		std::cerr << error.what() << '\n';
		return EXIT_FAILURE;
	}
}
