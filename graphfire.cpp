#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
using RNG = std::mt19937_64;

constexpr int D = 3;                // Active simulation steps, not minutes.
constexpr int BLOCK_PERIOD = 8;     // 7 plots followed by a street.
constexpr int REACH = 2;            // Maximum row/column offset.
constexpr int PILOT_RUNS = 64;      // Computational budget, not a standard.
constexpr double EPS = 0.03;        // Proposed half-width in fraction units.
constexpr uint64_t MASTER = 12345;
constexpr uint64_t PRODUCTION_OFFSET = 1ULL << 40;

double uniform(RNG& g) {
    return std::generate_canonical<double, 53>(g);
}

struct Stats {
    int n = 0;
    double mean = 0, m2 = 0;
    void add(double x) {
        ++n;
        double delta = x - mean;
        mean += delta / n;
        m2 += delta * (x - mean);
    }
    double sd() const { return n > 1 ? std::sqrt(m2 / (n - 1)) : 0; }
};

struct Edge {
    int to, dr, dc, d2;
};

struct Layout {
    int n;
    // 0 street, 1 higher susceptibility, 2 lower susceptibility, 3 empty.
    std::vector<int> cells, buildings;
    std::vector<std::vector<Edge>> edges;
};

struct Scenario {
    int layout, root;
    double strength, angle;
};

Layout make_layout(int n, uint64_t seed) {
    RNG g(seed);
    Layout l{n, std::vector<int>(n*n), {},
             std::vector<std::vector<Edge>>(n*n)};
    // Scenario coverage choices, not measured construction statistics.
    double occupancy = 0.30 + 0.55 * uniform(g);
    double high_share = 0.10 + 0.80 * uniform(g);
    for (int r = 0; r < n; ++r)
        for (int c = 0; c < n; ++c) {
            int i = r*n + c;
            if (r % BLOCK_PERIOD == 0 || c % BLOCK_PERIOD == 0)
                l.cells[i] = 0;
            else if (uniform(g) >= occupancy)
                l.cells[i] = 3;
            else {
                l.cells[i] = uniform(g) < high_share ? 1 : 2;
                l.buildings.push_back(i);
            }
        }

    for (int i : l.buildings)
        for (int dr = -REACH; dr <= REACH; ++dr)
            for (int dc = -REACH; dc <= REACH; ++dc) {
                if (!dr && !dc) continue;
                int r = i/n + dr, c = i%n + dc;
                if (r < 0 || r >= n || c < 0 || c >= n) continue;
                int j = r*n + c;
                if (l.cells[j] == 1 || l.cells[j] == 2)
                    l.edges[i].push_back({j, dr, dc, dr*dr + dc*dc});
            }
    return l;
}

double probability(double q, double exposure_weight) {
    // Equivalent to 1 - (1-q)^(exposure_weight / D).
    return -std::expm1(std::log1p(-q) * exposure_weight / D);
}

double simulate(const Layout& l, const Scenario& s, double q,
                uint64_t seed, std::vector<int>* trace = nullptr) {
    RNG g(seed);
    std::vector<int> arrival(l.n*l.n, -1);
    std::vector<int> active, next;
    active.push_back(s.root);
    arrival[s.root] = 0;
    int ignited = 1;
    double wr = std::cos(s.angle), wc = std::sin(s.angle);
    for (int t = 0; !active.empty(); ++t) {
        next.clear();
        for (int i : active) {
            for (const auto& e : l.edges[i]) {
                if (arrival[e.to] >= 0) continue;
                double alignment = (e.dr*wr + e.dc*wc) / std::sqrt(e.d2);
                double wind = std::exp2(s.strength * alignment);
                double susceptibility = l.cells[e.to] == 1 ? 1.0 : 0.5;
                double weight = susceptibility * wind / e.d2;
                if (uniform(g) < probability(q, weight)) {
                    arrival[e.to] = t + 1;
                    next.push_back(e.to);
                    ++ignited;
                }
            }
            if (t + 1 - arrival[i] < D) next.push_back(i);
        }
        active.swap(next);
    }
    if (trace) *trace = std::move(arrival);
    return double(ignited) / l.buildings.size();
}

void write_grid(const std::string& path, const std::vector<int>& a, int n) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot write " + path);
    for (int i = 0; i < n*n; ++i)
        out << a[i] << ((i + 1) % n ? ' ' : '\n');
}

void check() {
    double p = probability(0.5, 1.0);
    if (std::abs(1 - std::pow(1 - p, D) - 0.5) > 1e-12)
        throw std::runtime_error("Reference probability test failed");
    if (probability(0.5, 0.25) >= p)
        throw std::runtime_error("Distance test failed");

    // Two buildings with an intervening street cell.
    Layout l{3, {3,3,3,1,0,1,3,3,3}, {3,5},
             std::vector<std::vector<Edge>>(9)};
    l.edges[3].push_back({5,0,2,4});
    l.edges[5].push_back({3,0,-2,4});
    Scenario s{0,3,0,0};
    std::vector<int> a, b;
    if (simulate(l,s,0,7,&a) != 0.5 || a[5] != -1)
        throw std::runtime_error("Zero spread test failed");
    simulate(l,s,0.5,7,&a);
    simulate(l,s,0.5,7,&b);
    if (a != b) throw std::runtime_error("Seed replay test failed");
}

int main(int argc, char** argv) try {
    check();
    if (argc == 2 && std::string(argv[1]) == "--test") {
        std::cout << "Simulator checks passed\n";
        return 0;
    }
    if (argc != 4 && argc != 5) {
        std::cerr << "Usage: graphfire OUTPUT_DIR GRID_SIZE Q [FIXED_RUNS]\n";
        return 2;
    }
    std::string path = argv[1];
    int n = std::stoi(argv[2]);
    double q = std::stod(argv[3]);
    int fixed = argc == 5 ? std::stoi(argv[4]) : 0;
    if (n < 9 || n > 200 || !(q > 0 && q < 1) ||
        (argc == 5 && (fixed < 2 || fixed > 10000)))
        throw std::runtime_error("Expected grid 9..200, 0 < Q < 1, runs 2..10000.");

    std::filesystem::create_directories(path);
    std::vector<Layout> layouts;
    std::vector<Scenario> scenarios;
    RNG master(MASTER);
    const double pi = std::acos(-1.0);
    for (int id = 0; id < 30; ++id) {
        layouts.push_back(make_layout(n, MASTER + id + 1));
        const auto& l = layouts.back();
        if (l.buildings.empty()) throw std::runtime_error("Empty layout");
        write_grid(path+"/layout_"+std::to_string(id)+".txt", l.cells, n);
        for (int j = 0; j < 20; ++j) {
            auto pick = std::uniform_int_distribution<int>(
                0, int(l.buildings.size())-1)(master);
            scenarios.push_back({id, l.buildings[pick],
                                 uniform(master), 2*pi*uniform(master)});
        }
    }

    // Spread the pilot across layouts and wind conditions. Same simulator,
    // separate seeds from production. Use the largest observed pilot SD.
    double max_sd = 0;
    std::ofstream pilot(path+"/pilot.csv");
    pilot << "scenario_id,pilot_n,mean,sd\n";
    for (int k = 0; k < 15; ++k) {
        int id = (2*k)*20 + (k % 20);
        const auto& s = scenarios[id];
        Stats st;
        for (int r = 0; r < PILOT_RUNS; ++r)
            st.add(simulate(layouts[s.layout],s,q,uint64_t(id)*100000+r));
        max_sd = std::max(max_sd, st.sd());
        pilot << id << ',' << st.n << ',' << st.mean << ',' << st.sd() << '\n';
    }
    int suggested = std::max(PILOT_RUNS,
        int(std::ceil(std::pow(1.96 * max_sd / EPS, 2))));
    int N = fixed ? fixed : suggested;

    std::ofstream cfg(path+"/config.txt"), out(path+"/dataset.csv");
    if (!cfg || !out || !pilot) throw std::runtime_error("Cannot write outputs");
    cfg << std::setprecision(12) << "grid_size=" << n << "\nq=" << q
        << "\nburn_steps=" << D << "\nmax_axis_offset=" << REACH
        << "\nmaster_seed=" << MASTER << "\npilot_max_sd=" << max_sd
        << "\npilot_suggested_runs=" << suggested << "\nruns=" << N << '\n';
    out << std::setprecision(12)
        << "layout_id,scenario_id,n,root_r,root_c,wind_strength,wind_angle,"
        << "mean_ignited_fraction,sd_ignited_fraction,n_runs,"
        << "approx_half_width,first_seed,simulation_ms\n";

    for (int id = 0; id < int(scenarios.size()); ++id) {
        const auto& s = scenarios[id];
        const auto& l = layouts[s.layout];
        uint64_t start = PRODUCTION_OFFSET + uint64_t(id)*100000;
        Stats st;
        auto t0 = Clock::now();
        for (int r = 0; r < N; ++r)
            st.add(simulate(l,s,q,start+r));
        double ms = std::chrono::duration<double,std::milli>(
            Clock::now()-t0).count();
        out << s.layout << ',' << id << ',' << n << ','
            << s.root/n << ',' << s.root%n << ',' << s.strength << ','
            << s.angle << ',' << st.mean << ',' << st.sd() << ',' << N << ','
            << 1.96*st.sd()/std::sqrt(N) << ',' << start << ',' << ms << '\n';
    }

    // Replay the first scenario's first production seed for the demo.
    const auto& s = scenarios.front();
    std::vector<int> trace;
    simulate(layouts[s.layout],s,q,PRODUCTION_OFFSET,&trace);
    write_grid(path+"/arrival.txt",trace,n);
    std::cout << "Generated " << scenarios.size() << " scenarios; "
              << N << " runs per scenario (pilot suggested " << suggested
              << ").\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
