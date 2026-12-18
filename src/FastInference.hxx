#ifndef FAST_INFERENCE_HXX
#define FAST_INFERENCE_HXX

#include <vector>
#include <map>
#include <string>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <utility>

struct FastLayer {
    int rows = 0;
    int cols = 0;
    std::vector<double> weights;
    std::vector<double> biases;
};

struct RegionData {
    bool is_valid = false;
    std::vector<FastLayer> layers;

    size_t max_width = 0;

    std::vector<double> in_mean; //[T_mean, P_mean]
    std::vector<double> in_std;

    std::vector<double> out_mean;
    std::vector<double> out_std;
    double log_mean = 0.0, log_std = 0.0;
    bool ignore_h = false;   // PH région 4 : T ne dépend que de P
};

struct FastResult {
    double G;
    double dG_dP;
    double dG_dT;
    double d2G_dP2;
    double d2G_dT2;
    double d2G_dPdT;
};

struct Domain {
    double T_min = -INFINITY, T_max = INFINITY, P_min = -INFINITY, P_max = INFINITY, P5_max = INFINITY, tol = 0.0;
    bool contains(double T, double P) const { return T >= T_min && T <= T_max && P >= P_min && P <= P_max && (T <= 1073.15 || P <= P5_max); }
    double clamp(double x, double lo, double hi) const { return (x < lo && x >= lo * (1.0 - tol)) ? lo : (x > hi && x <= hi * (1.0 + tol)) ? hi : x; }
};

class FastInference {
public:
    Domain domain;
    FastInference() = default;
    ~FastInference() = default;

    void load_from_json_file(const std::string& json_path, const std::vector<int>& regions_to_load);

    void load_secondary_from_json_file(const std::string& json_path);

    FastResult compute(int region_id, double p, double T) const;

    void compute(int n, const double* p, const double* T, FastResult* out) const;
    void compute(int n, const double* p, const double* T, double* G, bool exp = false) const;

    double compute_val(double p, double h, const FastInference& pt) const;
    void compute_val(int n, const double* p, const double* h, const FastInference& pt, double* T) const;

private:
    std::map<int, RegionData> regions_map_;
    int newton_ = 0;   // PH : bit r = 1 si T de la région r reçoit un pas de Newton du modèle PT (clé "newton" du JSON)
    double refine(int r, double p, double h, double T, const FastInference& pt) const;
    template <class R> void batch(int n, const double* p, const double* T, R* out, bool e) const;
    template <bool Full> FastResult scalar(int region_id, double p, double T) const;

    struct ThreadData {
        size_t cap = 0;
        std::vector<double> buf_val, buf_dp, buf_dt;
        std::vector<double> buf_d2p, buf_d2t, buf_d2pt;

        std::vector<double> next_val, next_dp, next_dt;
        std::vector<double> next_d2p, next_d2t, next_d2pt;

        void ensure(size_t n) {
            if (cap >= n) return;
            cap = n;
            buf_val.resize(n);  buf_dp.resize(n);  buf_dt.resize(n);
            buf_d2p.resize(n);  buf_d2t.resize(n); buf_d2pt.resize(n);
            next_val.resize(n); next_dp.resize(n); next_dt.resize(n);
            next_d2p.resize(n); next_d2t.resize(n); next_d2pt.resize(n);
        }
    };

    static ThreadData& tls();
};

class RhoEInference {
public:
    void load(const std::string& json_path);
    std::pair<double, double> compute(double rho, double e) const;
    int region(double rho, double e) const;

private:
    struct Curve { double d0 = 0.0, d1 = 1.0; std::vector<double> c; double operator()(double x) const; };
    struct Knots { std::vector<double> rho, e; double operator()(double r) const; };
    struct Net { std::vector<FastLayer> layers; double operator()(double x0, double x1) const; };
    struct Region { double in_mean[2], in_std[2], out_mean[2], out_std[2]; Net net[2]; };

    std::map<int, Region> regions_;
    bool public_ = false;
    Curve liquid_, vapor_, hot_;
    Knots saturation_, liquid_k_, dense_, hot_k_;
    double tie_[2][2] = {};
    Curve rho0_, t0_, p0_, rho1_, t1_, a_, b_, tsat_;
    double anchor_p_ = 20.0, log_p_max_ = 0.0;
};

#endif
