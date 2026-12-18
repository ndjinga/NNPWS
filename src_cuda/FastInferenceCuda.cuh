#ifndef FAST_INFERENCE_CUDA_CUH
#define FAST_INFERENCE_CUDA_CUH

#include "FastInference.hxx"
#include <cstddef>

namespace gpu {

constexpr int MAX_LAYERS = 8;
constexpr int MAX_NETS = 8;
constexpr int MAX_WIDTH = 64;

struct FastLayer {
    int rows = 0;
    int cols = 0;
    int weights = 0;
    int biases = 0;
};

struct RegionData {
    int n_layers = 0;
    FastLayer layers[MAX_LAYERS];

    double in_mean[2] = {0.0, 0.0}; //[T_mean, P_mean]
    double in_std[2] = {1.0, 1.0};

    double out_mean = 0.0;
    double out_std = 1.0;
    double log_mean = 0.0, log_std = 0.0;
    bool ignore_h = false;   // PH région 4 : T ne dépend que de P
};

using ::FastResult;

#ifdef __CUDACC__
#define GPU_HD __host__ __device__
#else
#define GPU_HD
#endif

struct Domain {
    double T_min = -INFINITY, T_max = INFINITY, P_min = -INFINITY, P_max = INFINITY, P5_max = INFINITY, tol = 0.0;
    GPU_HD bool contains(double T, double P) const { return T >= T_min && T <= T_max && P >= P_min && P <= P_max && (T <= 1073.15 || P <= P5_max); }
    GPU_HD double clamp(double x, double lo, double hi) const { return (x < lo && x >= lo * (1.0 - tol)) ? lo : (x > hi && x <= hi * (1.0 + tol)) ? hi : x; }
};

struct ModelData {
    int n_nets = 0;
    RegionData nets[MAX_NETS];
    int net_of_region[7] = {-1, -1, -1, -1, -1, -1, -1};
    Domain domain;
};

enum class Precision { Double, Mixed };

class FastInference {
public:
    explicit FastInference(Precision precision = Precision::Mixed) : precision_(precision) {}
    ~FastInference();
    FastInference(const FastInference&) = delete;
    FastInference& operator=(const FastInference&) = delete;

    void load_from_json_file(const std::string& json_path, const std::vector<int>& regions_to_load);
    void load_secondary_from_json_file(const std::string& json_path);

    void compute(int n, const double* p, const double* T, FastResult* out) const;
    void compute(int n, const double* p, const double* T, double* G, bool exp = false) const;

    void compute_val(int n, const double* p, const double* h, const FastInference& pt, double* T) const;

    const Domain& domain() const { return model_.domain; }

private:
    Precision precision_;
    ModelData model_;
    std::vector<double> params_;

    ModelData* d_model_ = nullptr;
    double* d_params_ = nullptr;
    float* d_params_f_ = nullptr;

    int newton_ = 0;   // PH : bit r = 1 si T de la région r reçoit un pas de Newton du modèle PT (clé "newton" du JSON)

    void upload_model();
    void run(int n, const double* p, const double* T, bool derivatives) const;

    struct ThreadData {
        int cap = 0;
        double* p = nullptr;
        double* T = nullptr;
        double* h = nullptr;
        FastResult* out = nullptr;
        int* net = nullptr;
        int* net_sorted = nullptr;
        int* index = nullptr;
        int* index_sorted = nullptr;
        int* start = nullptr;
        void* sort_tmp = nullptr;
        size_t sort_tmp_bytes = 0;
        int cap_ph = 0;
        double* Tb = nullptr;
        FastResult* hb = nullptr;
        int* reg = nullptr;
        void ensure(int n);
        void ensure_ph(int n);
        void release();
    };
    mutable ThreadData ws_;
    void launch(ThreadData& ws, int n, const double* x, bool mixed, bool derivatives, int double_nets = 0) const;
};

struct RhoEData {
    struct Curve { double d0 = 0.0, d1 = 1.0; int c = 0, n = 0; };
    struct Knots { int rho = 0, e = 0, n = 0; };
    struct Net { int n_layers = 0; FastLayer layers[MAX_LAYERS]; };
    struct Region { bool loaded = false; double in_mean[2], in_std[2], out_mean[2], out_std[2]; Net net[2]; };

    Region regions[6] = {};
    bool public_ = false;
    Curve liquid_, vapor_, hot_;
    Knots saturation_, liquid_k_, dense_, hot_k_;
    double tie_[2][2] = {};
    Curve rho0_, t0_, p0_, rho1_, t1_, a_, b_, tsat_;
    double anchor_p_ = 20.0, log_p_max_ = 0.0;
};

class RhoEInference {
public:
    explicit RhoEInference(Precision precision = Precision::Mixed) : precision_(precision) {}
    ~RhoEInference();
    RhoEInference(const RhoEInference&) = delete;
    RhoEInference& operator=(const RhoEInference&) = delete;

    void load(const std::string& json_path);
    void compute(int n, const double* rho, const double* e, const FastInference& pt, double* p, double* T) const;

private:
    Precision precision_;
    RhoEData model_;
    std::vector<double> params_;
    RhoEData* d_model_ = nullptr;
    double* d_params_ = nullptr;
    float* d_params_f_ = nullptr;
    mutable int cap_ = 0;
    mutable double *d_rho_ = nullptr, *d_e_ = nullptr, *d_p_ = nullptr, *d_T_ = nullptr;
};

}

#endif
