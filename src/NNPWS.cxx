#include "NNPWS.hxx"
#include <map>
#include <memory>

#ifdef NNPWS_USE_OPENMP
  #include <omp.h>
#endif

#ifdef NNPWS_WITH_CUDA
  #include "FastInferenceCuda.cuh"
  #include <cmath>
using Engine = gpu::FastInference;
#else
using Engine = FastInference;
#endif

template <class E>
static const E& model(const std::string& path, bool secondary) {
    static std::map<std::string, std::unique_ptr<E>> models;
    std::unique_ptr<E>& eng = models[(secondary ? "PH " : "PT ") + path];
    if (!eng) {
        auto loaded = std::make_unique<E>();
        if (secondary) loaded->load_secondary_from_json_file(path);
        else loaded->load_from_json_file(path, {1,2,3,4,5});
        eng = std::move(loaded);
    }
    return *eng;
}

template <class E>
static const E& rhoe_model(const std::string& path) {
    static std::map<std::string, std::unique_ptr<E>> models;
    std::unique_ptr<E>& eng = models[path];
    if (!eng) {
        auto loaded = std::make_unique<E>();
        loaded->load(path);
        eng = std::move(loaded);
    }
    return *eng;
}

NNPWS::NNPWS(inputPair varnames) : inputPr_(varnames) {}

#if __cplusplus >= 201703L
NNPWS::NNPWS(inputPair varnames, double var1, double var2,
             const std::string& path_main_model,
             const std::optional<const std::string>& path_secondary_model)
: inputPr_(varnames)
{
    setNeuralNetworks(path_main_model, path_secondary_model);

    switch(varnames) {
        case PT: setPT(var1, var2); break;
        case PH: setPH(var1, var2); break;
        default: throw std::runtime_error("not implemented");
    }
}
#else
NNPWS::NNPWS(inputPair varnames, double var1, double var2,
             const std::string& path_main_model,
             const std::string& path_secondary_model)
: inputPr_(varnames)
{
    setNeuralNetworks(path_main_model, path_secondary_model);

    switch(varnames) {
        case PT: setPT(var1, var2); break;
        case PH: setPH(var1, var2); break;
        default: throw std::runtime_error("not implemented");
    }
}
#endif

#if __cplusplus >= 201703L
NNPWS::NNPWS(inputPair varnames,
             const std::string& path_main_model,
             const std::optional<const std::string>& path_secondary_model)
: inputPr_(varnames)
{
    setNeuralNetworks(path_main_model, path_secondary_model);
}
#else
NNPWS::NNPWS(inputPair varnames,
             const std::string& path_main_model,
             const std::string& path_secondary_model)
: inputPr_(varnames)
{
    setNeuralNetworks(path_main_model, path_secondary_model);
}
#endif

#if __cplusplus >= 201703L
void NNPWS::setNeuralNetworks(const std::string& path_main_model,
                              const std::optional<const std::string>& path_secondary_model)
{
    // JSON is the default for FastInference
    if (ends_with(path_main_model, ".json")) {
        fast_engine_.load_from_json_file(path_main_model, {1,2,3,4,5});
        is_initialized_ = true;
        path_main_model_ = path_main_model;

        if (inputPr_ == PH) {
            if (!path_secondary_model.has_value())
                throw std::runtime_error("PH requires secondary model JSON");
            if (!ends_with(*path_secondary_model, ".json"))
                throw std::runtime_error("PH secondary must be .json");

            fast_engine_backward_.load_secondary_from_json_file(*path_secondary_model);
            path_secondary_model_ = *path_secondary_model;
        }
        if (inputPr_ == RhoE) rhoe_engine_.load(path_secondary_model.value_or(""));
        return;
    }

    throw std::runtime_error("provide .json model paths for single calls");
}
#else
void NNPWS::setNeuralNetworks(const std::string& path_main_model,
                              const std::string& path_secondary_model)
{
    // JSON is the default for FastInference
    if (ends_with(path_main_model, ".json")) {
        fast_engine_.load_from_json_file(path_main_model, {1,2,3,4,5});
        is_initialized_ = true;
        path_main_model_ = path_main_model;

        if (inputPr_ == PH) {
            if (!path_secondary_model.compare(""))
                throw std::runtime_error("PH requires secondary model JSON");
            if (!ends_with(path_secondary_model, ".json"))
                throw std::runtime_error("PH secondary must be .json");

            fast_engine_backward_.load_secondary_from_json_file(path_secondary_model);
            path_secondary_model_ = path_secondary_model;
        }
        if (inputPr_ == RhoE) rhoe_engine_.load(path_secondary_model);
        return;
    }

    throw std::runtime_error("provide .json model paths for single calls");
}
#endif

void NNPWS::setPT(double p, double T) {
    if (p_ != p || T_ != T || !valid_) {
        p_ = p;
        T_ = T;
        calculateG_derivatives();
    }
}

void NNPWS::setPH(double p, double h) {
    if (p_ != p || h_ != h || !valid_) {
        p_ = p;
        h_ = h;
        calculateT();
        setPT(p_, T_);
    }
}

void NNPWS::setRhoE(double rho, double e) {
    if (inputPr_ != RhoE) throw std::runtime_error("input pair != RhoE");
    const std::pair<double, double> pT = rhoe_engine_.compute(rho, e);
    const Domain& d = fast_engine_.domain;
    setPT(d.clamp(pT.first, d.P_min, d.P_max), d.clamp(pT.second, d.T_min, d.T_max));
}

void NNPWS::calculateT() {
    valid_ = false;
    if (!is_initialized_) throw std::runtime_error("Models not set: call setNeuralNetworks()");
    if (inputPr_ != PH) throw std::runtime_error("input pair != PH");

    const Domain& d = fast_engine_.domain;
    T_ = d.clamp(fast_engine_backward_.compute_val(p_, h_, fast_engine_), d.T_min, d.T_max);
}

void NNPWS::calculateG_derivatives() {
    valid_ = false;
    if (!is_initialized_) throw std::runtime_error("Models not set: call setNeuralNetworks()");

    const Region r = Regions_Boundaries::determine_region(T_, p_);
    if (r == out_of_regions) throw std::runtime_error("TP out of region");
    if (!fast_engine_.domain.contains(T_, p_)) throw std::runtime_error("TP out of domain");

    g_derivatives_ = fast_engine_.compute((int)r, p_, T_);

    if (std::abs(g_derivatives_.dG_dP) < precision_)
        throw std::runtime_error("volume close to 0");

    valid_ = true;
}

void NNPWS::compute_batch_PT(const std::vector<double>& p_list,
                             const std::vector<double>& T_list,
                             std::vector<FastResult>& results,
                             const std::string& path_main_model)
{
    if (p_list.size() != T_list.size())
        throw std::invalid_argument("compute_batch_PT: P and T size mismatch");
    if (!ends_with(path_main_model, ".json"))
        throw std::runtime_error("compute_batch_PT: expected .json");

    const size_t n = p_list.size();
    results.resize(n);
    model<Engine>(path_main_model, false).compute((int)n, p_list.data(), T_list.data(), results.data());
}

void NNPWS::compute_batch_PH(const std::vector<double>& p_list,
                             const std::vector<double>& h_list,
                             std::vector<double>& T_list,
                             std::vector<FastResult>& results,
                             const std::string& path_main_model,
                             const std::string& path_secondary_model)
{
    if (p_list.size() != h_list.size())
        throw std::invalid_argument("compute_batch_PH: P and H size mismatch");
    if (!ends_with(path_main_model, ".json") || !ends_with(path_secondary_model, ".json"))
        throw std::runtime_error("compute_batch_PH: expected (.json,.json)");

    const size_t n = p_list.size();
    T_list.resize(n);
    model<Engine>(path_secondary_model, true).compute_val((int)n, p_list.data(), h_list.data(), model<Engine>(path_main_model, false), T_list.data());
    compute_batch_PT(p_list, T_list, results, path_main_model);
}

void NNPWS::compute_batch_RhoE(const std::vector<double>& rho_list,
                               const std::vector<double>& e_list,
                               std::vector<double>& p_list,
                               std::vector<double>& T_list,
                               std::vector<FastResult>& results,
                               const std::string& path_main_model,
                               const std::string& path_secondary_model)
{
    if (rho_list.size() != e_list.size())
        throw std::invalid_argument("compute_batch_RhoE: rho and e size mismatch");
    if (!ends_with(path_main_model, ".json") || !ends_with(path_secondary_model, ".json"))
        throw std::runtime_error("compute_batch_RhoE: expected (.json,.json)");

    const size_t n = rho_list.size();
    p_list.resize(n);
    T_list.resize(n);

#ifdef NNPWS_WITH_CUDA
    rhoe_model<gpu::RhoEInference>(path_secondary_model).compute((int)n, rho_list.data(), e_list.data(), model<gpu::FastInference>(path_main_model, false), p_list.data(), T_list.data());
#else
    const RhoEInference& rhoe = rhoe_model<RhoEInference>(path_secondary_model);
    const Domain& d = model<FastInference>(path_main_model, false).domain;

#ifdef NNPWS_USE_OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (size_t i = 0; i < n; ++i) {
        try {
            const std::pair<double, double> pT = rhoe.compute(rho_list[i], e_list[i]);
            p_list[i] = d.clamp(pT.first, d.P_min, d.P_max);
            T_list[i] = d.clamp(pT.second, d.T_min, d.T_max);
        } catch (...) {
            p_list[i] = NAN;
            T_list[i] = NAN;
        }
    }
#endif

    compute_batch_PT(p_list, T_list, results, path_main_model);
}

void NNPWS::compute_batch_mu_k(const std::vector<double>& p_list,
                               const std::vector<double>& T_list,
                               std::vector<double>& mu_list,
                               std::vector<double>& k_list,
                               const std::string& path_mu_model,
                               const std::string& path_k_model)
{
    if (p_list.size() != T_list.size())
        throw std::invalid_argument("compute_batch_mu_k: P and T size mismatch");
    if (!ends_with(path_mu_model, ".json") || !ends_with(path_k_model, ".json"))
        throw std::runtime_error("compute_batch_mu_k: expected (.json,.json)");

    const size_t n = p_list.size();
    mu_list.resize(n);
    k_list.resize(n);
    model<Engine>(path_mu_model, false).compute((int)n, p_list.data(), T_list.data(), mu_list.data(), true);
    model<Engine>(path_k_model, false).compute((int)n, p_list.data(), T_list.data(), k_list.data(), true);
}
