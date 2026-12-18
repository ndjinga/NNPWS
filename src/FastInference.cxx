#include "FastInference.hxx"
#include "Regions.hxx"
#include <fstream>
#include <iostream>
#include <type_traits>

#include "json.hpp"
using json = nlohmann::json;

#ifdef NNPWS_USE_OPENMP
  #include <omp.h>
#endif

#if defined(__GLIBC_PREREQ) && defined(__x86_64__) && !defined(__clang__)
#if __GLIBC_PREREQ(2, 35)
extern "C" double tanh(double) noexcept __attribute__((__simd__("notinbranch")));
#endif
#endif

FastInference::ThreadData& FastInference::tls() {
    static thread_local ThreadData td;
    return td;
}

static std::vector<double> j2vec(const json& a) {
    std::vector<double> v;
    v.reserve(a.size());
    for (const auto& x : a) v.push_back(x.get<double>());
    return v;
}

static void load_region_into(RegionData& data, const json& m, const std::string& label) {
    data.is_valid = true;

    data.in_mean  = j2vec(m.at("input_norm").at("mean"));
    data.in_std   = j2vec(m.at("input_norm").at("std"));
    data.out_mean = j2vec(m.at("output_norm").at("mean"));
    data.out_std  = j2vec(m.at("output_norm").at("std"));

    if (data.in_mean.size() != 2 || data.in_std.size() != 2) {
        throw std::runtime_error("[FastInference] Bad input_norm size for " + label);
    }
    
    if (m.contains("preprocessing")) {
        data.log_mean = m.at("preprocessing").at("mean").get<double>();
        data.log_std  = m.at("preprocessing").at("std").get<double>();
    }
    if (m.contains("input_transform")) {   // PH : ln P (région 2), h ignoré (région 4)
        const json& t = m.at("input_transform");
        if (t.value("log_pressure", false)) { data.log_mean = t.at("log_mean").get<double>(); data.log_std = t.at("log_std").get<double>(); }
        data.ignore_h = t.value("ignore_enthalpy", false);
    }
    /*
    if (data.out_mean.size() != 6 || data.out_std.size() != 6) {
        throw std::runtime_error("[FastInference] Bad output_norm size for " + label);
    }
    */

    data.layers.clear();
    data.max_width = 0;

    for (const auto& L : m.at("layers")) {
        if (const std::string t = L.at("type").get<std::string>(); t != "Linear") continue;

        FastLayer fl;
        fl.rows = L.at("out").get<int>();
        fl.cols = L.at("in").get<int>();
        fl.weights = j2vec(L.at("W"));
        fl.biases  = j2vec(L.at("b"));

        if (static_cast<int>(fl.weights.size()) != fl.rows * fl.cols) {
            throw std::runtime_error("[FastInference] Bad W size for " + label);
        }
        if (static_cast<int>(fl.biases.size()) != fl.rows) {
            throw std::runtime_error("[FastInference] Bad b size for " + label);
        }

        data.max_width = std::max(data.max_width, static_cast<size_t>(fl.rows));
        data.layers.push_back(std::move(fl));
    }

    if (data.layers.empty()) {
        throw std::runtime_error("[FastInference] No Linear layers found for " + label);
    }

    data.max_width = std::max<size_t>(data.max_width, 2);
}

void FastInference::load_from_json_file(const std::string& json_path, const std::vector<int>& regions_to_load) {
    std::ifstream f(json_path);
    if (!f) throw std::runtime_error("[FastInference] Cannot open JSON: " + json_path);

    json root;
    f >> root;

    const json& models = root.at("models");
    const json meta = root.value("meta", json::object());
    domain = Domain{};
    if (meta.contains("domain_T_K")) { domain.T_min = meta.at("domain_T_K")[0]; domain.T_max = meta.at("domain_T_K")[1]; }
    if (meta.contains("domain_P_MPa")) { domain.P_min = meta.at("domain_P_MPa")[0]; domain.P_max = meta.at("domain_P_MPa")[1]; }
    domain.P5_max = meta.value("max_region_5_pressure_MPa", INFINITY);
    domain.tol = meta.value("max_error_percent", 0.0) / 100.0;

    regions_map_.clear();

    for (int r : regions_to_load) {
        const std::string rid = std::to_string(r);
        if (!models.contains(rid)) continue;
        const json& m = models.at(rid);
        const bool split = m.contains("split");
        if (split) load_region_into(regions_map_[-r], m.at("vapor"), "region " + rid + " vapor");

        RegionData data;
        load_region_into(data, split ? m.at("liquid") : m, "region " + rid);
        regions_map_[r] = std::move(data);
    }

    if (regions_map_.empty()) {
        throw std::runtime_error("[FastInference] No regions loaded from: " + json_path);
    }
}

void FastInference::load_secondary_from_json_file(const std::string& json_path) {
    std::ifstream f(json_path);
    if (!f) throw std::runtime_error("[FastInference] Cannot open PH JSON: " + json_path);

    json root;
    f >> root;

    const json& models = root.at("models");
    newton_ = 0;
    for (int r : root.value("newton", std::vector<int>{})) newton_ |= 1 << r;
    if (!models.contains("0")) { load_from_json_file(json_path, {1,2,3,4,5}); return; }   // PH par régions

    regions_map_.clear();

    RegionData data;
    load_region_into(data, models.at("0"), "PH model (0)");
    regions_map_[0] = std::move(data);
}

template <bool Full>
FastResult FastInference::scalar(int region_id, double p_real, double T_real) const {
    if (region_id == 3 && regions_map_.count(-3) && Regions_Boundaries::is_region3_vapor(T_real, p_real)) region_id = -3;
    const auto it = regions_map_.find(region_id);
    if (it == regions_map_.end() || !it->second.is_valid) {
        throw std::runtime_error("[FastInference] Region not loaded: " + std::to_string(region_id));
    }
    const RegionData& data = it->second;

    ThreadData& ws = tls();
    ws.ensure(data.max_width);

    auto& buf_val  = ws.buf_val;
    auto& buf_dp   = ws.buf_dp;
    auto& buf_dt   = ws.buf_dt;
    auto& buf_d2p  = ws.buf_d2p;
    auto& buf_d2t  = ws.buf_d2t;
    auto& buf_d2pt = ws.buf_d2pt;

    auto& next_val  = ws.next_val;
    auto& next_dp   = ws.next_dp;
    auto& next_dt   = ws.next_dt;
    auto& next_d2p  = ws.next_d2p;
    auto& next_d2t  = ws.next_d2t;
    auto& next_d2pt = ws.next_d2pt;

    // Inputs order: [T, P]
    const double xT = (T_real - data.in_mean[0]) / data.in_std[0];
    const bool lnP = data.log_std > 0.0;
    const double xP = lnP ? (std::log(p_real) - data.log_mean) / data.log_std : (p_real - data.in_mean[1]) / data.in_std[1];

    // neuron 0 = T_norm
    buf_val[0] = xT;
    buf_dp[0]  = 0.0;
    buf_dt[0]  = 1.0 / data.in_std[0];
    buf_d2p[0] = 0.0; buf_d2t[0] = 0.0; buf_d2pt[0] = 0.0;

    // neuron 1 = P_norm
    buf_val[1] = xP;
    buf_dp[1]  = lnP ? 1.0 / (data.log_std * p_real) : 1.0 / data.in_std[1];
    buf_dt[1]  = 0.0;
    buf_d2p[1] = lnP ? -buf_dp[1] / p_real : 0.0; buf_d2t[1] = 0.0; buf_d2pt[1] = 0.0;

    int n_curr = 2;

    for (size_t l_idx = 0; l_idx < data.layers.size(); ++l_idx) {
        const FastLayer& layer = data.layers[l_idx];
        const bool is_last = (l_idx == data.layers.size() - 1);
        const int n_next = layer.rows;

// #ifdef NNPWS_USE_OPENMP
//         #pragma omp parallel for schedule(static)
// #endif
        for (int r = 0; r < n_next; ++r) {
            double sum_val = layer.biases[r];
            double sum_dp = 0.0, sum_dt = 0.0;
            double sum_d2p = 0.0, sum_d2t = 0.0, sum_d2pt = 0.0;

            for (int c = 0; c < n_curr; ++c) {
                const double w = layer.weights[r * n_curr + c];
                sum_val  += w * buf_val[c];
                sum_dt   += w * buf_dt[c];
                if (!Full) continue;
                sum_dp   += w * buf_dp[c];
                sum_d2p  += w * buf_d2p[c];
                sum_d2t  += w * buf_d2t[c];
                sum_d2pt += w * buf_d2pt[c];
            }

            if (is_last) {
                next_val[r]  = sum_val;
                next_dp[r]   = sum_dp;
                next_dt[r]   = sum_dt;
                next_d2p[r]  = sum_d2p;
                next_d2t[r]  = sum_d2t;
                next_d2pt[r] = sum_d2pt;
            } else {
                const double t = std::tanh(sum_val);
                const double f1 = 1.0 - t * t;          // f'(z) = 1 - tanh^2(z)
                const double f2 = -2.0 * t * f1;        // f''(z) = -2 * tanh(z) * (1 - tanh^2(z))

                next_val[r] = t;
                next_dt[r]  = f1 * sum_dt;
                if (!Full) continue;
                next_dp[r]  = f1 * sum_dp;

                next_d2p[r]  = f1 * sum_d2p  + f2 * (sum_dp * sum_dp);
                next_d2t[r]  = f1 * sum_d2t  + f2 * (sum_dt * sum_dt);
                next_d2pt[r] = f1 * sum_d2pt + f2 * (sum_dp * sum_dt);
            }
        }

// #ifdef NNPWS_USE_OPENMP
//         #pragma omp parallel for schedule(static)
// #endif
        for (int i = 0; i < n_next; ++i) {
            buf_val[i]  = next_val[i];
            buf_dp[i]   = next_dp[i];
            buf_dt[i]   = next_dt[i];
            buf_d2p[i]  = next_d2p[i];
            buf_d2t[i]  = next_d2t[i];
            buf_d2pt[i] = next_d2pt[i];
        }

        n_curr = n_next;
    }

    const double out_std  = data.out_std[0];
    const double out_mean = data.out_mean[0];

    FastResult res{};
    res.G        = buf_val[0] * out_std + out_mean;
    res.dG_dP    = buf_dp[0]  * out_std;
    res.dG_dT    = buf_dt[0]  * out_std;
    res.d2G_dP2  = buf_d2p[0] * out_std;
    res.d2G_dT2  = buf_d2t[0] * out_std;
    res.d2G_dPdT = buf_d2pt[0]* out_std;
    return res;
}

FastResult FastInference::compute(int region_id, double p, double T) const { return scalar<true>(region_id, p, T); }

constexpr int B = 8, WMAX = 64;

// D : 0 = G seul, 1 = G et dérivées premières, 2 = jusqu'aux dérivées secondes
template <int D>
static void forward(const RegionData& d, const double* P, const double* T, double out[6][B]) {
    constexpr int NC = D == 2 ? 6 : D == 1 ? 3 : 1;
    alignas(64) double buf1[NC][WMAX][B], buf2[NC][WMAX][B];
    double (*a)[WMAX][B] = buf1;
    double (*z)[WMAX][B] = buf2;
    const bool lnP = d.log_std > 0.0;
    for (int b = 0; b < B; ++b) {
        a[0][0][b] = d.ignore_h ? 0.0 : (T[b] - d.in_mean[0]) / d.in_std[0];
        a[0][1][b] = lnP ? (std::log(P[b]) - d.log_mean) / d.log_std : (P[b] - d.in_mean[1]) / d.in_std[1];
        if constexpr (D > 0) {
            const double dp = lnP ? 1.0 / (d.log_std * P[b]) : 1.0 / d.in_std[1];
            a[1][0][b] = 0.0;               a[1][1][b] = dp;
            a[2][0][b] = 1.0 / d.in_std[0]; a[2][1][b] = 0.0;
            if constexpr (D == 2) {
                a[3][0][b] = 0.0;               a[3][1][b] = lnP ? -dp / P[b] : 0.0;
                a[4][0][b] = a[4][1][b] = a[5][0][b] = a[5][1][b] = 0.0;
            }
        }
    }
    int nin = 2;
    for (size_t l = 0; l < d.layers.size(); ++l) {
        const FastLayer& L = d.layers[l];
        const bool last = l + 1 == d.layers.size();
        for (int r = 0; r < L.rows; ++r) {
            alignas(64) double s[NC][B], t[B];
            for (int b = 0; b < B; ++b) { s[0][b] = L.biases[r]; for (int k = 1; k < NC; ++k) s[k][b] = 0.0; }
            const double* w = &L.weights[(size_t)r * nin];
            for (int c = 0; c < nin; ++c)
                for (int k = 0; k < NC; ++k)
                    #pragma omp simd
                    for (int b = 0; b < B; ++b) s[k][b] += w[c] * a[k][c][b];
            if (last) {
                for (int k = 0; k < NC; ++k) for (int b = 0; b < B; ++b) z[k][r][b] = s[k][b];
                continue;
            }
            #pragma omp simd
            for (int b = 0; b < B; ++b) t[b] = std::tanh(s[0][b]);
            #pragma omp simd
            for (int b = 0; b < B; ++b) {
                z[0][r][b] = t[b];
                if constexpr (D > 0) {
                    const double f1 = 1.0 - t[b] * t[b], f2 = -2.0 * t[b] * f1;
                    z[1][r][b] = f1 * s[1][b];
                    z[2][r][b] = f1 * s[2][b];
                    if constexpr (D == 2) {
                        z[3][r][b] = f1 * s[3][b] + f2 * (s[1][b] * s[1][b]);
                        z[4][r][b] = f1 * s[4][b] + f2 * (s[2][b] * s[2][b]);
                        z[5][r][b] = f1 * s[5][b] + f2 * (s[1][b] * s[2][b]);
                    }
                }
            }
        }
        std::swap(a, z);
        nin = L.rows;
    }
    for (int b = 0; b < B; ++b) {
        out[0][b] = a[0][0][b] * d.out_std[0] + d.out_mean[0];
        for (int k = 1; k < NC; ++k) out[k][b] = a[k][0][b] * d.out_std[0];
    }
}

// Applique à chaque point i le réseau reg[i] (de -3 à 5), 8 points à la fois ; les autres points ne sont pas touchés
template <int L, class S>
static void by_net(const std::map<int, RegionData>& m, int n, const int* reg, const double* p, const double* x, S store) {
    std::vector<int> ids[9];
    for (int i = 0; i < n; ++i)
        if (reg[i] >= -3 && reg[i] <= 5) ids[reg[i] + 3].push_back(i);
    for (int k = 0; k < 9; ++k) {
        const std::vector<int>& v = ids[k];
        if (v.empty() || !m.count(k - 3)) continue;
        const RegionData& d = m.at(k - 3);
        if (d.max_width > WMAX) throw std::runtime_error("[FastInference] Layer too wide for batch");
        const int nb = ((int)v.size() + B - 1) / B;
#ifdef NNPWS_USE_OPENMP
        #pragma omp parallel for schedule(static) if (nb > 1)
#endif
        for (int j = 0; j < nb; ++j) {
            const int i0 = j * B, cnt = std::min(B, (int)v.size() - i0);
            alignas(64) double pb[B], tb[B], o[6][B] = {};
            for (int b = 0; b < B; ++b) { const int i = v[i0 + std::min(b, cnt - 1)]; pb[b] = p[i]; tb[b] = x[i]; }
            forward<L>(d, pb, tb, o);
            for (int b = 0; b < cnt; ++b) store(v[i0 + b], o, b);
        }
    }
}

template <class R>
void FastInference::batch(int n, const double* p, const double* T, R* out, bool e) const {
    constexpr bool D = std::is_same<R, FastResult>::value;
    std::vector<int> reg(n);
#ifdef NNPWS_USE_OPENMP
    #pragma omp parallel for schedule(static) if (n > B)
#endif
    for (int i = 0; i < n; ++i) {
        const int r = Regions_Boundaries::determine_region(T[i], p[i]);
        const int s = r == 3 && regions_map_.count(-3) && Regions_Boundaries::is_region3_vapor(T[i], p[i]) ? -3 : r;
        reg[i] = r >= 1 && domain.contains(T[i], p[i]) && regions_map_.count(s) ? s : 9;
        if (reg[i] != 9) continue;
        if constexpr (D) out[i] = FastResult{NAN, NAN, NAN, NAN, NAN, NAN};
        else out[i] = NAN;
    }
    by_net<D ? 2 : 0>(regions_map_, n, reg.data(), p, T, [&](int i, auto& o, int b) {
        if constexpr (D) out[i] = FastResult{o[0][b], o[1][b], o[2][b], o[3][b], o[4][b], o[5][b]};
        else out[i] = e ? std::exp(o[0][b]) : o[0][b];
    });
}

void FastInference::compute(int n, const double* p, const double* T, FastResult* out) const { batch(n, p, T, out, false); }
void FastInference::compute(int n, const double* p, const double* T, double* G, bool e) const { batch(n, p, T, G, e); }

// Région IF97 de (P, h), comme _Bound_Ph d'iapws ; les enthalpies des frontières viennent du modèle PT
template <class H>
static int ph_region(double p, double h, const H& h_pt) {
    const double Ts = p < Regions_Boundaries::Pc ? Regions_Boundaries::saturation_temperature(p) : 0.0;
    if (p <= Regions_Boundaries::Ps_623) {
        if (h <= h_pt(1, Ts)) return 1;
        if (h < h_pt(2, Ts)) return 4;
    } else {
        if (h <= h_pt(1, 623.15)) return 1;
        if (h < h_pt(2, Regions_Boundaries::boundary_2_3_temperature(p)))
            return (Ts > 0.0 && h > h_pt(3, Ts - 1e-6) && h < h_pt(3, Ts + 1e-6)) ? 4 : 3;
    }
    return h <= h_pt(2, 1073.15) ? 2 : 5;
}

// T ramené dans la région r choisie en (P, h), pour que le calcul en (P, T) qui suit reste dans cette région
static double bound(int r, bool vapor, double p, double T) {
    const double e = 1e-6, Ts = p < Regions_Boundaries::Pc ? Regions_Boundaries::saturation_temperature(p) : 0.0;
    const bool low = p <= Regions_Boundaries::Ps_623;
    switch (r) {
        case 1: return std::min(T, (low ? Ts : 623.15) - e);
        case 2: return std::clamp(T, (low ? Ts : Regions_Boundaries::boundary_2_3_temperature(p)) + e, 1073.15);
        case 3: {
            double lo = 623.15 + e, hi = Regions_Boundaries::boundary_2_3_temperature(p) - e;
            if (Ts > 623.15) { if (vapor) lo = Ts + e; else hi = Ts - e; }
            return std::clamp(T, lo, hi);
        }
        case 5: return std::max(T, 1073.15 + e);
        default: return T;
    }
}

// Région 3 : côté vapeur si h dépasse l'enthalpie du liquide saturé
static bool vapor_side(int r, double p, double h, const FastInference& pt) {
    if (r != 3 || p >= Regions_Boundaries::Pc || p <= Regions_Boundaries::Ps_623) return false;
    const double T = Regions_Boundaries::saturation_temperature(p) - 1e-6;
    const FastResult g = pt.compute(3, p, T);
    return h > g.G - T * g.dG_dT;
}

// T du réseau (P, h) borné à sa région, puis, si newton_ le demande, corrigé d'un pas de Newton sur h(P, T) du modèle PT
double FastInference::refine(int r, double p, double h, double T, const FastInference& pt) const {
    if (r < 1 || r == 4 || r > 5) return T;
    const bool v = vapor_side(r, p, h, pt);
    T = bound(r, v, p, T);
    if (!(newton_ >> r & 1)) return T;
    const FastResult g = pt.scalar<true>(r, p, T);
    return bound(r, v, p, T + (h - (g.G - T * g.dG_dT)) / (-T * g.d2G_dT2));
}

double FastInference::compute_val(double p_real, double h_real, const FastInference& pt) const {
    auto h_pt = [&](int r, double T) { const FastResult g = pt.scalar<false>(r, p_real, T); return g.G - T * g.dG_dT; };
    const int region = regions_map_.count(0) ? 0 : ph_region(p_real, h_real, h_pt);
    auto it = regions_map_.find(region);
    if (it == regions_map_.end() || !it->second.is_valid) {
        throw std::runtime_error("[FastInference] PH model not loaded (region 0)");
    }
    const RegionData& data = it->second;

    // network inputs: [H, P]
    const double xH = data.ignore_h ? 0.0 : (h_real - data.in_mean[0]) / data.in_std[0];
    const double xP = data.log_std > 0.0 ? (std::log(p_real) - data.log_mean) / data.log_std : (p_real - data.in_mean[1]) / data.in_std[1];

    std::vector<double> buf(data.max_width);
    std::vector<double> next_buf(data.max_width);

    buf[0] = xH;
    buf[1] = xP;

    int n_curr = 2;

    for (size_t l_idx = 0; l_idx < data.layers.size(); ++l_idx) {
        const FastLayer& layer = data.layers[l_idx];
        const bool is_last = (l_idx == data.layers.size() - 1);
        const int n_next = layer.rows;

// #ifdef NNPWS_USE_OPENMP
//         #pragma omp parallel for schedule(static)
// #endif
        for (int r = 0; r < n_next; ++r) {
            double sum = layer.biases[r];
            for (int c = 0; c < n_curr; ++c) {
                sum += layer.weights[r * n_curr + c] * buf[c];
            }
            next_buf[r] = is_last ? sum : std::tanh(sum);
        }

// #ifdef NNPWS_USE_OPENMP
//         #pragma omp parallel for schedule(static)
// #endif
        for (int i = 0; i < n_next; ++i) buf[i] = next_buf[i];

        n_curr = n_next;
    }

    // output denorm
    return refine(region, p_real, h_real, buf[0] * data.out_std[0] + data.out_mean[0], pt);
}

// T(P, h) de n points : les 3 enthalpies de frontière puis le réseau (P, h), en lot ; NaN hors des régions chargées
void FastInference::compute_val(int n, const double* p, const double* h, const FastInference& pt, double* T) const {
    std::vector<double> Tb(3 * (size_t)n), hb(3 * (size_t)n);
    std::vector<int> reg(n), r1(n, 1), r2(n, 2);
    for (int i = 0; i < n; ++i) {
        const bool low = p[i] <= Regions_Boundaries::Ps_623;
        const double Ts = p[i] < Regions_Boundaries::Pc ? Regions_Boundaries::saturation_temperature(p[i]) : 0.0;
        Tb[i] = low ? Ts : 623.15;
        Tb[n + i] = low ? Ts : Regions_Boundaries::boundary_2_3_temperature(p[i]);
        Tb[2 * n + i] = 1073.15;
    }
    for (int s = 0; s < 3; ++s) {
        const double* Ts = Tb.data() + (size_t)s * n;
        double* hs = hb.data() + (size_t)s * n;
        by_net<1>(pt.regions_map_, n, s ? r2.data() : r1.data(), p, Ts, [&](int i, auto& o, int b) { hs[i] = o[0][b] - Ts[i] * o[2][b]; });
    }
#ifdef NNPWS_USE_OPENMP
    #pragma omp parallel for schedule(static) if (n > B)
#endif
    for (int i = 0; i < n; ++i) {
        auto h_pt = [&](int r, double t) {
            if (r < 3) return hb[(r == 1 ? 0 : t == 1073.15 ? 2 : 1) * (size_t)n + i];
            const FastResult g = pt.scalar<false>(r, p[i], t);
            return g.G - t * g.dG_dT;
        };
        reg[i] = regions_map_.count(0) ? 0 : ph_region(p[i], h[i], h_pt);
        T[i] = NAN;
    }
    by_net<0>(regions_map_, n, reg.data(), p, h, [&](int i, auto& o, int b) { T[i] = o[0][b]; });

    std::vector<char> vap(n);
    std::vector<int> rn(n, 9);
#ifdef NNPWS_USE_OPENMP
    #pragma omp parallel for schedule(static) if (n > B)
#endif
    for (int i = 0; i < n; ++i) {
        const int r = reg[i];
        if (r < 1 || r == 4 || r > 5 || std::isnan(T[i])) continue;
        vap[i] = vapor_side(r, p[i], h[i], pt);
        T[i] = bound(r, vap[i], p[i], T[i]);
        rn[i] = !(newton_ >> r & 1) ? 9 : r == 3 && vap[i] && pt.regions_map_.count(-3) ? -3 : r;
    }
    if (newton_)
        by_net<2>(pt.regions_map_, n, rn.data(), p, T, [&](int i, auto& o, int b) {
            T[i] = bound(reg[i], vap[i], p[i], T[i] + (h[i] - (o[0][b] - T[i] * o[2][b])) / (-T[i] * o[4][b]));
        });
    for (int i = 0; i < n; ++i) T[i] = pt.domain.clamp(T[i], pt.domain.T_min, pt.domain.T_max);
}

double RhoEInference::Curve::operator()(double x) const {
    const double z = (2.0 * x - d0 - d1) / (d1 - d0);
    double b1 = 0.0, b2 = 0.0;
    for (size_t i = c.size() - 1; i > 0; --i) { const double t = c[i] + 2.0 * z * b1 - b2; b2 = b1; b1 = t; }
    return c[0] + z * b1 - b2;
}

double RhoEInference::Knots::operator()(double r) const {
    r = std::clamp(r, rho.front(), rho.back());
    const size_t i = std::clamp<size_t>(std::lower_bound(rho.begin(), rho.end(), r) - rho.begin(), 1, rho.size() - 1);
    return e[i - 1] + (r - rho[i - 1]) * (e[i] - e[i - 1]) / (rho[i] - rho[i - 1]);
}

double RhoEInference::Net::operator()(double x0, double x1) const {
    std::vector<double> x{x0, x1}, y;
    for (size_t l = 0; l < layers.size(); ++l) {
        const FastLayer& L = layers[l];
        y.assign(L.rows, 0.0);
        for (int r = 0; r < L.rows; ++r) {
            double s = L.biases[r];
            for (int c = 0; c < L.cols; ++c) s += L.weights[r * L.cols + c] * x[c];
            y[r] = l + 1 < layers.size() ? std::tanh(s) : s;
        }
        x.swap(y);
    }
    return x[0];
}

void RhoEInference::load(const std::string& json_path) {
    std::ifstream f(json_path);
    if (!f) throw std::runtime_error("[RhoEInference] Cannot open JSON: " + json_path);
    json root;
    f >> root;

    auto curve = [](const json& j) { return Curve{j.at("domain")[0], j.at("domain")[1], j.at("coefficients").get<std::vector<double>>()}; };
    auto knots = [](const json& j) { Knots k; for (const auto& p : j) { k.rho.push_back(p[0]); k.e.push_back(p[1]); } return k; };

    public_ = root.contains("boundary_knots");
    if (public_) {
        const json& k = root.at("boundary_knots");
        saturation_ = knots(k.at("saturation")); liquid_k_ = knots(k.at("liquid")); dense_ = knots(k.at("dense")); hot_k_ = knots(k.at("hot"));
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) tie_[i][j] = k.at("first_tie_line")[i][j];
    } else {
        const json& b = root.at("boundaries");
        liquid_ = curve(b.at("liquid")); vapor_ = curve(b.at("vapor")); hot_ = curve(b.at("hot"));
    }
    const json& la = root.at("liquid_anchors");
    const json& ma = root.at("mixture_anchors");
    rho0_ = curve(la[0][0]); t0_ = curve(la[0][1]); p0_ = curve(la[0][2]); rho1_ = curve(la[1][0]); t1_ = curve(la[1][1]);
    a_ = curve(ma[0]); b_ = curve(ma[1]); tsat_ = curve(ma[2]);
    anchor_p_ = root.at("meta").value("liquid_anchor_pressure_MPa", 20.0);
    log_p_max_ = root.at("meta").value("mixture_log_p_max", std::log(16.8));

    regions_.clear();
    for (const auto& item : root.at("models").items()) {
        const json& m = item.value();
        Region& R = regions_[std::stoi(item.key())];
        for (int i = 0; i < 2; ++i) {
            R.in_mean[i] = m.at("input_norm").at("mean")[i];   R.in_std[i] = m.at("input_norm").at("std")[i];
            R.out_mean[i] = m.at("output_norm").at("mean")[i]; R.out_std[i] = m.at("output_norm").at("std")[i];
            for (const auto& L : m.at("networks")[i].at("layers"))
                if (L.at("type") == "Linear")
                    R.net[i].layers.push_back({L.at("out"), L.at("in"), L.at("W").get<std::vector<double>>(), L.at("b").get<std::vector<double>>()});
        }
    }
}

int RhoEInference::region(double rho, double e) const {
    if (public_) {
        const double bottom = tie_[0][1] + (1.0 / rho - tie_[0][0]) * (tie_[1][1] - tie_[0][1]) / (tie_[1][0] - tie_[0][0]);
        if (rho >= saturation_.rho.front() && rho <= saturation_.rho.back() && e >= bottom - 1e-8 && e <= saturation_(rho)) return 4;
        if (rho >= liquid_k_.rho.front() && e <= liquid_k_(rho)) return 1;
        if (rho >= dense_.rho.front() && (rho > dense_.rho.back() || e <= dense_(rho))) return 3;
        return e > hot_k_(rho) ? 5 : 2;
    }
    const double lr = std::log(rho);
    if (rho > liquid_.d1 || (rho >= liquid_.d0 && e >= liquid_(std::clamp(rho, liquid_.d0, liquid_.d1)))) return 1;
    if (lr < vapor_.d0 || (lr <= vapor_.d1 && e >= vapor_(std::clamp(lr, vapor_.d0, vapor_.d1))))
        return e > hot_(std::clamp(rho, hot_.d0, hot_.d1)) ? 5 : 2;
    return 4;
}

std::pair<double, double> RhoEInference::compute(double rho, double e) const {
    const int r = region(rho, e);
    const auto it = regions_.find(r);
    if (it == regions_.end()) throw std::runtime_error("[RhoEInference] Region not loaded: " + std::to_string(r));

    double x0 = rho, x1 = e, guess_p = rho, guess_t = 1.0;
    if (r == 1) {
        const double z = (rho - rho0_(e)) / (rho1_(e) - rho0_(e));
        x0 = z;
        guess_p = p0_(e) + z * (anchor_p_ - p0_(e));
        guess_t = t0_(e) + z * (t1_(e) - t0_(e));
    } else if (r == 4) {
        double lo = std::log(0.095), hi = log_p_max_;
        for (int i = 0; i < 32; ++i) {
            const double p = (lo + hi) / 2;
            (std::exp(a_(p)) / rho + b_(p) < e ? lo : hi) = p;
        }
        x0 = std::log(rho);
        x1 = (lo + hi) / 2;
        guess_p = std::exp(x1);
        guess_t = tsat_(x1);
    }
    const Region& R = it->second;
    const double n0 = (x0 - R.in_mean[0]) / R.in_std[0], n1 = (x1 - R.in_mean[1]) / R.in_std[1];
    return {(R.net[0](n0, n1) * R.out_std[0] + R.out_mean[0]) * guess_p,
            (R.net[1](n0, n1) * R.out_std[1] + R.out_mean[1]) * guess_t};
}
