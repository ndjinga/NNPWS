#include "FastInferenceCuda.cuh"
#include "RegionsCuda.cuh"
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <fstream>
#include <stdexcept>

#include "json.hpp"
using json = nlohmann::json;

namespace gpu {

static void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("[FastInferenceCuda] ") + cudaGetErrorString(e));
}

static std::vector<double> j2vec(const json& a) {
    std::vector<double> v;
    v.reserve(a.size());
    for (const auto& x : a) v.push_back(x.get<double>());
    return v;
}

static void load_region_into(RegionData& data, std::vector<double>& params, const json& m, const std::string& label) {
    const std::vector<double> in_mean = j2vec(m.at("input_norm").at("mean"));
    const std::vector<double> in_std  = j2vec(m.at("input_norm").at("std"));
    if (in_mean.size() != 2 || in_std.size() != 2) {
        throw std::runtime_error("[FastInferenceCuda] Bad input_norm size for " + label);
    }
    for (int i = 0; i < 2; ++i) {
        data.in_mean[i] = in_mean[i];
        data.in_std[i]  = in_std[i];
    }
    data.out_mean = m.at("output_norm").at("mean")[0].get<double>();
    data.out_std  = m.at("output_norm").at("std")[0].get<double>();

    if (m.contains("preprocessing")) {
        data.log_mean = m.at("preprocessing").at("mean").get<double>();
        data.log_std  = m.at("preprocessing").at("std").get<double>();
    }
    if (m.contains("input_transform")) {   // PH : ln P (région 2), h ignoré (région 4)
        const json& t = m.at("input_transform");
        if (t.value("log_pressure", false)) { data.log_mean = t.at("log_mean").get<double>(); data.log_std = t.at("log_std").get<double>(); }
        data.ignore_h = t.value("ignore_enthalpy", false);
    }

    data.n_layers = 0;
    for (const auto& L : m.at("layers")) {
        if (L.at("type").get<std::string>() != "Linear") continue;
        if (data.n_layers == MAX_LAYERS) throw std::runtime_error("[FastInferenceCuda] Too many layers for " + label);

        FastLayer& fl = data.layers[data.n_layers++];
        fl.rows = L.at("out").get<int>();
        fl.cols = L.at("in").get<int>();
        const std::vector<double> W = j2vec(L.at("W"));
        const std::vector<double> b = j2vec(L.at("b"));

        if (static_cast<int>(W.size()) != fl.rows * fl.cols) throw std::runtime_error("[FastInferenceCuda] Bad W size for " + label);
        if (static_cast<int>(b.size()) != fl.rows) throw std::runtime_error("[FastInferenceCuda] Bad b size for " + label);
        if (fl.rows > MAX_WIDTH) throw std::runtime_error("[FastInferenceCuda] Layer too wide for " + label);

        fl.weights = static_cast<int>(params.size());
        for (int c = 0; c < fl.cols; ++c)
            for (int r = 0; r < fl.rows; ++r) params.push_back(W[r * fl.cols + c]);
        fl.biases = static_cast<int>(params.size());
        params.insert(params.end(), b.begin(), b.end());
    }

    if (data.n_layers == 0) {
        throw std::runtime_error("[FastInferenceCuda] No Linear layers found for " + label);
    }
}

void FastInference::load_from_json_file(const std::string& json_path, const std::vector<int>& regions_to_load) {
    std::ifstream f(json_path);
    if (!f) throw std::runtime_error("[FastInferenceCuda] Cannot open JSON: " + json_path);

    json root;
    f >> root;

    const json& models = root.at("models");
    model_ = ModelData{};
    params_.clear();

    const json meta = root.value("meta", json::object());
    Domain& domain = model_.domain;
    if (meta.contains("domain_T_K")) { domain.T_min = meta.at("domain_T_K")[0]; domain.T_max = meta.at("domain_T_K")[1]; }
    if (meta.contains("domain_P_MPa")) { domain.P_min = meta.at("domain_P_MPa")[0]; domain.P_max = meta.at("domain_P_MPa")[1]; }
    domain.P5_max = meta.value("max_region_5_pressure_MPa", INFINITY);
    domain.tol = meta.value("max_error_percent", 0.0) / 100.0;

    for (int r : regions_to_load) {
        const std::string rid = std::to_string(r);
        if (r < 1 || r > 5 || !models.contains(rid)) continue;
        const json& m = models.at(rid);
        const bool split = m.contains("split");
        if (model_.n_nets + (split ? 2 : 1) > MAX_NETS) throw std::runtime_error("[FastInferenceCuda] Too many networks in: " + json_path);

        model_.net_of_region[r] = model_.n_nets;
        load_region_into(model_.nets[model_.n_nets++], params_, split ? m.at("liquid") : m, "region " + rid);
        if (split) {
            model_.net_of_region[6] = model_.n_nets;
            load_region_into(model_.nets[model_.n_nets++], params_, m.at("vapor"), "region " + rid + " vapor");
        }
    }

    if (model_.n_nets == 0) {
        throw std::runtime_error("[FastInferenceCuda] No regions loaded from: " + json_path);
    }

    upload_model();
}

void FastInference::load_secondary_from_json_file(const std::string& json_path) {
    std::ifstream f(json_path);
    if (!f) throw std::runtime_error("[FastInferenceCuda] Cannot open PH JSON: " + json_path);

    json root;
    f >> root;

    const json& models = root.at("models");
    newton_ = 0;
    for (int r : root.value("newton", std::vector<int>{})) newton_ |= 1 << r;
    if (!models.contains("0")) { load_from_json_file(json_path, {1,2,3,4,5}); return; }   // PH par régions

    model_ = ModelData{};
    params_.clear();

    model_.net_of_region[0] = model_.n_nets;
    load_region_into(model_.nets[model_.n_nets++], params_, models.at("0"), "PH model (0)");

    upload_model();
}

void FastInference::upload_model() {
    cudaFree(d_params_); d_params_ = nullptr;
    cudaFree(d_params_f_); d_params_f_ = nullptr;
    cudaFree(d_model_); d_model_ = nullptr;
    check(cudaMalloc(&d_params_, params_.size() * sizeof(double)));
    check(cudaMemcpy(d_params_, params_.data(), params_.size() * sizeof(double), cudaMemcpyHostToDevice));
    if (precision_ == Precision::Mixed) {
        const std::vector<float> params_f(params_.begin(), params_.end());
        check(cudaMalloc(&d_params_f_, params_f.size() * sizeof(float)));
        check(cudaMemcpy(d_params_f_, params_f.data(), params_f.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    check(cudaMalloc(&d_model_, sizeof(ModelData)));
    check(cudaMemcpy(d_model_, &model_, sizeof(ModelData), cudaMemcpyHostToDevice));
}

FastInference::~FastInference() {
    ws_.release();
    cudaFree(d_params_);
    cudaFree(d_params_f_);
    cudaFree(d_model_);
}

constexpr int NP = 4;

template <typename H, int L>
__global__ static void compute_kernel(const ModelData* model, int net, const H* params_h, const double* params, int n, const int* index, const double* p, const double* T, FastResult* out) {
    __shared__ H buf_val[NP][MAX_WIDTH], buf_dp[NP][MAX_WIDTH], buf_dt[NP][MAX_WIDTH];
    __shared__ H buf_d2p[NP][MAX_WIDTH], buf_d2t[NP][MAX_WIDTH], buf_d2pt[NP][MAX_WIDTH];

    const RegionData& data = model->nets[net];
    const int r = threadIdx.x;
    const int first = blockIdx.x * NP;

    if (r < NP) {
        const int j = r;
        const int i = index[first + j < n ? first + j : n - 1];
        const double p_real = p[i], T_real = T[i];

        // Inputs order: [T, P]
        const double xT = data.ignore_h ? 0.0 : (T_real - data.in_mean[0]) / data.in_std[0];
        const bool lnP = data.log_std > 0.0;
        const double xP = lnP ? (log(p_real) - data.log_mean) / data.log_std : (p_real - data.in_mean[1]) / data.in_std[1];

        // neuron 0 = T_norm
        buf_val[j][0] = xT;
        buf_dp[j][0]  = 0.0;
        buf_dt[j][0]  = 1.0 / data.in_std[0];
        buf_d2p[j][0] = 0.0; buf_d2t[j][0] = 0.0; buf_d2pt[j][0] = 0.0;

        // neuron 1 = P_norm
        buf_val[j][1] = xP;
        buf_dp[j][1]  = lnP ? 1.0 / (data.log_std * p_real) : 1.0 / data.in_std[1];
        buf_dt[j][1]  = 0.0;
        buf_d2p[j][1] = lnP ? -buf_dp[j][1] / p_real : 0.0; buf_d2t[j][1] = 0.0; buf_d2pt[j][1] = 0.0;
    }
    __syncthreads();

    int n_curr = 2;
    const int last = data.n_layers - 1;

    for (int l_idx = 0; l_idx < last; ++l_idx) {
        const FastLayer& layer = data.layers[l_idx];
        const int n_next = layer.rows;
        const H* weights = params_h + layer.weights;
        const H* biases  = params_h + layer.biases;

        H sum_val[NP], sum_dp[NP], sum_dt[NP], sum_d2p[NP], sum_d2t[NP], sum_d2pt[NP];
        if (r < n_next) {
            for (int j = 0; j < NP; ++j) {
                sum_val[j] = biases[r];
                sum_dp[j] = 0.0; sum_dt[j] = 0.0;
                sum_d2p[j] = 0.0; sum_d2t[j] = 0.0; sum_d2pt[j] = 0.0;
            }

            for (int c = 0; c < n_curr; ++c) {
                const H w = weights[c * n_next + r];
                for (int j = 0; j < NP; ++j) {
                    sum_val[j]  += w * buf_val[j][c];
                    if (L == 0) continue;
                    sum_dt[j]   += w * buf_dt[j][c];
                    if (L == 1) continue;
                    sum_dp[j]   += w * buf_dp[j][c];
                    sum_d2p[j]  += w * buf_d2p[j][c];
                    sum_d2t[j]  += w * buf_d2t[j][c];
                    sum_d2pt[j] += w * buf_d2pt[j][c];
                }
            }
        }
        __syncthreads();

        if (r < n_next) {
            for (int j = 0; j < NP; ++j) {
                const H t = tanh(sum_val[j]);
                const H f1 = H(1) - t * t;          // f'(z) = 1 - tanh^2(z)
                const H f2 = H(-2) * t * f1;        // f''(z) = -2 * tanh(z) * (1 - tanh^2(z))

                buf_val[j][r] = t;
                if (L == 0) continue;
                buf_dt[j][r]  = f1 * sum_dt[j];
                if (L == 1) continue;
                buf_dp[j][r]  = f1 * sum_dp[j];

                buf_d2p[j][r]  = f1 * sum_d2p[j]  + f2 * (sum_dp[j] * sum_dp[j]);
                buf_d2t[j][r]  = f1 * sum_d2t[j]  + f2 * (sum_dt[j] * sum_dt[j]);
                buf_d2pt[j][r] = f1 * sum_d2pt[j] + f2 * (sum_dp[j] * sum_dt[j]);
            }
        }
        __syncthreads();

        n_curr = n_next;
    }

    if (r < NP && first + r < n) {
        const int j = r;
        const FastLayer& layer = data.layers[last];
        const double* weights = params + layer.weights;
        const double* biases  = params + layer.biases;

        double sum_val = biases[0];
        double sum_dp = 0.0, sum_dt = 0.0;
        double sum_d2p = 0.0, sum_d2t = 0.0, sum_d2pt = 0.0;

        for (int c = 0; c < n_curr; ++c) {
            const double w = weights[c * layer.rows];
            sum_val  += w * buf_val[j][c];
            if (L == 0) continue;
            sum_dt   += w * buf_dt[j][c];
            if (L == 1) continue;
            sum_dp   += w * buf_dp[j][c];
            sum_d2p  += w * buf_d2p[j][c];
            sum_d2t  += w * buf_d2t[j][c];
            sum_d2pt += w * buf_d2pt[j][c];
        }

        const double out_std  = data.out_std;
        const double out_mean = data.out_mean;

        FastResult res{};
        res.G        = sum_val * out_std + out_mean;
        res.dG_dP    = sum_dp  * out_std;
        res.dG_dT    = sum_dt  * out_std;
        res.d2G_dP2  = sum_d2p * out_std;
        res.d2G_dT2  = sum_d2t * out_std;
        res.d2G_dPdT = sum_d2pt* out_std;
        out[index[first + j]] = res;
    }
}

__global__ static void net_kernel(const ModelData* model, int n, const double* p, const double* T, int* net_of_point, int* index, FastResult* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int r = Regions_Boundaries::determine_region(T[i], p[i]);
    if (r == 3 && model->net_of_region[6] >= 0 && Regions_Boundaries::is_region3_vapor(T[i], p[i])) r = 6;
    const int net = r >= 1 && model->domain.contains(T[i], p[i]) ? model->net_of_region[r] : -1;
    if (net < 0) out[i] = FastResult{NAN, NAN, NAN, NAN, NAN, NAN};
    net_of_point[i] = net >= 0 ? net : MAX_NETS;
    index[i] = i;
}

__global__ static void start_kernel(int n, const int* net_sorted, int* start) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n && (k == 0 || net_sorted[k] != net_sorted[k - 1])) start[net_sorted[k]] = k;
}

void FastInference::ThreadData::ensure(int n) {
    if (cap >= n) return;
    release();
    check(cudaMalloc(&p, n * sizeof(double)));
    check(cudaMalloc(&T, n * sizeof(double)));
    check(cudaMalloc(&h, n * sizeof(double)));
    check(cudaMalloc(&out, n * sizeof(FastResult)));
    check(cudaMalloc(&net, n * sizeof(int)));
    check(cudaMalloc(&net_sorted, n * sizeof(int)));
    check(cudaMalloc(&index, n * sizeof(int)));
    check(cudaMalloc(&index_sorted, n * sizeof(int)));
    check(cudaMalloc(&start, (MAX_NETS + 1) * sizeof(int)));
    check(cub::DeviceRadixSort::SortPairs(nullptr, sort_tmp_bytes, net, net_sorted, index, index_sorted, n));
    check(cudaMalloc(&sort_tmp, sort_tmp_bytes));
    cap = n;
}

void FastInference::ThreadData::release() {
    cudaFree(p); cudaFree(T); cudaFree(h); cudaFree(out);
    cudaFree(net); cudaFree(net_sorted); cudaFree(index); cudaFree(index_sorted);
    cudaFree(start); cudaFree(sort_tmp);
    cudaFree(Tb); cudaFree(hb); cudaFree(reg);
    *this = ThreadData{};
}

void FastInference::run(int n, const double* p, const double* T, bool derivatives) const {
    ws_.ensure(n);

    check(cudaMemcpy(ws_.p, p, n * sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemcpy(ws_.T, T, n * sizeof(double), cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks_n = (n + threads - 1) / threads;
    net_kernel<<<blocks_n, threads>>>(d_model_, n, ws_.p, ws_.T, ws_.net, ws_.index, ws_.out);
    check(cudaGetLastError());
    launch(ws_, n, ws_.T, precision_ == Precision::Mixed, derivatives);
}

// Calcule chaque point avec son réseau (ws_.net), les points étant triés par réseau ; x : T, ou h pour le modèle (P, h)
void FastInference::launch(ThreadData& ws, int n, const double* x, bool mixed, bool derivatives, int double_nets) const {
    const int blocks_n = (n + 255) / 256;
    static_assert(MAX_NETS < 16, "les numéros de réseau (0 à MAX_NETS) doivent tenir sur 4 bits");
    size_t sort_bytes = ws.sort_tmp_bytes;
    check(cub::DeviceRadixSort::SortPairs(ws.sort_tmp, sort_bytes, ws.net, ws.net_sorted, ws.index, ws.index_sorted, n, 0, 4));

    check(cudaMemset(ws.start, 0xFF, (MAX_NETS + 1) * sizeof(int)));
    start_kernel<<<blocks_n, 256>>>(n, ws.net_sorted, ws.start);
    check(cudaGetLastError());
    int start[MAX_NETS + 1];
    check(cudaMemcpy(start, ws.start, sizeof(start), cudaMemcpyDeviceToHost));

    for (int net = 0; net < model_.n_nets; ++net) {
        if (start[net] < 0) continue;
        int end = n;
        for (int k = net + 1; k <= MAX_NETS; ++k)
            if (start[k] >= 0) { end = start[k]; break; }
        const int m = end - start[net];
        const int* index = ws.index_sorted + start[net];

        const int blocks = (m + NP - 1) / NP;
        const bool mix = mixed && !(double_nets >> net & 1);
        if (mix && derivatives)
            compute_kernel<float, 2><<<blocks, MAX_WIDTH>>>(d_model_, net, d_params_f_, d_params_, m, index, ws.p, x, ws.out);
        else if (mix)
            compute_kernel<float, 0><<<blocks, MAX_WIDTH>>>(d_model_, net, d_params_f_, d_params_, m, index, ws.p, x, ws.out);
        else if (derivatives)
            compute_kernel<double, 2><<<blocks, MAX_WIDTH>>>(d_model_, net, d_params_, d_params_, m, index, ws.p, x, ws.out);
        else
            compute_kernel<double, 0><<<blocks, MAX_WIDTH>>>(d_model_, net, d_params_, d_params_, m, index, ws.p, x, ws.out);
        check(cudaGetLastError());
    }
}

// G de chaque point, ou exp(G) (μ, k), ou T ramené dans le domaine de pt (modèle (P, h))
__global__ static void g_kernel(int n, const FastResult* out, double* G, bool e, const ModelData* pt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double g = e ? exp(out[i].G) : out[i].G;
    G[i] = pt ? pt->domain.clamp(g, pt->domain.T_min, pt->domain.T_max) : g;
}

void FastInference::compute(int n, const double* p, const double* T, FastResult* out) const {
    if (n <= 0) return;
    run(n, p, T, true);
    check(cudaMemcpy(out, ws_.out, n * sizeof(FastResult), cudaMemcpyDeviceToHost));
}

void FastInference::compute(int n, const double* p, const double* T, double* G, bool e) const {
    if (n <= 0) return;
    run(n, p, T, false);
    g_kernel<<<(n + 255) / 256, 256>>>(n, ws_.out, ws_.h, e, nullptr);
    check(cudaGetLastError());
    check(cudaMemcpy(G, ws_.h, n * sizeof(double), cudaMemcpyDeviceToHost));
}

constexpr int N_BOUND = 5;

__global__ static void boundary_kernel(int n, const double* p, double* Tb, int* index, int* key) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const double P = p[i];
    const double Ts = P < Regions_Boundaries::Pc ? Regions_Boundaries::saturation_temperature(P) : 0.0;
    const bool low = P <= Regions_Boundaries::Ps_623;
    Tb[0 * n + i] = low ? Ts : 623.15;
    Tb[1 * n + i] = low ? Ts : Regions_Boundaries::boundary_2_3_temperature(P);
    Tb[2 * n + i] = 1073.15;
    Tb[3 * n + i] = Ts - 1e-6;
    Tb[4 * n + i] = Ts + 1e-6;
    index[i] = i;
    key[i] = P > Regions_Boundaries::Ps_623 && P < Regions_Boundaries::Pc ? 0 : 1;   // 0 : les frontières 3 et 4 servent
}

// Région IF97 de (P, h), comme _Bound_Ph d'iapws ; les enthalpies des frontières viennent du modèle PT
__device__ static int ph_region(int i, int n, double p, double h, const double* Tb, const FastResult* hb) {
    auto h_pt = [&](int s) { const FastResult& g = hb[s * n + i]; return g.G - Tb[s * n + i] * g.dG_dT; };
    const double Ts = p < Regions_Boundaries::Pc ? Regions_Boundaries::saturation_temperature(p) : 0.0;
    if (p <= Regions_Boundaries::Ps_623) {
        if (h <= h_pt(0)) return 1;
        if (h < h_pt(1)) return 4;
    } else {
        if (h <= h_pt(0)) return 1;
        if (h < h_pt(1))
            return (Ts > 0.0 && h > h_pt(3) && h < h_pt(4)) ? 4 : 3;
    }
    return h <= h_pt(2) ? 2 : 5;
}

__global__ static void ph_net_kernel(const ModelData* model, int n, const double* p, const double* h, const double* Tb, const FastResult* hb, int* net_of_point, int* index, FastResult* out, int* reg) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = model->net_of_region[0] >= 0 ? 0 : ph_region(i, n, p[i], h[i], Tb, hb);
    const int net = model->net_of_region[r];
    if (net < 0) out[i].G = NAN;
    net_of_point[i] = net >= 0 ? net : MAX_NETS;
    index[i] = i;
    reg[i] = r;
}

// T ramené dans la région r choisie en (P, h), pour que le calcul en (P, T) qui suit reste dans cette région
__device__ static double bound(int r, bool vapor, double p, double T) {
    const double e = 1e-6, Ts = p < Regions_Boundaries::Pc ? Regions_Boundaries::saturation_temperature(p) : 0.0;
    const bool low = p <= Regions_Boundaries::Ps_623;
    double lo = -INFINITY, hi = INFINITY;
    if (r == 1) hi = (low ? Ts : 623.15) - e;
    else if (r == 2) { lo = (low ? Ts : Regions_Boundaries::boundary_2_3_temperature(p)) + e; hi = 1073.15; }
    else if (r == 3) {
        lo = 623.15 + e; hi = Regions_Boundaries::boundary_2_3_temperature(p) - e;
        if (Ts > 623.15) { if (vapor) lo = Ts + e; else hi = Ts - e; }
    }
    else if (r == 5) lo = 1073.15 + e;
    return T < lo ? lo : T > hi ? hi : T;
}

// Région 3 : côté vapeur si h dépasse l'enthalpie du liquide saturé (frontière 3 de ph_region)
__device__ static bool vapor_side(int r, int i, int n, double p, double h, const double* Tb, const FastResult* hb) {
    if (r != 3 || p >= Regions_Boundaries::Pc || p <= Regions_Boundaries::Ps_623) return false;
    const FastResult& g = hb[3 * n + i];
    return h > g.G - Tb[3 * n + i] * g.dG_dT;
}

// T du réseau (P, h) borné à sa région ; si Newton dans cette région (bit r de newton), réseau PT de la région, sinon T final
__global__ static void bound_kernel(const ModelData* pt, int n, const double* p, const double* h, const double* Tb, const FastResult* hb,
                                    const int* reg, const FastResult* out, double* T, int newton, int* net_of_point, int* index) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int r = reg[i];
    const bool ok = r >= 1 && r <= 5 && r != 4 && !isnan(out[i].G);
    const bool v = ok && vapor_side(r, i, n, p[i], h[i], Tb, hb);
    const double t = ok ? bound(r, v, p[i], out[i].G) : out[i].G;
    const bool nw = ok && (newton >> r & 1);
    T[i] = nw ? t : pt->domain.clamp(t, pt->domain.T_min, pt->domain.T_max);
    const int net = nw ? pt->net_of_region[r == 3 && v && pt->net_of_region[6] >= 0 ? 6 : r] : -1;
    net_of_point[i] = net >= 0 ? net : MAX_NETS;
    index[i] = i;
}

// Un pas de Newton sur h(P, T) = h, avec G et ses dérivées du modèle PT en T (dans out)
__global__ static void newton_kernel(const ModelData* pt, int n, const double* p, const double* h, const double* Tb, const FastResult* hb,
                                     const int* reg, const int* net_of_point, const FastResult* out, double* T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double t = T[i];
    if (net_of_point[i] < MAX_NETS) {
        const int r = reg[i];
        const FastResult& g = out[i];
        t = bound(r, vapor_side(r, i, n, p[i], h[i], Tb, hb), p[i], t + (h[i] - (g.G - t * g.dG_dT)) / (-t * g.d2G_dT2));
    }
    T[i] = pt->domain.clamp(t, pt->domain.T_min, pt->domain.T_max);
}

void FastInference::ThreadData::ensure_ph(int n) {
    if (cap_ph >= n) return;
    cudaFree(Tb); cudaFree(hb); cudaFree(reg);
    Tb = nullptr; hb = nullptr; reg = nullptr; cap_ph = 0;
    check(cudaMalloc(&Tb, (size_t)N_BOUND * n * sizeof(double)));
    check(cudaMalloc(&hb, (size_t)N_BOUND * n * sizeof(FastResult)));
    check(cudaMalloc(&reg, n * sizeof(int)));
    cap_ph = n;
}

void FastInference::compute_val(int n, const double* p, const double* h, const FastInference& pt, double* T) const {
    if (n <= 0) return;
    ws_.ensure(n);
    ws_.ensure_ph(n);

    check(cudaMemcpy(ws_.p, p, n * sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemcpy(ws_.h, h, n * sizeof(double), cudaMemcpyHostToDevice));

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;

    boundary_kernel<<<blocks, threads>>>(n, ws_.p, ws_.Tb, ws_.index, ws_.net);
    check(cudaGetLastError());

    const int* nr = pt.model_.net_of_region;
    const int net_of_bound[N_BOUND] = {nr[1], nr[2], nr[2], nr[3], nr[6] >= 0 ? nr[6] : nr[3]};
    int n3 = 0;   // frontières 3 et 4 : les n3 points où Ps_623 < P < Pc, en tête de ws_.index_sorted
    if (nr[3] >= 0) {
        size_t sort_bytes = ws_.sort_tmp_bytes;
        check(cub::DeviceRadixSort::SortPairs(ws_.sort_tmp, sort_bytes, ws_.net, ws_.net_sorted, ws_.index, ws_.index_sorted, n, 0, 1));
        check(cudaMemset(ws_.start, 0xFF, (MAX_NETS + 1) * sizeof(int)));
        start_kernel<<<blocks, threads>>>(n, ws_.net_sorted, ws_.start);
        check(cudaMemcpy(&n3, ws_.start + 1, sizeof(int), cudaMemcpyDeviceToHost));
        if (n3 < 0) n3 = n;
    }
    for (int s = 0; s < N_BOUND; ++s) {
        const double* Ts = ws_.Tb + (size_t)s * n;
        FastResult* hs = ws_.hb + (size_t)s * n;
        if (net_of_bound[s] < 0) {
            check(cudaMemset(hs, 0xFF, n * sizeof(FastResult)));
            continue;
        }
        const int m = s < 3 ? n : n3;
        const int* index = s < 3 ? ws_.index : ws_.index_sorted;
        if (m == 0) continue;
        if (pt.precision_ == Precision::Mixed)
            compute_kernel<float, 1><<<(m + NP - 1) / NP, MAX_WIDTH>>>(pt.d_model_, net_of_bound[s], pt.d_params_f_, pt.d_params_, m, index, ws_.p, Ts, hs);
        else
            compute_kernel<double, 1><<<(m + NP - 1) / NP, MAX_WIDTH>>>(pt.d_model_, net_of_bound[s], pt.d_params_, pt.d_params_, m, index, ws_.p, Ts, hs);
        check(cudaGetLastError());
    }

    ph_net_kernel<<<blocks, threads>>>(d_model_, n, ws_.p, ws_.h, ws_.Tb, ws_.hb, ws_.net, ws_.index, ws_.out, ws_.reg);
    check(cudaGetLastError());
    int dbl = 0;   // réseaux (P, h) des régions sans Newton : toujours en double
    for (int r = 0; r < 7; ++r)
        if (model_.net_of_region[r] >= 0 && !(newton_ >> r & 1)) dbl |= 1 << model_.net_of_region[r];
    launch(ws_, n, ws_.h, precision_ == Precision::Mixed, false, dbl);
    bound_kernel<<<blocks, threads>>>(pt.d_model_, n, ws_.p, ws_.h, ws_.Tb, ws_.hb, ws_.reg, ws_.out, ws_.T, newton_, ws_.net, ws_.index);
    check(cudaGetLastError());
    if (newton_) {
        pt.launch(ws_, n, ws_.T, pt.precision_ == Precision::Mixed, true);
        newton_kernel<<<blocks, threads>>>(pt.d_model_, n, ws_.p, ws_.h, ws_.Tb, ws_.hb, ws_.reg, ws_.net, ws_.out, ws_.T);
        check(cudaGetLastError());
    }

    check(cudaMemcpy(T, ws_.T, n * sizeof(double), cudaMemcpyDeviceToHost));
}

__device__ static double clamp(double x, double lo, double hi) { return x < lo ? lo : hi < x ? hi : x; }

__device__ static double curve(const RhoEData::Curve& C, const double* par, double x) {
    const double* c = par + C.c;
    const double z = (2.0 * x - C.d0 - C.d1) / (C.d1 - C.d0);
    double b1 = 0.0, b2 = 0.0;
    for (int i = C.n - 1; i > 0; --i) { const double t = c[i] + 2.0 * z * b1 - b2; b2 = b1; b1 = t; }
    return c[0] + z * b1 - b2;
}

__device__ static double knots(const RhoEData::Knots& K, const double* par, double r) {
    const double *rho = par + K.rho, *e = par + K.e;
    r = clamp(r, rho[0], rho[K.n - 1]);
    int i = 0;
    for (int len = K.n; len > 0;) { const int half = len / 2; if (rho[i + half] < r) { i += half + 1; len -= half + 1; } else len = half; }
    i = i < 1 ? 1 : i > K.n - 1 ? K.n - 1 : i;
    return e[i - 1] + (r - rho[i - 1]) * (e[i] - e[i - 1]) / (rho[i] - rho[i - 1]);
}

template <typename H>
__device__ static double net(const RhoEData::Net& N, const H* par_h, const double* par, double x0, double x1) {
    H x[MAX_WIDTH], y[MAX_WIDTH];
    x[0] = x0;
    x[1] = x1;
    for (int l = 0; l + 1 < N.n_layers; ++l) {
        const FastLayer& L = N.layers[l];
        for (int r = 0; r < L.rows; ++r) {
            H s = par_h[L.biases + r];
            for (int c = 0; c < L.cols; ++c) s += par_h[L.weights + r * L.cols + c] * x[c];
            y[r] = tanh(s);
        }
        for (int r = 0; r < L.rows; ++r) x[r] = y[r];
    }
    const FastLayer& L = N.layers[N.n_layers - 1];
    double s = par[L.biases];
    for (int c = 0; c < L.cols; ++c) s += par[L.weights + c] * x[c];
    return s;
}

__device__ static int region(const RhoEData& m, const double* par, double rho, double e) {
    if (m.public_) {
        const double bottom = m.tie_[0][1] + (1.0 / rho - m.tie_[0][0]) * (m.tie_[1][1] - m.tie_[0][1]) / (m.tie_[1][0] - m.tie_[0][0]);
        const RhoEData::Knots& s = m.saturation_;
        if (rho >= par[s.rho] && rho <= par[s.rho + s.n - 1] && e >= bottom - 1e-8 && e <= knots(s, par, rho)) return 4;
        if (rho >= par[m.liquid_k_.rho] && e <= knots(m.liquid_k_, par, rho)) return 1;
        if (rho >= par[m.dense_.rho] && (rho > par[m.dense_.rho + m.dense_.n - 1] || e <= knots(m.dense_, par, rho))) return 3;
        return e > knots(m.hot_k_, par, rho) ? 5 : 2;
    }
    const double lr = log(rho);
    if (rho > m.liquid_.d1 || (rho >= m.liquid_.d0 && e >= curve(m.liquid_, par, clamp(rho, m.liquid_.d0, m.liquid_.d1)))) return 1;
    if (lr < m.vapor_.d0 || (lr <= m.vapor_.d1 && e >= curve(m.vapor_, par, clamp(lr, m.vapor_.d0, m.vapor_.d1))))
        return e > curve(m.hot_, par, clamp(rho, m.hot_.d0, m.hot_.d1)) ? 5 : 2;
    return 4;
}

template <typename H>
__global__ static void rhoe_kernel(const RhoEData* model, const H* par_h, const double* par, Domain d,
                                   int n, const double* rho_list, const double* e_list, double* p_list, double* T_list) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const RhoEData& m = *model;
    const double rho = rho_list[i], e = e_list[i];
    const int r = region(m, par, rho, e);
    if (!m.regions[r].loaded) { p_list[i] = T_list[i] = NAN; return; }

    double x0 = rho, x1 = e, guess_p = rho, guess_t = 1.0;
    if (r == 1) {
        const double z = (rho - curve(m.rho0_, par, e)) / (curve(m.rho1_, par, e) - curve(m.rho0_, par, e));
        x0 = z;
        guess_p = curve(m.p0_, par, e) + z * (m.anchor_p_ - curve(m.p0_, par, e));
        guess_t = curve(m.t0_, par, e) + z * (curve(m.t1_, par, e) - curve(m.t0_, par, e));
    } else if (r == 4) {
        double lo = log(0.095), hi = m.log_p_max_;
        for (int k = 0; k < 32; ++k) {
            const double p = (lo + hi) / 2;
            (exp(curve(m.a_, par, p)) / rho + curve(m.b_, par, p) < e ? lo : hi) = p;
        }
        x0 = log(rho);
        x1 = (lo + hi) / 2;
        guess_p = exp(x1);
        guess_t = curve(m.tsat_, par, x1);
    }
    const RhoEData::Region& R = m.regions[r];
    const double n0 = (x0 - R.in_mean[0]) / R.in_std[0], n1 = (x1 - R.in_mean[1]) / R.in_std[1];
    p_list[i] = d.clamp((net<H>(R.net[0], par_h, par, n0, n1) * R.out_std[0] + R.out_mean[0]) * guess_p, d.P_min, d.P_max);
    T_list[i] = d.clamp((net<H>(R.net[1], par_h, par, n0, n1) * R.out_std[1] + R.out_mean[1]) * guess_t, d.T_min, d.T_max);
}

void RhoEInference::load(const std::string& json_path) {
    std::ifstream f(json_path);
    if (!f) throw std::runtime_error("[RhoEInferenceCuda] Cannot open JSON: " + json_path);
    json root;
    f >> root;

    model_ = RhoEData{};
    params_.clear();
    auto put = [&](const std::vector<double>& v) { params_.insert(params_.end(), v.begin(), v.end()); return (int)(params_.size() - v.size()); };
    auto curve = [&](const json& j) { const auto c = j.at("coefficients").get<std::vector<double>>(); return RhoEData::Curve{j.at("domain")[0], j.at("domain")[1], put(c), (int)c.size()}; };
    auto knots = [&](const json& j) { std::vector<double> rho, e; for (const auto& p : j) { rho.push_back(p[0]); e.push_back(p[1]); } return RhoEData::Knots{put(rho), put(e), (int)rho.size()}; };

    RhoEData& m = model_;
    m.public_ = root.contains("boundary_knots");
    if (m.public_) {
        const json& k = root.at("boundary_knots");
        m.saturation_ = knots(k.at("saturation")); m.liquid_k_ = knots(k.at("liquid")); m.dense_ = knots(k.at("dense")); m.hot_k_ = knots(k.at("hot"));
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) m.tie_[i][j] = k.at("first_tie_line")[i][j];
    } else {
        const json& b = root.at("boundaries");
        m.liquid_ = curve(b.at("liquid")); m.vapor_ = curve(b.at("vapor")); m.hot_ = curve(b.at("hot"));
    }
    const json& la = root.at("liquid_anchors");
    const json& ma = root.at("mixture_anchors");
    m.rho0_ = curve(la[0][0]); m.t0_ = curve(la[0][1]); m.p0_ = curve(la[0][2]); m.rho1_ = curve(la[1][0]); m.t1_ = curve(la[1][1]);
    m.a_ = curve(ma[0]); m.b_ = curve(ma[1]); m.tsat_ = curve(ma[2]);
    m.anchor_p_ = root.at("meta").value("liquid_anchor_pressure_MPa", 20.0);
    m.log_p_max_ = root.at("meta").value("mixture_log_p_max", std::log(16.8));

    for (const auto& item : root.at("models").items()) {
        const json& mj = item.value();
        const int r = std::stoi(item.key());
        if (r < 1 || r > 5) throw std::runtime_error("[RhoEInferenceCuda] Bad region in: " + json_path);
        RhoEData::Region& R = m.regions[r];
        R.loaded = true;
        for (int i = 0; i < 2; ++i) {
            R.in_mean[i] = mj.at("input_norm").at("mean")[i];   R.in_std[i] = mj.at("input_norm").at("std")[i];
            R.out_mean[i] = mj.at("output_norm").at("mean")[i]; R.out_std[i] = mj.at("output_norm").at("std")[i];
            for (const auto& L : mj.at("networks")[i].at("layers"))
                if (L.at("type") == "Linear") {
                    if (R.net[i].n_layers == MAX_LAYERS || L.at("out") > MAX_WIDTH) throw std::runtime_error("[RhoEInferenceCuda] Network too large in: " + json_path);
                    R.net[i].layers[R.net[i].n_layers++] = {L.at("out"), L.at("in"), put(L.at("W").get<std::vector<double>>()), put(L.at("b").get<std::vector<double>>())};
                }
        }
    }

    cudaFree(d_params_); cudaFree(d_params_f_); cudaFree(d_model_);
    d_params_ = nullptr; d_params_f_ = nullptr; d_model_ = nullptr;
    check(cudaMalloc(&d_params_, params_.size() * sizeof(double)));
    check(cudaMemcpy(d_params_, params_.data(), params_.size() * sizeof(double), cudaMemcpyHostToDevice));
    if (precision_ == Precision::Mixed) {
        const std::vector<float> params_f(params_.begin(), params_.end());
        check(cudaMalloc(&d_params_f_, params_f.size() * sizeof(float)));
        check(cudaMemcpy(d_params_f_, params_f.data(), params_f.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    check(cudaMalloc(&d_model_, sizeof(RhoEData)));
    check(cudaMemcpy(d_model_, &model_, sizeof(RhoEData), cudaMemcpyHostToDevice));
}

RhoEInference::~RhoEInference() {
    cudaFree(d_rho_); cudaFree(d_e_); cudaFree(d_p_); cudaFree(d_T_);
    cudaFree(d_params_); cudaFree(d_params_f_); cudaFree(d_model_);
}

void RhoEInference::compute(int n, const double* rho, const double* e, const FastInference& pt, double* p, double* T) const {
    if (n <= 0) return;
    if (cap_ < n) {
        cudaFree(d_rho_); cudaFree(d_e_); cudaFree(d_p_); cudaFree(d_T_);
        d_rho_ = d_e_ = d_p_ = d_T_ = nullptr; cap_ = 0;
        check(cudaMalloc(&d_rho_, n * sizeof(double)));
        check(cudaMalloc(&d_e_, n * sizeof(double)));
        check(cudaMalloc(&d_p_, n * sizeof(double)));
        check(cudaMalloc(&d_T_, n * sizeof(double)));
        cap_ = n;
    }
    check(cudaMemcpy(d_rho_, rho, n * sizeof(double), cudaMemcpyHostToDevice));
    check(cudaMemcpy(d_e_, e, n * sizeof(double), cudaMemcpyHostToDevice));
    const int blocks = (n + 255) / 256;
    if (precision_ == Precision::Mixed)
        rhoe_kernel<float><<<blocks, 256>>>(d_model_, d_params_f_, d_params_, pt.domain(), n, d_rho_, d_e_, d_p_, d_T_);
    else
        rhoe_kernel<double><<<blocks, 256>>>(d_model_, d_params_, d_params_, pt.domain(), n, d_rho_, d_e_, d_p_, d_T_);
    check(cudaGetLastError());
    check(cudaMemcpy(p, d_p_, n * sizeof(double), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(T, d_T_, n * sizeof(double), cudaMemcpyDeviceToHost));
}

}
