#include "NNPWS.hxx"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

int main(int argc, char** argv) {
    const std::string M = argc > 1 ? argv[1] : "../resources/models/";
    const std::string D = argc > 2 ? argv[2] : "PUBLIC";
    const int n = argc > 3 ? std::stoi(argv[3]) : 200000;
    const double p_max = D == "CEA" ? 16.0 : 21.5;
    const std::string pt = M + "PT/DNN_TP_" + D + ".json", ph = M + "PH/DNN_PH_" + D + ".json";
    const std::string mu = M + "MU/DNN_MU_" + D + ".json", k = M + "K/DNN_K_" + D + ".json", re = M + "RHO_E/DNN_RhoE_" + D + ".json";

    std::vector<int> threads{1};
#ifdef _OPENMP
    const int max_t = omp_get_max_threads();
    for (int t : {2, 4, 8, 16}) if (t < max_t) threads.push_back(t);
    if (max_t > 1) threads.push_back(max_t);
#endif

    NNPWS w(PT, pt);
    w.setTransportModels(mu, k);
    NNPWS wph(PH, pt, ph), wre(RhoE, pt, re);

    std::mt19937 gen(1);
    std::uniform_real_distribution<double> uT(273.15, 1273.0), uP(0.1, p_max);
    std::vector<double> T(n), P(n), H(n), R(n), E(n);
    for (int i = 0; i < n; ++i) {
        T[i] = uT(gen); P[i] = uP(gen);
        w.setPT(P[i], T[i]); H[i] = w.getEnthalpy(); R[i] = w.getDensity(); E[i] = w.getInternalEnergy();
        try { wph.setPH(P[i], H[i]); wre.setRhoE(R[i], E[i]); } catch (const std::exception&) { --i; }
    }

#ifdef __OPTIMIZE__
    const char* opt = "oui";
#else
    const char* opt = "NON (-O0) : chiffres non représentatifs";
#endif
#ifdef _OPENMP
    const char* omp = "oui";
#else
    const char* omp = "non";
#endif
#ifdef NNPWS_WITH_CUDA
    const char* cuda = "oui (compute_batch sur le GPU)";
#else
    const char* cuda = "non";
#endif
    std::printf("NNPWS, modèles %s, %d points au hasard dans le domaine\n", D.c_str(), n);
    std::printf("Compilation optimisée : %s ; OpenMP : %s ; CUDA : %s\n\n", opt, omp, cuda);
    std::printf("%-22s %8s %11s %12s %14s %9s %7s\n", "Calcul", "Threads", "Temps (s)", "us/point", "points/s", "Gain", "Échecs");

    auto row = [&](const char* name, int t, double s, double s1, int fail) {
        std::printf("%-22s %8d %11.3f %12.3f %14.0f %8.2fx %7d\n", name, t, s, 1e6 * s / n, n / s, s1 / s, fail);
    };

    auto bench = [&](const char* name, const NNPWS& proto, auto body) {
        double s1 = 0.0;
        for (int t : threads) {
            std::vector<NNPWS> ws(t, proto);
            double sink = 0.0;
            int fail = 0;
            const auto t0 = std::chrono::steady_clock::now();
#ifdef _OPENMP
            #pragma omp parallel for num_threads(t) schedule(static) reduction(+:sink, fail)
#endif
            for (int i = 0; i < n; ++i) {
#ifdef _OPENMP
                NNPWS& x = ws[omp_get_thread_num()];
#else
                NNPWS& x = ws[0];
#endif
                try { sink += body(x, i); } catch (const std::exception&) { ++fail; }
            }
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (t == 1) s1 = s;
            row(name, t, s, s1, fail);
            if (sink == 1.2345) std::printf(" ");
        }
    };

    std::vector<FastResult> a;
    std::vector<double> Mu, K, Tph, Pre, Tre;
    auto failed = [&] { int f = 0; for (const FastResult& o : a) f += std::isnan(o.G); return f; };
    auto failed_mu_k = [&] { int f = 0; for (int i = 0; i < n; ++i) f += std::isnan(a[i].G) || std::isnan(Mu[i]) || std::isnan(K[i]); return f; };
    auto bench_batch = [&](const char* name, auto call, auto count) {
        double s1 = 0.0;
        for (int t : threads) {
#ifdef _OPENMP
            omp_set_num_threads(t);
#endif
            const auto t0 = std::chrono::steady_clock::now();
            call();
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (t == 1) s1 = s;
            row(name, t, s, s1, count());
        }
    };

    bench("setPT", w, [&](NNPWS& x, int i) { x.setPT(P[i], T[i]); return x.getDensity(); });
    bench("setPT + mu, k", w, [&](NNPWS& x, int i) { x.setPT(P[i], T[i]); return x.getViscosity() + x.getThermalConductivity(); });
    bench("setPH", wph, [&](NNPWS& x, int i) { x.setPH(P[i], H[i]); return x.getTemperature(); });
    bench("setRhoE", wre, [&](NNPWS& x, int i) { x.setRhoE(R[i], E[i]); return x.getPressure(); });
#ifdef NNPWS_WITH_CUDA
    // 1er appel à part (démarrage du GPU, chargement des modèles), pour ne pas le compter dans les lignes compute_batch
    NNPWS::compute_batch_PH(P, H, Tph, a, pt, ph);
    NNPWS::compute_batch_RhoE(R, E, Pre, Tre, a, pt, re);
    NNPWS::compute_batch_mu_k(P, T, Mu, K, mu, k);
#endif
    bench_batch("compute_batch_PT", [&] { NNPWS::compute_batch_PT(P, T, a, pt); }, failed);
    bench_batch("compute_batch_PT+mu_k", [&] { NNPWS::compute_batch_PT(P, T, a, pt); NNPWS::compute_batch_mu_k(P, T, Mu, K, mu, k); }, failed_mu_k);
    bench_batch("compute_batch_PH", [&] { NNPWS::compute_batch_PH(P, H, Tph, a, pt, ph); }, failed);
    bench_batch("compute_batch_RhoE", [&] { NNPWS::compute_batch_RhoE(R, E, Pre, Tre, a, pt, re); }, failed);

    // Précision : compute_batch (sur le GPU si CUDA) / CPU point par point en double, sur les mêmes points
    {
        const int nq = 11;
        const char* names[nq] = {"(P,T) rho", "(P,T) cp", "(P,T) kappa", "(P,T) mu", "(P,T) k", "(P,h) T", "(P,h) rho", "(P,h) cp", "(rho,e) P", "(rho,e) T", "(rho,e) cp"};
        std::vector<std::vector<double>> g(nq, std::vector<double>(n, NAN)), c(nq, std::vector<double>(n, NAN));
        auto rho = [&](int i) { return 1.0 / (a[i].dG_dP * 1e-3); };
        NNPWS::compute_batch_PT(P, T, a, pt);
        for (int i = 0; i < n; ++i) if (!std::isnan(a[i].G)) { g[0][i] = rho(i); g[1][i] = -T[i] * a[i].d2G_dT2; g[2][i] = -rho(i) * (a[i].d2G_dP2 * 1e-3); }
        NNPWS::compute_batch_mu_k(P, T, g[3], g[4], mu, k);
        NNPWS::compute_batch_PH(P, H, Tph, a, pt, ph);
        for (int i = 0; i < n; ++i) if (!std::isnan(a[i].G)) { g[5][i] = Tph[i]; g[6][i] = rho(i); g[7][i] = -Tph[i] * a[i].d2G_dT2; }
        NNPWS::compute_batch_RhoE(R, E, Pre, Tre, a, pt, re);
        for (int i = 0; i < n; ++i) if (!std::isnan(a[i].G)) { g[8][i] = Pre[i]; g[9][i] = Tre[i]; g[10][i] = -Tre[i] * a[i].d2G_dT2; }
#ifdef _OPENMP
        #pragma omp parallel
#endif
        {
            NNPWS x = w, b = wph, e = wre;
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (int i = 0; i < n; ++i) {
                try {
                    x.setPT(P[i], T[i]); c[0][i] = x.getDensity(); c[1][i] = x.getCp(); c[2][i] = x.getKappa(); c[3][i] = x.getViscosity(); c[4][i] = x.getThermalConductivity();
                    b.setPH(P[i], H[i]); c[5][i] = b.getTemperature(); c[6][i] = b.getDensity(); c[7][i] = b.getCp();
                    e.setRhoE(R[i], E[i]); c[8][i] = e.getPressure(); c[9][i] = e.getTemperature(); c[10][i] = e.getCp();
                } catch (const std::exception&) {}
            }
        }
        const double target = D == "CEA" ? 0.1 : 1.0;
        std::printf("\nPrécision : compute_batch / CPU point par point (double), écart relatif en %%, cible %g %%\n", target);
        std::printf("%-12s %12s %12s %15s %8s\n", "Valeur", "Écart max", "99,9 %", "Points > cible", "Échecs");
        for (int q = 0; q < nq; ++q) {
            std::vector<double> d;
            for (int i = 0; i < n; ++i) if (!std::isnan(g[q][i]) && !std::isnan(c[q][i])) d.push_back(100.0 * std::fabs(g[q][i] - c[q][i]) / std::fabs(c[q][i]));
            std::sort(d.begin(), d.end());
            const int above = (int)(d.end() - std::upper_bound(d.begin(), d.end(), target));
            std::printf("%-12s %12.2e %12.2e %15d %8d\n", names[q], d.empty() ? NAN : d.back(), d.empty() ? NAN : d[(size_t)(0.999 * (d.size() - 1))], above, n - (int)d.size());
        }
    }

#ifdef NNPWS_WITH_TORCH
    NNPWS::setUseGPU(true);
    const std::string pt_torch = M + "PT/DNN_TP_" + D + ".pt";
    const std::string device = NNPWS::getDevice().is_cuda() ? "GPU" : "CPU";
    const int n_gpu = argc > 4 ? std::stoi(argv[4]) : 1000000;
    std::printf("\n%-34s %11s %12s %14s %7s\n", "Calcul (libtorch, 3e appel)", "Temps (s)", "us/point", "points/s", "Échecs");
        for (int m = std::min(1000, n_gpu); ; m = std::min(m * 10, n_gpu)) {
        std::vector<double> Pm(m), Tm(m);
        for (int i = 0; i < m; ++i) { Tm[i] = uT(gen); Pm[i] = uP(gen); }
        double s = 0.0;
        int fail = 0;
        try {
            for (int rep = 0; rep < 3; ++rep) {
                std::vector<FastResult> r;
                const auto t0 = std::chrono::steady_clock::now();
                NNPWS::compute_batch_PT(Pm, Tm, r, pt_torch);
                s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                fail = 0;
                for (const FastResult& o : r) fail += std::isnan(o.G);
            }
        } catch (const std::exception& e) {
            std::printf("compute_batch_PT %s, %d pts : arrêt (%s)\n", device.c_str(), m, e.what());
            break;
        }
        const std::string name = "compute_batch_PT " + device + ", " + std::to_string(m) + " pts";
        std::printf("%-34s %11.3f %12.3f %14.0f %7d\n", name.c_str(), s, 1e6 * s / m, m / s, fail);
        if (m == n_gpu) break;
    }
#endif

#ifdef NNPWS_WITH_CUDA
    // CUDA : comme la section libtorch (de 1000 à n_gpu points, 3e appel)
    {
        const int n_gpu = argc > 4 ? std::stoi(argv[4]) : 1000000;
        std::printf("\n%-40s %11s %12s %14s %7s\n", "Calcul (CUDA, 3e appel)", "Temps (s)", "us/point", "points/s", "Échecs");
        for (int m = std::min(1000, n_gpu); ; m = std::min(m * 10, n_gpu)) {
            std::vector<double> Pm(m), Tm(m), Hm(m), Rm(m), Em(m), Tphm, Prem, Trem, Mum, Km;
            std::vector<FastResult> am;
            for (int i = 0; i < m; ++i) { Tm[i] = uT(gen); Pm[i] = uP(gen); }
            NNPWS::compute_batch_PT(Pm, Tm, am, pt);   // h, ρ et e de chaque point, donnés par le modèle (P, T)
            for (int i = 0; i < m; ++i) {
                const bool ok = !std::isnan(am[i].G);
                Hm[i] = ok ? am[i].G - Tm[i] * am[i].dG_dT : NAN;
                Rm[i] = ok ? 1.0 / (am[i].dG_dP * 1e-3) : NAN;
                Em[i] = ok ? Hm[i] - 1000.0 * Pm[i] * am[i].dG_dP * 1e-3 : NAN;
            }
            auto failed_m = [&] { int f = 0; for (const FastResult& o : am) f += std::isnan(o.G); return f; };
            auto failed_mu_k_m = [&] { int f = 0; for (int i = 0; i < m; ++i) f += std::isnan(am[i].G) || std::isnan(Mum[i]) || std::isnan(Km[i]); return f; };
            auto line = [&](const std::string& name, auto run, auto count) {
                double s = 0.0;
                for (int rep = 0; rep < 3; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    run();
                    s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                }
                const std::string full = name + ", " + std::to_string(m) + " pts";
                std::printf("%-40s %11.3f %12.3f %14.0f %7d\n", full.c_str(), s, 1e6 * s / m, m / s, count());
            };
            line("compute_batch_PT CUDA", [&] { NNPWS::compute_batch_PT(Pm, Tm, am, pt); }, failed_m);
            line("compute_batch_PT+mu_k CUDA", [&] { NNPWS::compute_batch_PT(Pm, Tm, am, pt); NNPWS::compute_batch_mu_k(Pm, Tm, Mum, Km, mu, k); }, failed_mu_k_m);
            line("compute_batch_PH CUDA", [&] { NNPWS::compute_batch_PH(Pm, Hm, Tphm, am, pt, ph); }, failed_m);
            line("compute_batch_RhoE CUDA", [&] { NNPWS::compute_batch_RhoE(Rm, Em, Prem, Trem, am, pt, re); }, failed_m);
            if (m == n_gpu) break;
        }
    }
#endif
}
