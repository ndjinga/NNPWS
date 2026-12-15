#include "NNPWS.hxx"
#include "json.hpp"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage : %s <modele.json>\n", argv[0]); return 1; }
    const std::string path = argv[1];

    nlohmann::json root;
    std::ifstream f(path);
    f >> root;
    const std::string out = root.value("meta", nlohmann::json::object()).value("output", "");
    const bool is_mu = out == "mu_Pa_s", is_k = out == "k_W_m_K", is_ph = out == "T_K";
    const bool is_rhoe = root.value("format", "") == "rhoe_mlp_multi_region_with_norms_v1";
    // PH : le modèle PT du même domaine sert seulement à choisir la région (.../PH/DNN_PH_X.json -> .../PT/DNN_TP_X.json, ou 2e argument)
    std::string pt_path = argc > 2 ? argv[2] : path;
    if (is_ph && argc < 3) {
        const size_t i = pt_path.rfind("PH/DNN_PH_");
        if (i == std::string::npos) { std::fprintf(stderr, "PH : modèle PT introuvable, le donner en 2e argument\n"); return 1; }
        pt_path.replace(i, 10, "PT/DNN_TP_");
    }

    NNPWS w(PT);
    FastInference net, pt;                               // mu, k ou PH : seulement ce réseau, même calcul que dans NNPWS
    RhoEInference rhoe;
    if (is_mu || is_k) net.load_from_json_file(path, {1,2,3,4,5});
    else if (is_ph) { net.load_secondary_from_json_file(path); pt.load_from_json_file(pt_path, {1,2,3,4,5}); }
    else if (is_rhoe) rhoe.load(path);
    else w.setNeuralNetworks(path);
    std::fprintf(stderr, "Modèle %s%s\n", is_mu ? "mu" : is_k ? "k" : is_rhoe ? "rho/e" : is_ph ? "PH (région choisie avec " : "PT", is_ph ? (pt_path + ")").c_str() : "");
    const char* prompt = is_ph ? "P [MPa]  h [kJ/kg] > " : is_rhoe ? "rho [kg/m3]  e [kJ/kg] > " : "T [K]  P [MPa] > ";

    double a, b;   // "T P", "P h" pour PH, "rho e" pour rho/e
    std::fprintf(stderr, "%s", prompt);
    while (std::cin >> a >> b) {
        try {
            if (is_ph) {
                std::printf("  T   = %.10g K\n", net.compute_val(a, b, pt));
            } else if (is_rhoe) {
                const std::pair<double, double> pT = rhoe.compute(a, b);
                std::printf("  région %d\n  P   = %.10g MPa\n  T   = %.10g K\n", rhoe.region(a, b), pT.first, pT.second);
            } else {
                const Region r = Regions_Boundaries::determine_region(a, b);
                std::printf("  région %d\n", (int)r);
                if (is_mu || is_k) {
                    const double v = std::exp(net.compute(r, b, a).G);
                    std::printf(is_mu ? "  mu  = %.10g Pa.s\n" : "  k   = %.10g W/(m.K)\n", v);
                } else {
                    w.setPT(b, a);
                    std::printf("  g   = %.10g kJ/kg\n", w.getGibbs());
                }
            }
        } catch (const std::exception& e) { std::printf("  erreur : %s\n", e.what()); }
        std::fprintf(stderr, "%s", prompt);
    }
    std::fprintf(stderr, "\n");
}
