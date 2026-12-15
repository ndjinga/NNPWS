#ifndef NNPWS_NNPWS_HXX
#define NNPWS_NNPWS_HXX

#include <vector>
#include <string>
#if __cplusplus >= 201703L
#include <optional>
#endif
#include <stdexcept>
#include <iostream>

#include "FastInference.hxx"
#include "Regions.hxx"

#ifdef NNPWS_WITH_TORCH
    #include <torch/script.h>
    #include <torch/cuda.h>
    #include "ModelLoader.hxx"
#endif

enum inputPair { PT, PH, RhoE, Undefined };

class NNPWS {
public:
    /** \fn NNPWS
     * \brief Basic constructor
     * \details Does not load the NN model. Used to save memory
     * \param [in] inputPair
     *  */
    NNPWS(inputPair varnames);

    /** \fn NNPWS
     * \brief Full data constructor
     * \details Loads the NN model in memory and computes g derivatives
     * \param [in] inputPair, enum indicating P-T, P-H or Rho-e
     * \param [in] double, first variable (pressure or density depending on input pair
     * \param [in] double, second variable (temperature, enthalpy or internal energy depending on input pair
     * \param [in] string, path to the main neural network file
     * \param [in] string, (optional) path to the auxilliary neural network file used to convert P-H or RhoE to P-T
     *  */
    #if __cplusplus >= 201703L
    NNPWS(inputPair varnames, double first, double second,
          const std::string& path_main_model,
          const std::optional<const std::string>& path_secondary_model = std::nullopt);
    #else
    NNPWS(inputPair varnames, double first, double second,
          const std::string& path_main_model,
          const std::string& path_secondary_model = "");
    #endif
    /** \fn NNPWS
     * \brief Half-way data constructor
     * \details Loads the NN model in memory and wait for values of p and T to compute g derivatives
     * \param [in] string, path to the main neural network file
     * \param [in] string, (optional) path to the auxilliary neural network file used to convert P-H or RhoE to P-T
     *  */
    #if __cplusplus >= 201703L
    NNPWS(inputPair varnames,
          const std::string& path_main_model,
          const std::optional<const std::string>& path_secondary_model = std::nullopt);
    #else
    NNPWS(inputPair varnames,
          const std::string& path_main_model,
          const std::string& path_secondary_model = "");
    #endif
    ~NNPWS() = default;

    /** \fn setNeuralNetworks
     * \brief set the neural network file. Load the Neural Networks models
     * \details Memory allocations are performed here. Called by most constructors
     * \param [in] string, path to the main neural network file
     * \param [in] string, (optional) path to the auxilliary neural network file used to convert P-H or RhoE to P-T
     * \param [out] void
     *  */
    #if __cplusplus >= 201703L
    void setNeuralNetworks(const std::string& path_main_model,
                           const std::optional<const std::string>& path_secondary_model = std::nullopt);
    #else
    void setNeuralNetworks(const std::string& path_main_model,
                           const std::string& path_secondary_model = "");
    #endif
    /** \fn setPT
     * \brief  Set Pressure and Temperature and calculate g derivatives
     * \details Path to the neural network file should be set before, otherwise exception raised
     * \param [in] double, pressure  in MPa
     * \param [in] double, temperature in Kelvin
     *  */
    void setPT(double p, double T);

    void setTransportModels(const std::string& path_mu, const std::string& path_k) {
        fast_mu_.load_from_json_file(path_mu, {1,2,3,4,5});
        fast_k_.load_from_json_file(path_k, {1,2,3,4,5});
    }

    /** \fn setPH
     * \brief  Set Pressure and Enthalpy and calculate g derivatives
     * \details Path to the neural network file should be set before, otherwise exception raised
     * \param [in] double, pressure in MPa
     * \param [in] double, enthalpy in kJ/Kg
     *  */
    void setPH(double p, double h);

    /** \fn setRhoE
     * \brief  Set Density and Internal energy and calculate g derivatives
     * \details Path to the neural network file should be set before, otherwise exception raised
     * \param [in] double, density in  kg/m3
     * \param [in] double, internal energy in kJ/Kg
     *  */
    void setRhoE(double rho, double e);

    /** \fn setInputPair
     * \brief  Set the enum InputPair to specify input variables
     * \details Input pair can be pressure-density, pressure-enthalpy or Density-Internal energy
     * \param [in] inputPair, the enum corresponding to the input variables
     *  */
    void setInputPair(inputPair inputPr){ inputPr_=inputPr; }

    /** \fn setInputPair
     * \brief  Set the enum InputPair to specify input variables
     * \details Input pair can be pressure-density, pressure-enthalpy or Density-Internal energy
     * \param [in] inputPair, the enum corresponding to the input variables
     *  */
    inputPair getInputPair(){ return inputPr_; }

    bool isValid() const { return valid_; }

    /** \fn getPressure
     * \brief  get the pressure (in MPa) associated to the fluid state
     * \details Should be called after loading of model and setting of input pair value
     * \param [out] double, the pressure in MPa
     *  */
    double getPressure() const { if(valid_) return p_;
        throw std::runtime_error("use setPT() first"); }

    /** \fn getTemperature
     * \brief  get the temperature (in Kelvin) associated to the fluid state
     * \details Should be called after loading of model and setting of input pair value
     * \param [out] double, the temperature in Kelvin
     *  */
    double getTemperature() const { if(valid_) return T_;
        throw std::runtime_error("use setPT() first"); }

    /** \fn getGibbs
     * \brief  get the Gibbs free energy (in kJ/Kg) associated to the fluid state
     * \details Should be called after loading of model and setting of input pair value
     * \param [out] double, the Gibbs free energy in kJ/Kg
     *  */
    double getGibbs() const { if(valid_) return g_derivatives_.G;
        throw std::runtime_error("use setPT() first"); }

    /** \fn getEntropy
    * \brief  get the Entropy (in kJ/(kg.K)) associated to the fluid state
    * \details Should be called after loading of model and setting of input pair value
    * \param [out] double, the entropy in kJ/(kg.K)
    *  */
    double getEntropy() const { if(valid_) return -g_derivatives_.dG_dT; throw
        std::runtime_error("use setPT() first"); }

    /** \fn getVolume
     * \brief  get the Volume (in m3/kg) associated to the fluid state
     * \details Should be called after loading of model and setting of input pair value
     * \param [out] double, the volume in m3/kg
     *  */
    double getVolume() const { if(valid_) return g_derivatives_.dG_dP * 1e-3;
        throw std::runtime_error("use setPT() first"); }

    /** \fn getDensity
     * \brief  get the Density (in kg/m3) associated to the fluid state
     * \details Should be called after loading of model and setting of input pair value
     * \param [out] double, the density in kg/m3
     *  */
    double getDensity() const { if(valid_) return 1.0 / getVolume();
        throw std::runtime_error("use setPT() first"); }

    /** \fn getEnthalpy
     * \brief  get the Enthalpy (in kJ/kg) associated to the fluid state
     * \details Should be called after loading of model and setting of input pair value
     * \param [out] double, the enthalpy in kJ/kg
     *  */
    double getEnthalpy() const { if(valid_) return g_derivatives_.G - T_ * g_derivatives_.dG_dT;
        throw std::runtime_error("use setPT() first"); }

    /** \fn getInternalEnergy
     * \brief  get the Internal Energy (in kJ/kg) associated to the fluid state
     * \details Should be called after loading of model and setting of input pair value
     * \param [out] double, the internal energy in kJ/kg
     *  */
    double getInternalEnergy() const { if(valid_) return getEnthalpy() - 1000.0 * p_ * getVolume();
        throw std::runtime_error("use setPT() first"); }

    /** \fn getCp
     * \brief  get the Isobaric heat capacity (in kJ/(kg.K)) associated to the fluid state
     * \details Should be called after loading of model and setting of input pair value
     * \param [out] double, isobaric heat capacity in kJ/(kg.K)
     *  */
    double getCp() const { if(valid_) return -T_ * g_derivatives_.d2G_dT2;
        throw std::runtime_error("use setPT() first"); }

    /** \fn getCrho
     * \brief  get the Isochoric heat capacity (in kJ/(kg.K)) associated to the fluid state
     * \details Should be called after loading of model and setting of input pair value
     * \param [out] double, Isochoric heat capacity in kJ/(kg.K)
     *  */
    //To do : getCrho()

    /** \fn getSoundSpeed
     * \brief  get the sound speed (in m/s) associated to the fluid state
     * \details Should be called after loading of model and setting of input pair value
     * \param [out] double, the sound speed in m/s
     *  */
    //To do getSoundSpeed()

    double getdV_dP() const { if (valid_) return g_derivatives_.d2G_dP2 * 1e-3;
        throw std::runtime_error("variable PT not set use setPT() first"); }

    /** \fn getCompressibiliteIsotherme
     * \brief  get the Isothermal Compressibility (in 1/MPa) associated to the fluid state
     * \details Should be called after loading of model and setting of input pair value
     * \param [out] double, isothermal compressibility in 1/MPa
     *  */
    double getIsothermalCompressibility() const { if (valid_) return -getDensity() * getdV_dP();
        throw std::runtime_error("variable PT not set use setPT() first"); }    // 1/MPa

    double getKappa() const { if (valid_) return -getDensity() * getdV_dP();
        throw std::runtime_error("variable PT not set use setPT() first"); }    // 1/MPa

    double getViscosity() const { if (valid_) return std::exp(fast_mu_.compute(Regions_Boundaries::determine_region(T_, p_), p_, T_).G);
        throw std::runtime_error("use setPT() first"); }    // Pa.s

    double getThermalConductivity() const { if (valid_) return std::exp(fast_k_.compute(Regions_Boundaries::determine_region(T_, p_), p_, T_).G);
        throw std::runtime_error("use setPT() first"); }    // W/(m.K)

    /* Many (P,T) pairs at once: G and its derivatives for each point, from which the other fluid properties follow. NaN out of regions or out of domain. */
    static void compute_batch_PT(const std::vector<double>& p_list,
                                 const std::vector<double>& T_list,
                                 std::vector<FastResult>& results,
                                 const std::string& path_main_model);

    /* Same from (P,h): T and G derivatives for each point. */
    static void compute_batch_PH(const std::vector<double>& p_list,
                                 const std::vector<double>& h_list,
                                 std::vector<double>& T_list,
                                 std::vector<FastResult>& results,
                                 const std::string& path_main_model,
                                 const std::string& path_secondary_model);

    /* Same from (rho,e): P, T and G derivatives for each point (.json models). */
    static void compute_batch_RhoE(const std::vector<double>& rho_list,
                                   const std::vector<double>& e_list,
                                   std::vector<double>& p_list,
                                   std::vector<double>& T_list,
                                   std::vector<FastResult>& results,
                                   const std::string& path_main_model,
                                   const std::string& path_secondary_model);

    /* Viscosity (Pa.s) and thermal conductivity (W/(m.K)) of many (P,T) pairs at once, NaN out of regions or out of domain (.json models). */
    static void compute_batch_mu_k(const std::vector<double>& p_list,
                                   const std::vector<double>& T_list,
                                   std::vector<double>& mu_list,
                                   std::vector<double>& k_list,
                                   const std::string& path_mu_model,
                                   const std::string& path_k_model);

    // Torch device only for torch batch
    static void setUseGPU(bool use_gpu) {
#ifdef NNPWS_WITH_TORCH
        if (use_gpu && torch::cuda::is_available()) {
            target_device_ = torch::kCUDA;
            std::cout << "[NNPWS] GPU enabled (CUDA)\n";
        } else {
            target_device_ = torch::kCPU;
            std::cout << "[NNPWS] CPU enabled\n";
        }
#else
        (void)use_gpu;
        std::cout << "[NNPWS] Built without Torch: setUseGPU() is a no-op\n";
#endif
    }

#ifdef NNPWS_WITH_TORCH
    static torch::Device getDevice() { return target_device_; }
#endif

private:
    //For single calculations
    FastInference fast_engine_;           // TP from JSON
    FastInference fast_engine_backward_;  // PH from JSON
    FastInference fast_mu_, fast_k_;      // MU and K from JSON
    RhoEInference rhoe_engine_;
    FastResult g_derivatives_{};

    bool is_initialized_ = false;
    bool valid_ = false;

#ifdef NNPWS_WITH_TORCH
    static inline torch::Device target_device_ = torch::kCPU;
#endif

    double h_ = 0.0;
    double p_ = 0.0;
    double T_ = 0.0;

    inputPair inputPr_ = Undefined;

    //Path to the main neural network, the one that computes g and its derivatives from P and T
    std::string path_main_model_ = "../resources/models/DNN_TP_v9.json";
    //Path to the secondary neural network, the one that computes (P,T) from (P,h) or (rho, e) depending on the enum inputPair
    std::string path_secondary_model_ = "../resources/models/DNN_Backward_PH.json";

    double precision_ = 1e-12;

    void calculateG_derivatives();
    void calculateT();

    static bool ends_with(const std::string& s, const std::string& suf) {
        return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
    }
};

#endif
