#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "datatypes.hpp"
#include "dynamicequation.hpp"
#include "world.hpp"

struct DemagSettings {
  bool enabled = false, checked = true;
  double atol = 1e-6, rtol = 1e-4;
  bool near = false;
};

struct DemagStats {
  std::uint64_t exact = 0, predicted = 0, checks = 0, retries = 0, reused = 0;
};

class Stepper;
enum class RKmethod;

class TimeSolver {
  //------------- CONSTRUCTORS -------------------------------------------------

 public:
  class Factory {  // Can only be used by the constructor of the world
    static std::unique_ptr<TimeSolver> create();
    friend class World;
  };

 private:
  TimeSolver();

 public:
  ~TimeSolver();

  //------------- GET SOLVER SETTINGS ------------------------------------------

  const std::vector<DynamicEquation>& equations() const { return eqs_; }
  RKmethod getRungeKuttaMethod();
  real headroom() const { return headroom_; }
  real lowerBound() const { return lowerBound_; }
  real maxError() const { return maxError_; }
  real sensibleFactor() const { return sensibleFactor_; }
  real sensibleTimestepDefault() const { return sensibleTimestepDefault_; }
  double time() const { return time_; }
  real timestep() const { return timestep_; }
  real upperBound() const { return upperBound_; }
  bool hasAdaptiveTimeStep() const { return !fixedTimeStep_; }
  bool allowsDemagExtrapolation() const { return advancing_ && !postStep_; }

  void configureDemag(bool enabled, bool checked, double atol, double rtol, bool near = false);
  const DemagSettings& demagSettings() const { return demagSettings_; }
  DemagStats demagStats;
  void invalidateDemagHistory() { ++demagRevision_; }
  std::uint64_t demagRevision() const { return demagRevision_; }
  void countExactDemag() { if (inStep_) ++demagStats.exact; }

  //------------- SET SOLVER SETTINGS ------------------------------------------

  void setRungeKuttaMethod(RKmethod);
  void setRungeKuttaMethod(const std::string& method);
  void setEquations(std::vector<DynamicEquation> eq);
  void setHeadroom(real headroom) { headroom_ = headroom; }
  void setLowerBound(real lowerBound) { lowerBound_ = lowerBound; }
  void setMaxError(real maxError) { maxError_ = maxError; }
  void setSensibleFactor(real factor) { sensibleFactor_ = factor; }
  void setSensibleTimestepDefault(real dt);
  void setTime(double time) {
    if (!advancing_ && time_ != time) invalidateDemagHistory();
    time_ = time;
  }
  void setTimeStep(real dt) {
    if (!advancing_ && timestep_ != dt) invalidateDemagHistory();
    timestep_ = dt;
  }
  void setUpperBound(real upperBound) { upperBound_ = upperBound; }
  void enableAdaptiveTimeStep() {
    if (fixedTimeStep_) invalidateDemagHistory();
    fixedTimeStep_ = false;
  }
  void disableAdaptiveTimeStep() {
    if (!fixedTimeStep_) invalidateDemagHistory();
    fixedTimeStep_ = true;
  }
  void setPostStepFunction(std::function<void()> func) { invalidateDemagHistory(); postStep_ = func; }
  void clearPostStepFunction() { invalidateDemagHistory(); postStep_ = nullptr; }

  //------------- EXECUTING THE SOLVER -----------------------------------------

  void step();
  void steps(unsigned int nsteps);
  void runwhile(std::function<bool(void)>);
  void run(real duration);
  void postStep() {
    if (postStep_)
      return postStep_();
  }

  //------------- HELPER FUNCTIONS FOR ADAPTIVE TIMESTEPPING -------------------

  real sensibleTimeStep() const; /** Computes a sensible timestep */
  void adaptTimeStep(real corr);

 private:
  //------------- SOLVER SETTINGS ----------------------------------------------

  real headroom_ = 0.8;
  real lowerBound_ = 0.5;
  real maxError_ = 1e-5;
  real sensibleFactor_ = 0.01;
  real sensibleTimestepDefault_ = 1e-14;
  // Accumulate time in double even when GPU fields use single precision.
  double time_ = 0.0;
  real timestep_ = 0.0;
  real upperBound_ = 2.0;
  bool fixedTimeStep_ = false;
  std::function<void()> postStep_ = nullptr;
  bool advancing_ = false;
  DemagSettings demagSettings_;
  bool explicitDemagSettings_ = false, inStep_ = false;
  std::uint64_t demagRevision_ = 0;
  void updateDemagSettings(DemagSettings settings);
  void readDemagEnvironment();
  class AdvanceScope;
  std::vector<DynamicEquation> eqs_;

  //------------- THE INTERNAL STEPPER -----------------------------------------

  std::unique_ptr<Stepper> stepper_;
  RKmethod method_;
};
