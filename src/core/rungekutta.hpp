#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "butchertableau.hpp"
#include "dynamicequation.hpp"
#include "field.hpp"
#include "stepper.hpp"
#include "physicalslab.hpp"
#include "demagextrapolation.hpp"

class TimeSolver;
class Variable;
class Ferromagnet;

class RungeKuttaStepper : public Stepper {
 public:
  RungeKuttaStepper(TimeSolver*, RKmethod);
  int nStages() const;
  void resetDemagHistory() override { demagPredictor_.reset(); }
  void step();

 private:
  ButcherTableau butcher_;
  RKmethod method_;
  std::unique_ptr<DemagExtrapolator> demagPredictor_;
  std::uint64_t historyRevision_ = 0;
  int historyLocal_ = 0;
  std::vector<Field> fsalK_;
  std::uint64_t fsalRevision_ = 0;
  double fsalTime_ = 0;
  int fsalLocal_ = 0;
  // Coefficients stay unchanged until a different RK stepper is created.
  std::vector<GpuBuffer<real>> stageWeightsGpu_;
  GpuBuffer<real> finalWeightsGpu_, errorWeightsGpu_;
  class RungeKuttaStageExecutor;
};

class RungeKuttaStepper::RungeKuttaStageExecutor {
 public:
  RungeKuttaStageExecutor(DynamicEquation, const RungeKuttaStepper&, bool localRk,
                         bool reuseFirstStage, Field firstStage);

  void setStageK(int);
  void setStageX(int);
  void setFinalX();
  void resetX();
  real getError() const;
  Field takeLastStage() { return std::move(k.back()); }

 private:
  void gatherStage() const;
  bool reuseFirstStage_;
  const Ferromagnet* localMagnet_ = nullptr;
  std::optional<PhysicalSlab> slab_;
  Field x0;
  const ButcherTableau& butcher;
  const RungeKuttaStepper& stepper;
  const Variable& x;  // TODO: make this non constant
  std::optional<Field> noise;
  std::vector<Field> k;
  DynamicEquation eq_;
};
