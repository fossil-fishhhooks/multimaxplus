#pragma once

#include <array>
#include <cstdint>

#include "field.hpp"
#include "physicalslab.hpp"
#include "demagsubspace.hpp"

class Ferromagnet;

// Experimental demag predictors, owned by the RK stepper across compatible advances.
// Public field evaluations never use this cache.
class DemagExtrapolator {
 public:
  DemagExtrapolator(const Ferromagnet*, bool localOnly);
  void beginStep(double time, bool reuseFirstStage = false);
  bool supportsFsal() const { return checked_ && !subspace_; }
  void setEndpointStage(bool endpoint) { endpointStage_ = endpoint; }
  Field eval(double time);
  bool checkStep(double time, const Field* endpointField = nullptr);
  void retryExact();

 private:
  Field exact();
  void saveSample(double time, const Field& field);
  std::unique_ptr<DemagSubspace> subspace_;
  Field checkedField_;
  double checkedTime_ = -1;
  std::uint64_t checkedRevision_ = 0;
  const Ferromagnet* magnet_;
  bool checked_ = true, exactStep_ = false;
  bool endpointStage_ = false, endpointReady_ = false, endpointAccepted_ = false;
  double atol_ = 1e-6, rtol_ = 1e-4;  // B-field tolerances, in tesla / dimensionless.
  GpuBuffer<real> checkBlocks_;
  bool localOnly_, firstStage_ = true;
  PhysicalSlab slab_;
  GpuBuffer<real> nearKernel_;  // 27 symmetric tensors, six entries each.
  real3 self_;  // B_self = self_ * (Ms * m), component by component, in tesla.
  std::array<GpuBuffer<real>, 6> residual_;
  std::array<double, 6> times_{};
  int samples_ = 0, next_ = 0;
  double previousTime_ = -1;
};
