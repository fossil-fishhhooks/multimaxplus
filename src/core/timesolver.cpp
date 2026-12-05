#include "timesolver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

#include "field.hpp"
#include "fieldquantity.hpp"
#include "reduce.hpp"
#include "rungekutta.hpp"
#include "stepper.hpp"

std::unique_ptr<TimeSolver> TimeSolver::Factory::create() {
  return std::unique_ptr<TimeSolver>(new TimeSolver());
}

namespace {
// Invalid settings are rejected collectively before any rank starts stepping.
double tolerance(const char* name, double fallback) {
  const char* value = std::getenv(name);
  if (!value) return fallback;
  char* end;
  const double result = std::strtod(value, &end);
  return end != value && *end == '\0' && std::isfinite(result) && result >= 0
      ? result : -1;
}

}  // namespace

void TimeSolver::readDemagEnvironment() {
  if (explicitDemagSettings_) return;
  const char* enabled = std::getenv("MUMAXPLUS_EXTRAPOLATE_DEMAG");
  const char* checked = std::getenv("MUMAXPLUS_DEMAG_CHECK");
  const char* near = std::getenv("MUMAXPLUS_DEMAG_NEAR");
  const char* source = std::getenv("MUMAXPLUS_DEMAG_SUBSPACE");
  const bool subspace = source && std::strcmp(source, "1") == 0;
  updateDemagSettings({enabled && std::strcmp(enabled, "1") == 0,
                       !(checked && std::strcmp(checked, "0") == 0),
                       tolerance("MUMAXPLUS_DEMAG_ATOL", subspace ? 1e-8 : 1e-6),
                       tolerance("MUMAXPLUS_DEMAG_RTOL", subspace ? 1e-6 : 1e-4),
                       near && std::strcmp(near, "1") == 0});
}

void TimeSolver::configureDemag(bool enabled, bool checked, double atol, double rtol, bool near) {
  if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0 || rtol < 0)
    throw std::invalid_argument("Demag tolerances must be finite and nonnegative");
  updateDemagSettings({enabled, checked, atol, rtol, near});
  explicitDemagSettings_ = true;
}

void TimeSolver::updateDemagSettings(DemagSettings settings) {
  if (settings.enabled != demagSettings_.enabled || settings.checked != demagSettings_.checked ||
      settings.atol != demagSettings_.atol || settings.rtol != demagSettings_.rtol ||
      settings.near != demagSettings_.near)
    invalidateDemagHistory();
  demagSettings_ = settings;
}

TimeSolver::TimeSolver() {
  readDemagEnvironment();
  setRungeKuttaMethod(RKmethod::FEHLBERG);
}

TimeSolver::~TimeSolver() {}

void TimeSolver::setRungeKuttaMethod(RKmethod method) {
  stepper_ = std::make_unique<RungeKuttaStepper>(this, method);
  if (!fixedTimeStep_)
    timestep_ = sensibleTimeStep();
  method_ = method;
}

void TimeSolver::setRungeKuttaMethod(const std::string& method) {
  setRungeKuttaMethod(getRungeKuttaMethodFromName(method));
}

RKmethod TimeSolver::getRungeKuttaMethod() {
  return method_;
}

real TimeSolver::sensibleTimeStep() const {
  if (eqs_.empty())
    return 0.0;  // Timestep is irrelevant if there are no equations to solve

  // find global maxima
  real maxRhs = 0;
  real maxNoise = 0;
  for (auto eq : eqs_) {
    if (real maxNorm = maxVecNorm(eq.rhs->eval()); maxNorm > maxRhs)
      maxRhs = maxNorm;

    if (eq.noiseTerm && !eq.noiseTerm->assuredZero()) {
      // TODO: replace by expected maximum prefactor of noise, depending on the
      // number of cells, without curand noise generation?
      real eqMaxNoise = maxVecNorm(eq.noiseTerm->eval());
      if (eqMaxNoise > maxNoise)
        maxNoise = eqMaxNoise;
    }
  }

  if (maxNoise == 0) {
    // Sensible timestep cannot be calculated if torque is zero
    if (maxRhs == 0)
      return sensibleTimestepDefault();
    // with RHS but no noise
    return sensibleFactor() / maxRhs;
  }
  // negligible RHS compared to noise
  // valid for small values in the binomial approximation:
  // sqrt(1 + 4 fR/N²) ≈ 1 + 2 fR/N²
  // but values still larger than numerical noise (~1e-7)
  real smallNumber = 1e-3;
  if (2 * sensibleFactor() * maxRhs / (maxNoise * maxNoise) < smallNumber) {
    // return solution of dt = sensibleFactor / (maxNoise / sqrt(dt))
    return pow(sensibleFactor() / maxNoise, 2);
  }
  // RHS and noise
  // returns solution of dt = sensibleFactor / (maxRhs + maxNoise/sqrt(dt))
  real D = pow(maxNoise, 2) + 4 * maxRhs * sensibleFactor();  // discriminant
  return pow((sqrt(D) - maxNoise) / (2 * maxRhs), 2);
}

void TimeSolver::setEquations(std::vector<DynamicEquation> eqs) {
  invalidateDemagHistory();
  eqs_ = eqs;
  if (!fixedTimeStep_)
    timestep_ = sensibleTimeStep();
}

void TimeSolver::setSensibleTimestepDefault(real dt) {
  if (dt < 0)
    throw std::runtime_error("The sensible timestep should be larger than zero.");
  sensibleTimestepDefault_ = dt;
}

void TimeSolver::adaptTimeStep(real correctionFactor) {
  if (fixedTimeStep_)
    return;

  if (std::isnan(correctionFactor))
    correctionFactor = 1.;

  correctionFactor *= headroom_;
  if (lowerBound_ >= upperBound_) {
    throw std::runtime_error("The lower bound should be lower than the upper bound.");
  }
  correctionFactor = correctionFactor > upperBound_ ? upperBound_ : correctionFactor;
  correctionFactor = correctionFactor < lowerBound_ ? lowerBound_ : correctionFactor;

  timestep_ *= correctionFactor;
}

void TimeSolver::step() {
  if (timestep_ <= 0)
    throw std::runtime_error(
        "Timesolver can not make a step because the timestep is smaller than "
        "or equal to zero.");
  const bool previous = inStep_;
  inStep_ = true;
  try {
    stepper_->step();
  } catch (...) {
    invalidateDemagHistory();
    inStep_ = previous;
    throw;
  }
  inStep_ = previous;
  postStep();
}

class TimeSolver::AdvanceScope {
 public:
  explicit AdvanceScope(TimeSolver& solver) : solver_(solver), previous_(solver.advancing_) {
    solver_.readDemagEnvironment();
    solver_.advancing_ = true;
  }
  ~AdvanceScope() {
    solver_.advancing_ = previous_;
  }
 private:
  TimeSolver& solver_;
  bool previous_;
};

void TimeSolver::steps(unsigned int nSteps) {
  AdvanceScope advance(*this);
  for (int i = 0; i < nSteps; i++) {
    step();
  }
}

void TimeSolver::runwhile(std::function<bool(void)> runcondition) {
  while (runcondition()) {
    step();
  }
}

void TimeSolver::run(real duration) {
  AdvanceScope advance(*this);
  if (duration <= 0)
    return;
  const double stoptime = time_ + duration;
  // Duration/dt use real, while the accumulated clock uses double.
  double tolerance = 8 * std::numeric_limits<real>::epsilon() * duration +
      8 * std::numeric_limits<double>::epsilon() *
          std::max(std::abs(time_), std::abs(stoptime));
  while (stoptime - time_ > tolerance) {
    const double remaining = stoptime - time_;
    if (remaining > timestep() + tolerance) {
      step();
      tolerance += 2 * std::numeric_limits<double>::epsilon() * std::abs(time_);
      continue;
    }
    const real oldTimestep = timestep();
    setTimeStep(remaining);
    try {
      step();
    } catch (...) {
      if (fixedTimeStep_) setTimeStep(oldTimestep);
      throw;
    }
    if (fixedTimeStep_) setTimeStep(oldTimestep);
    break;
  }
  time_ = stoptime;
}
