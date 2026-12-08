#include "rungekutta.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <iostream>
#include <sstream>

#include "butchertableau.hpp"
#include "datatypes.hpp"
#include "dynamicequation.hpp"
#include "field.hpp"
#include "fieldops.hpp"
#include "fieldquantity.hpp"
#include "reduce.hpp"
#include "timesolver.hpp"
#include "stepprofile.hpp"
#include "variable.hpp"
#include "torque.hpp"
#include "cudaerror.hpp"
#include <mpi.h>
#include "slabops.hpp"

RungeKuttaStepper::RungeKuttaStepper(TimeSolver* solver, RKmethod method)
    : butcher_(ButcherTableau::get(method)), method_(method),
      finalWeightsGpu_(butcher_.weights1) {
  setParentTimeSolver(solver);
  stageWeightsGpu_.reserve(butcher_.rkMatrix.size());
  for (const auto& weights : butcher_.rkMatrix)
    stageWeightsGpu_.emplace_back(weights);
  std::vector<real> errorWeights(butcher_.weights1.size());
  for (size_t i = 0; i < errorWeights.size(); ++i)
    errorWeights[i] = butcher_.weights1[i] - butcher_.weights2[i];
  errorWeightsGpu_ = GpuBuffer<real>(errorWeights);
}

int RungeKuttaStepper::nStages() const {
  return butcher_.nodes.size();
}

void RungeKuttaStepper::step() {
  // If there are no equations to solve, advance time and return early
  if (solver_->equations().empty()) {
    solver_->setTime(solver_->time() + solver_->timestep());
    return;
  }
  StepTimings timings;
  StepTimingScope timingScope(timings);
  StepCheckpoint checkpoint;

  const auto& session = solver_->equations().front().system()->world()->session();
  int localRk = localRkMagnet(solver_->equations().front()) != nullptr;
  if (session.multiGpuEnabled() && session.size() == 2) {
    int result = MPI_Allreduce(MPI_IN_PLACE, &localRk, 1, MPI_INT, MPI_MIN,
                               session.communicator());
    if (result != MPI_SUCCESS) session.abort(result);
  }

  const bool eligible = solver_->demagSettings().enabled &&
      solver_->allowsDemagExtrapolation() && !solver_->hasAdaptiveTimeStep() &&
      solver_->equations().size() == 1 &&
      (method_ == RKmethod::FEHLBERG || method_ == RKmethod::TSIT5) &&
      canExtrapolateDemag(solver_->equations().front());
  // Polynomial FSAL is allowed only with an exact, checked endpoint derivative.
  const bool fsal = method_ == RKmethod::TSIT5 &&
      solver_->allowsDemagExtrapolation() &&
      std::all_of(solver_->equations().begin(), solver_->equations().end(),
                  [](const DynamicEquation& eq) { return deterministicRkMagnet(eq); });
  // Every rank must either reuse stage 0 or evaluate it together.
  int vote[] = {eligible, demagPredictor_ && historyRevision_ == solver_->demagRevision() &&
                          localRk == historyLocal_,
                fsal, fsal && fsalK_.size() == solver_->equations().size() &&
                    fsalRevision_ == solver_->demagRevision() &&
                    fsalTime_ == solver_->time() && fsalLocal_ == localRk};
  if (session.multiGpuEnabled()) {
    int result = MPI_Allreduce(MPI_IN_PLACE, vote, 4, MPI_INT, MPI_MIN,
                               session.communicator());
    if (result != MPI_SUCCESS) session.abort(result);
  }
  if (!vote[0]) resetDemagHistory();
  else {
    if (!vote[1]) {
      vote[3] = 0;  // A new predictor needs an initial boundary evaluation.
      resetDemagHistory();
      historyRevision_ = solver_->demagRevision();
      historyLocal_ = localRk;
      const auto* rhs = static_cast<const FM_FieldQuantity*>(solver_->equations().front().rhs.get());
      demagPredictor_ = std::make_unique<DemagExtrapolator>(rhs->source(), localRk != 0);
    }
    if (!demagPredictor_->supportsFsal()) vote[2] = vote[3] = 0;
    demagPredictor_->beginStep(solver_->time(), vote[3] != 0);
  }

  // construct a Runge Kutta stage executor for every equation
  std::vector<RungeKuttaStepper::RungeKuttaStageExecutor> equations;
  for (size_t i = 0; i < solver_->equations().size(); ++i)
    equations.emplace_back(solver_->equations()[i], *this, localRk != 0, vote[2],
                            vote[3] ? std::move(fsalK_[i]) : Field());
  fsalK_.clear();

  timings.setup += checkpoint();
  if (session.multiGpuEnabled() && solver_->hasAdaptiveTimeStep()) {
    // Start every attempt from the same dt, including the first adaptive step.
    real dt = solver_->timestep();
    int result = MPI_Allreduce(MPI_IN_PLACE, &dt, 1, slabRealType(), MPI_MIN,
                               session.communicator());
    if (result != MPI_SUCCESS) session.abort(result);
    solver_->setTimeStep(dt);
  }
  double t0 = solver_->time();

  bool success = false;
  while (!success) {
    ++timings.attempts;
    real dt = solver_->timestep();

    // apply the stages
    for (int stage = 0; stage < nStages(); stage++) {
      solver_->setTime(t0 + dt * butcher_.nodes[stage]);
      for (auto& eq : equations)
        eq.setStageX(stage);
      checkpoint(); // Stage construction is measured separately below.
      if (demagPredictor_)
        demagPredictor_->setEndpointStage(vote[2] && stage == nStages() - 1);
      for (auto& eq : equations)
        eq.setStageK(stage);
      timings.rhs += checkpoint(); // Inclusive of all field/torque timings.
    }

    // make the actual step
    solver_->setTime(t0 + dt);
    for (auto& eq : equations)
      eq.setFinalX();

    if (demagPredictor_ && !demagPredictor_->checkStep(solver_->time())) {
      for (auto& eq : equations) eq.resetX();
      solver_->setTime(t0);
      demagPredictor_->retryExact();
      historyRevision_ = solver_->demagRevision();
      ++solver_->demagStats.retries;
      ++timings.demagRetries;
      continue;
    }

    // nothing more to do if time step is fixed
    if (!solver_->hasAdaptiveTimeStep())
      break;

    checkpoint();
    // loop over equations and get the largest error
    real error = 0.0;
    for (auto& eq : equations)
      if (real e = eq.getError(); e > error)
        error = e;

    // All equations and ranks must accept/reject together, including fallbacks.
    if (session.multiGpuEnabled()) {
      int result = MPI_Allreduce(MPI_IN_PLACE, &error, 1, slabRealType(), MPI_MAX,
                                 session.communicator());
      if (result != MPI_SUCCESS) session.abort(result);
    }
    timings.error += checkpoint();
    success = error < solver_->maxError();

    // update the timestep
    real corrFactor;
    if (success) {
      corrFactor = std::pow(solver_->maxError() / error, 1. / (butcher_.order2 + 1));
    } else {
      corrFactor = std::pow(solver_->maxError() / error, 1. / (butcher_.order1 + 1));
    }
    solver_->adaptTimeStep(corrFactor);

    // undo step if not successful
    if (!success) {
      for (auto& eq : equations)
        eq.resetX();
      solver_->setTime(t0);
    }
  }
  if (vote[2]) {
    for (auto& eq : equations) fsalK_.push_back(eq.takeLastStage());
    fsalRevision_ = solver_->demagRevision();
    fsalTime_ = solver_->time();
    fsalLocal_ = localRk;
  }
  if (timingScope.enabled()) {
    const auto& session = solver_->equations().front().x->system()->world()->session();
    std::ostringstream line;
    line << "step-profile rank=" << session.rank()
         << " local-rk=" << timings.localRk
         << " fsal-reused=" << timings.fsalReused
         << " t=" << solver_->time() << " attempts=" << timings.attempts
         << " setup=" << timings.setup
         << " stage-build=" << timings.stageBuild
         << " stage-normalize-assign=" << timings.stageAssign
         << " final-build=" << timings.finalBuild
         << " final-normalize-assign=" << timings.finalAssign
         << " rhs-inclusive=" << timings.rhs
         << " exchange=" << timings.exchange << " demag=" << timings.demag
         << " demag-setup=" << timings.demagSetup << " demag-pad=" << timings.demagPad
         << " demag-forward=" << timings.demagForward
         << " demag-multiply=" << timings.demagMultiply
         << " demag-inverse=" << timings.demagInverse
         << " demag-crop=" << timings.demagCrop << " demag-gather=" << timings.demagGather
         << " demag-exact=" << timings.demagExact
         << " demag-reused=" << timings.demagReused
         << " demag-predicted=" << timings.demagPredicted
         << " demag-history=" << timings.demagHistory
         << " demag-predict=" << timings.demagPredict
         << " demag-checks=" << timings.demagChecks
         << " demag-retries=" << timings.demagRetries
         << " demag-check-ratio=" << timings.demagCheckRatio
         << " demag-check=" << timings.demagCheck
         << " external=" << timings.external << " other-fields=" << timings.otherFields
         << " field-add=" << timings.fieldAdd << " llg=" << timings.llg
         << " error=" << timings.error << " ms\n";
    std::cerr << line.str();
  }
}

RungeKuttaStepper::RungeKuttaStageExecutor::RungeKuttaStageExecutor(
    DynamicEquation eq,
    const RungeKuttaStepper& stepper, bool localRk, bool reuseFirstStage,
    Field firstStage)
    : reuseFirstStage_(reuseFirstStage), x0(eq.x->eval()),
      butcher(stepper.butcher_),
      stepper(stepper),
      x(*eq.x),
      k(stepper.nStages()),
      eq_(eq) {
  k[0] = std::move(firstStage);
  localMagnet_ = localRk ? static_cast<const FM_FieldQuantity*>(eq.rhs.get())->source()
                         : nullptr;
  if (localMagnet_) {
    stepTimings().localRk = true;
    const auto& session = x.system()->world()->session();
    const auto size = x0.grid().size();
    slab_.emplace(size.x, size.y, size.z, session.rank(), session.size());
  }
  // Noise term evaluated only here, it remains constant throughout all stages
  if (!localMagnet_ && eq_.noiseTerm && !eq_.noiseTerm->assuredZero())
    noise = eq_.noiseTerm->eval();
}

void RungeKuttaStepper::RungeKuttaStageExecutor::setStageK(int stage) {
  if (stage == 0 && reuseFirstStage_ && !k[0].empty()) {
    if (activeStepTimings) ++stepTimings().fsalReused;
    return;
  }
  if (stepper.demagPredictor_)
    k[stage] = evalRkTorque(eq_, localMagnet_ != nullptr, stepper.demagPredictor_.get());
  else k[stage] = localMagnet_ ? evalLocalTorque(eq_) : eq_.rhs->eval();

  auto dt = stepper.solver_->timestep();
  if (noise)
    addTo(k[stage], 1 / sqrt(dt), noise.value());
}

void RungeKuttaStepper::RungeKuttaStageExecutor::setStageX(int stage) {
  if (stage == 0)
    return;

  StepCheckpoint checkpoint;
  auto& timings = stepTimings();
  real dt = stepper.solver_->timestep();
  const bool normalize = dynamic_cast<const NormalizedVariable*>(&x) != nullptr;
  addWeightedInto(x0, k, stepper.stageWeightsGpu_.at(stage), dt, stage,
                  x.field().cu(), normalize,
                  slab_ ? slab_->firstCell : 0, slab_ ? slab_->localCells : -1);
  gatherStage();

  timings.stageAssign += checkpoint();
}

void RungeKuttaStepper::RungeKuttaStageExecutor::setFinalX() {
  // Tsit5's last stage is already the normalized accepted solution.
  if (stepper.method_ == RKmethod::TSIT5) return;
  StepCheckpoint checkpoint;
  auto& timings = stepTimings();
  real dt = stepper.solver_->timestep();
  const bool normalize = dynamic_cast<const NormalizedVariable*>(&x) != nullptr;
  addWeightedInto(x0, k, stepper.finalWeightsGpu_, dt, stepper.nStages(),
                  x.field().cu(), normalize,
                  slab_ ? slab_->firstCell : 0, slab_ ? slab_->localCells : -1);
  gatherStage();
  timings.finalAssign += checkpoint();
}

// Keep magnetization replicated for exchange neighbor reads and public APIs.
// k and intermediate fields are valid ONLY on this rank's slab.
void RungeKuttaStepper::RungeKuttaStageExecutor::gatherStage() const {
  if (slab_) gatherSlab(x.field(), *slab_, x.system()->world()->session());
}

void RungeKuttaStepper::RungeKuttaStageExecutor::resetX() {
  // Predictor rollback restores the already-normalized saved bits exactly.
  if (stepper.demagPredictor_ || stepper.method_ == RKmethod::TSIT5)
    x.Variable::set(x0);
  else x = x0;
}

real RungeKuttaStepper::RungeKuttaStageExecutor::getError() const {
  if (slab_) {
    return weightedErrorNorm(k, stepper.errorWeightsGpu_, stepper.solver_->timestep(),
                             slab_->firstCell, slab_->localCells);
  }
  // Preserve the existing behavior for unrelated/custom equation types.
  Field err(x.system(), x.ncomp());
  err.makeZero();
  const real dt = stepper.solver_->timestep();
  for (int i = 0; i < stepper.nStages(); ++i)
    addTo(err, dt * (butcher.weights1[i] - butcher.weights2[i]), k[i]);
  return maxVecNorm(err);
}
