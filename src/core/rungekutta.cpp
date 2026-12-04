#include "rungekutta.hpp"

#include <cmath>
#include <limits>
#include <vector>
#include <iostream>
#include <sstream>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <stdexcept>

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
#include "demag.hpp"
#include "ferromagnet.hpp"

// Untimed, single-GPU stage capture for benchmarks/capture_demag.py.
static void captureDemagStage(const DynamicEquation& eq, int stage) {
  const char* directory = std::getenv("MUMAXPLUS_CAPTURE_DEMAG");
  if (!directory || !*directory) return;
  const auto* rhs = dynamic_cast<const FM_FieldQuantity*>(eq.rhs.get());
  if (!rhs || !canExtrapolateDemag(eq))
    throw std::invalid_argument("Demag capture requires a deterministic ordinary ferromagnet without PBC.");
  const auto* magnet = rhs->source();
  const auto& solver = magnet->world()->timesolver();
  if (magnet->world()->session().multiGpuEnabled() || solver.hasAdaptiveTimeStep() ||
      solver.demagSettings().enabled || solver.equations().size() != 1)
    throw std::invalid_argument("Demag capture requires one magnet, one GPU, fixed dt and exact demag.");
  static size_t index = 0;
  std::ostringstream path;
  path << directory << "/stage-" << std::setfill('0') << std::setw(6) << index++ << ".bin";
  std::ofstream file(path.str(), std::ios::binary);
  const double header[] = {solver.time(), double(stage)};
  file.write(reinterpret_cast<const char*>(header), sizeof(header));
  const auto m = magnet->magnetization()->field().getData();
  const auto field = evalDemagField(magnet).getData();
  file.write(reinterpret_cast<const char*>(m.data()), m.size() * sizeof(real));
  file.write(reinterpret_cast<const char*>(field.data()), field.size() * sizeof(real));
  file.close();
  if (!file) throw std::runtime_error("Could not write demag stage capture: " + path.str());
}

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
      solver_->equations().size() == 1 && method_ == RKmethod::FEHLBERG &&
      canExtrapolateDemag(solver_->equations().front());
  // An edit or layout change on any rank re-primes the predictor on every rank.
  int vote[] = {eligible, demagPredictor_ && historyRevision_ == solver_->demagRevision() &&
                          localRk == historyLocal_};
  if (session.multiGpuEnabled()) {
    int result = MPI_Allreduce(MPI_IN_PLACE, vote, 2, MPI_INT, MPI_MIN,
                               session.communicator());
    if (result != MPI_SUCCESS) session.abort(result);
  }
  if (!vote[0]) resetDemagHistory();
  else {
    if (!vote[1]) {
      resetDemagHistory();
      historyRevision_ = solver_->demagRevision();
      historyLocal_ = localRk;
      const auto* rhs = static_cast<const FM_FieldQuantity*>(solver_->equations().front().rhs.get());
      demagPredictor_ = std::make_unique<DemagExtrapolator>(rhs->source(), localRk != 0);
    }
    demagPredictor_->beginStep(solver_->time());
  }

  // construct a Runge Kutta stage executor for every equation
  std::vector<RungeKuttaStepper::RungeKuttaStageExecutor> equations;
  for (auto eq : solver_->equations())
    equations.emplace_back(eq, *this, localRk != 0);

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
  if (timingScope.enabled()) {
    const auto& session = solver_->equations().front().x->system()->world()->session();
    std::ostringstream line;
    line << "step-profile rank=" << session.rank()
         << " local-rk=" << timings.localRk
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
    const RungeKuttaStepper& stepper, bool localRk)
    : x0(eq.x->eval()),
      butcher(stepper.butcher_),
      stepper(stepper),
      x(*eq.x),
      k(stepper.nStages()),
      eq_(eq) {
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
  captureDemagStage(eq_, stage);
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
  if (stepper.demagPredictor_) x.Variable::set(x0);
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
