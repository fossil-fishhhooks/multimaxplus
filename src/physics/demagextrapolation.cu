#include "demagextrapolation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <limits>

#include "constants.hpp"
#include "timesolver.hpp"
#include "cudalaunch.hpp"
#include "demag.hpp"
#include "ferromagnet.hpp"
#include "newell.hpp"
#include "stepprofile.hpp"
#include "strayfield.hpp"

namespace {
struct History {
  const real* values[6];
  real weights[6];
};

__device__ real3 selfField(CuField m, CuParameter msat, real3 self, int cell) {
  const real ms = msat.valueAt(cell);
  const real3 direction = m.vectorAt(cell);
  return {self.x * ms * direction.x, self.y * ms * direction.y,
          self.z * ms * direction.z};
}

// Magnetization is replicated, so neighboring source cells can cross rank slabs.
__device__ real3 nearField(CuField m, CuParameter msat, real3 self,
                           const real* kernel, int cell) {
  if (!kernel) return selfField(m, msat, self, cell);
  real3 field{0, 0, 0};
  const int3 center = m.system.grid.index2coord(cell);
  int offset = 0;
  for (int z = -1; z <= 1; ++z)
    for (int y = -1; y <= 1; ++y)
      for (int x = -1; x <= 1; ++x, offset += 6) {
        const int3 source{center.x + x, center.y + y, center.z + z};
        if (!m.system.inGeometry(source)) continue;
        const int idx = m.system.grid.coord2index(source);
        const real3 direction = m.vectorAt(idx);
        const real ms = msat.valueAt(idx);
        const real mx = ms * direction.x, my = ms * direction.y, mz = ms * direction.z;
        const real* k = kernel + offset; // xx, yy, zz, xy, xz, yz
        field.x += k[0] * mx + k[3] * my + k[4] * mz;
        field.y += k[3] * mx + k[1] * my + k[5] * mz;
        field.z += k[4] * mx + k[5] * my + k[2] * mz;
      }
  return field;
}

__global__ void k_saveDemagResidual(real* residual, CuField field, CuField m,
                                    CuParameter msat, real3 self, const real* kernel,
                                    int first, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int cell = first + i;
  real3 value{0, 0, 0};
  if (m.cellInGeometry(cell))
    value = field.vectorAt(cell) - nearField(m, msat, self, kernel, cell);
  residual[i] = value.x;
  residual[count + i] = value.y;
  residual[2 * count + i] = value.z;
}

__global__ void k_predictDemag(CuField field, CuField m, CuParameter msat,
                               real3 self, const real* kernel, History history, int first, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int cell = first + i;
  if (!m.cellInGeometry(cell)) {
    field.setVectorInCell(cell, real3{0, 0, 0});
    return;
  }
  const real3 local = nearField(m, msat, self, kernel, cell);
  for (int c = 0; c < 3; ++c) {
    real value = c == 0 ? local.x : (c == 1 ? local.y : local.z);
    for (int j = 0; j < 6; ++j)
      value += history.weights[j] * history.values[j][c * count + i];
    field.setValueInCell(cell, c, value);
  }
}
// One pair of maxima per block; never read unowned or nonmagnetic cells.
__global__ void k_checkDemag(CuField predicted, CuField exact, real* blocks,
                            int first, int count) {
  __shared__ real errors[BLOCKDIM], scales[BLOCKDIM];
  const int tid = threadIdx.x;
  const int i = blockIdx.x * blockDim.x + tid;
  real error = 0, scale = 0;
  if (i < count && exact.cellInGeometry(first + i)) {
    const real3 value = exact.vectorAt(first + i);
    const real3 delta = predicted.vectorAt(first + i) - value;
    error = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
    scale = value.x * value.x + value.y * value.y + value.z * value.z;
    if (!isfinite(error) || !isfinite(scale)) error = scale = INFINITY;
  }
  errors[tid] = error;
  scales[tid] = scale;
  __syncthreads();
  for (int stride = BLOCKDIM / 2; stride > 0; stride /= 2) {
    if (tid < stride) {
      errors[tid] = fmax(errors[tid], errors[tid + stride]);
      scales[tid] = fmax(scales[tid], scales[tid + stride]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    blocks[2 * blockIdx.x] = errors[0];
    blocks[2 * blockIdx.x + 1] = scales[0];
  }
}
}  // namespace

DemagExtrapolator::DemagExtrapolator(const Ferromagnet* magnet, bool localOnly)
    : magnet_(magnet), localOnly_(localOnly),
      slab_(magnet->grid().size().x, magnet->grid().size().y,
            magnet->grid().size().z,
            localOnly ? magnet->world()->session().rank() : 0,
            localOnly ? magnet->world()->session().size() : 1) {
  const auto& settings = magnet->world()->timesolver().demagSettings();
  int checked = settings.checked;
  int near = settings.near;
  double tolerances[2] = {settings.atol, settings.rtol};
  const auto& session = magnet_->world()->session();
  if (session.multiGpuEnabled()) {
    int result = MPI_Allreduce(MPI_IN_PLACE, tolerances, 2, MPI_DOUBLE, MPI_MIN,
                               session.communicator());
    if (result != MPI_SUCCESS) session.abort(result);
    result = MPI_Allreduce(MPI_IN_PLACE, &checked, 1, MPI_INT, MPI_MAX,
                            session.communicator());
    if (result != MPI_SUCCESS) session.abort(result);
  }
  if (session.multiGpuEnabled()) {
    const int result = MPI_Allreduce(MPI_IN_PLACE, &near, 1, MPI_INT, MPI_MAX,
                                     session.communicator());
    if (result != MPI_SUCCESS) session.abort(result);
  }
  if (tolerances[0] < 0 || tolerances[1] < 0)
    throw std::invalid_argument("Demag tolerances must be finite and nonnegative");
  // Strictest tolerance wins if rank environments differ.
  atol_ = tolerances[0];
  rtol_ = tolerances[1];
  checked_ = checked;
  const real3 cs = magnet->cellsize();
  self_ = {-MU0 * calcNewellNxx({0, 0, 0}, cs),
           -MU0 * calcNewellNyy({0, 0, 0}, cs),
           -MU0 * calcNewellNzz({0, 0, 0}, cs)};
  const char* flag = std::getenv("MUMAXPLUS_DEMAG_SUBSPACE");
  int subspace = flag && std::strcmp(flag, "1") == 0;
  if (session.multiGpuEnabled()) {
    const int result = MPI_Allreduce(MPI_IN_PLACE, &subspace, 1, MPI_INT, MPI_MIN,
                                     session.communicator());
    if (result != MPI_SUCCESS) session.abort(result);
  }
  if (subspace) {
    if (near || session.size() > 2)
      throw std::invalid_argument("Subspace demag supports self-cell correction and one or two GPUs");
    subspace_ = std::make_unique<DemagSubspace>(magnet_, localOnly_, self_, atol_, rtol_);
    return;
  }
  if (near) {
    std::vector<real> kernel;
    kernel.reserve(27 * 6);
    for (int z = -1; z <= 1; ++z)
      for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x) {
          const int3 offset{x, y, z};
          kernel.insert(kernel.end(), {
              -MU0 * calcNewellNxx(offset, cs), -MU0 * calcNewellNyy(offset, cs),
              -MU0 * calcNewellNzz(offset, cs), -MU0 * calcNewellNxy(offset, cs),
              -MU0 * calcNewellNxz(offset, cs), -MU0 * calcNewellNyz(offset, cs)});
        }
    nearKernel_ = GpuBuffer<real>(kernel);
  }
}

void DemagExtrapolator::beginStep(double time, bool reuseFirstStage) {
  if (subspace_) {
    if (time <= previousTime_) subspace_->reset();
    previousTime_ = time;
    return;
  }
  // No duplicate timestamps, backwards history, or samples from old restarts.
  if (time <= previousTime_) {
    samples_ = next_ = 0;
    checkedField_.clear();
  }
  previousTime_ = time;
  // FSAL's accepted endpoint has already supplied this boundary sample.
  firstStage_ = !reuseFirstStage;
  if (reuseFirstStage) {
    ++magnet_->world()->timesolver().demagStats.reused;
    if (activeStepTimings) ++stepTimings().demagReused;
  }
  endpointStage_ = endpointReady_ = false;
  exactStep_ = false;
}

Field DemagExtrapolator::exact() {
  if (activeStepTimings) ++stepTimings().demagExact;
  return localOnly_ ? magnet_->getStrayField(magnet_)->evalLocalSlab()
                    : evalDemagField(magnet_);
}

Field DemagExtrapolator::eval(double time) {
  if (subspace_) return subspace_->eval();
  if (endpointStage_) {
    endpointStage_ = false;  // checkStep's predicted evaluation must not recurse.
    Field field = exact();
    endpointAccepted_ = checkStep(time, &field);
    endpointReady_ = true;
    if (endpointAccepted_) saveSample(time, field);
    return field;  // Torque and the next FSAL derivative use the exact field.
  }
  const real* nearKernel = nearKernel_.get();
  if (firstStage_) {
    // One exact sample at the accepted starting state, never at trial states.
    auto& solver = magnet_->world()->timesolver();
    Field field;
    if (!checkedField_.empty() && time == checkedTime_ &&
        solver.demagRevision() == checkedRevision_) {
      field = std::move(checkedField_);
      ++solver.demagStats.reused;
      if (activeStepTimings) ++stepTimings().demagReused;
    } else {
      field = exact();
    }
    checkedField_.clear();
    firstStage_ = false;
    saveSample(time, field);
    return field;
  }
  // Prime with six exact boundary samples before any extrapolation is used.
  if (samples_ < 6 || exactStep_) return exact();

  StepCheckpoint checkpoint;
  History history{};
  for (int j = 0; j < 6; ++j) {
    double weight = 1;
    for (int k = 0; k < 6; ++k)
      if (j != k) weight *= (time - times_[k]) / (times_[j] - times_[k]);
    history.weights[j] = real(weight);
    history.values[j] = residual_[j].get();
  }
  Field field(magnet_->system(), 3);
  if (slab_.localCells > 0)
    cudaLaunch(slab_.localCells, k_predictDemag, field.cu(),
               magnet_->magnetization()->field().cu(), magnet_->msat.cu(),
               self_, nearKernel, history, slab_.firstCell, slab_.localCells);
  ++magnet_->world()->timesolver().demagStats.predicted;
  if (activeStepTimings) ++stepTimings().demagPredicted;
  stepTimings().demagPredict += checkpoint();
  return field;
}

void DemagExtrapolator::saveSample(double time, const Field& field) {
  StepCheckpoint checkpoint;
  const real* nearKernel = nearKernel_.get();
  // Short endpoint steps must not create almost duplicate interpolation nodes.
  double span = 0, separation = INFINITY;
  for (int j = 0; j < samples_; ++j) {
    const double distance = std::abs(time - times_[j]);
    span = std::max(span, distance);
    separation = std::min(separation, distance);
  }
  const double spacing = std::max(1e-3 * span / std::max(1, samples_),
      32 * std::numeric_limits<double>::epsilon() * std::abs(time));
  if (samples_ && separation <= spacing) return;
  const int slot = next_;
  residual_[slot].allocate(size_t(3) * slab_.localCells);
  if (slab_.localCells > 0)
    cudaLaunch(slab_.localCells, k_saveDemagResidual, residual_[slot].get(),
               field.cu(), magnet_->magnetization()->field().cu(),
               magnet_->msat.cu(), self_, nearKernel, slab_.firstCell, slab_.localCells);
  times_[slot] = time;
  next_ = (next_ + 1) % 6;
  if (samples_ < 6) ++samples_;
  stepTimings().demagHistory += checkpoint();
}

// This measures field discrepancy at the final candidate state, not an RK
// truncation-error estimate or a bound on all the unchecked stage fields.
bool DemagExtrapolator::checkStep(double time, const Field* endpointField) {
  if (endpointReady_) return endpointAccepted_;
  if (subspace_) return true;  // Every queried stage has its own residual check.
  if (!checked_ || exactStep_ || samples_ < 6) return true;
  StepCheckpoint checkpoint;
  Field predicted = eval(time);
  Field computed;
  if (!endpointField) computed = exact();
  const Field& reference = endpointField ? *endpointField : computed;
  const int blocks = slab_.localCells / BLOCKDIM + (slab_.localCells % BLOCKDIM != 0);
  checkBlocks_.allocate(size_t(2) * blocks);
  if (blocks)
    cudaLaunch(slab_.localCells, k_checkDemag, predicted.cu(), reference.cu(),
               checkBlocks_.get(), slab_.firstCell, slab_.localCells);
  const auto maxima = checkBlocks_.getData();
  double squared[2] = {0, 0};
  for (size_t i = 0; i < maxima.size(); i += 2) {
    squared[0] = std::max(squared[0], double(maxima[i]));
    squared[1] = std::max(squared[1], double(maxima[i + 1]));
  }
  const auto& session = magnet_->world()->session();
  if (session.multiGpuEnabled()) {
    const int result = MPI_Allreduce(MPI_IN_PLACE, squared, 2, MPI_DOUBLE, MPI_MAX,
                                     session.communicator());
    if (result != MPI_SUCCESS) session.abort(result);
  }
  const double error = std::sqrt(squared[0]);
  const double limit = atol_ + rtol_ * std::sqrt(squared[1]);
  const double ratio = error == 0 ? 0 : error / limit;
  auto& timings = stepTimings();
  ++magnet_->world()->timesolver().demagStats.checks;
  ++timings.demagChecks;
  timings.demagCheckRatio = std::max(timings.demagCheckRatio, ratio);
  timings.demagCheck += checkpoint();
  const bool accepted = std::isfinite(error) && std::isfinite(limit) && error <= limit;
  if (accepted && !endpointField) {
    // The next stage 0 starts at this same accepted magnetization.
    checkedField_ = std::move(computed);
    checkedTime_ = time;
    checkedRevision_ = magnet_->world()->timesolver().demagRevision();
  }
  return accepted;
}

void DemagExtrapolator::retryExact() {
  // Boundary samples precede the rejected trial and remain valid. Retry with
  // exact stages, without inserting the same starting sample a second time.
  checkedField_.clear();
  endpointStage_ = endpointReady_ = false;
  firstStage_ = false;
  exactStep_ = true;
}
