#include "demagsubspace.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#include "constants.hpp"
#include "cudalaunch.hpp"
#include "demag.hpp"
#include "ferromagnet.hpp"
#include "slabops.hpp"
#include "stepprofile.hpp"
#include "strayfield.hpp"
#include "timesolver.hpp"

namespace {
struct Basis {
  const double* source[6]{};
  const double* field[6]{};
  double weights[6]{};
  int size = 0;
};

__device__ double source(CuField m, CuParameter msat, int cell, int component) {
  // Match the real-precision source multiplication used by the FFT padding.
  return m.cellInGeometry(cell) ? double(msat.valueAt(cell) * m.valueAt(cell, component)) : 0.;
}

// Frobenius norms upper-bound the spectral norms in the convolution bound.
__global__ void k_kernelBound(CuField kernel, int3 physical, double* blocks) {
  __shared__ double sums[BLOCKDIM];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  double value = 0;
  if (kernel.cellInGrid(i)) {
    const int3 d = kernel.system.grid.index2coord(i);
    if ((d.x || d.y || d.z) && abs(d.x) < physical.x &&
        abs(d.y) < physical.y && abs(d.z) < physical.z) {
      for (int c = 0; c < 6; ++c) {
        const double entry = double(MU0) * kernel.valueAt(i, c);
        value += (c < 3 ? 1. : 2.) * entry * entry;
      }
      value = sqrt(value);
    }
  }
  sums[threadIdx.x] = value;
  __syncthreads();
  for (int stride = BLOCKDIM / 2; stride; stride /= 2) {
    if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
    __syncthreads();
  }
  if (!threadIdx.x) blocks[blockIdx.x] = sums[0];
}

// Dot products are accumulated in double, then summed across physical owners.
__global__ void k_project(double* blocks, CuField m, CuParameter msat,
                           const double* reference, const double* vector,
                           Basis basis, bool norm, int first, int count) {
  __shared__ double sums[6][BLOCKDIM];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  double values[6]{};
  const int columns = norm ? 1 : basis.size;
  if (i < count) {
    for (int c = 0; c < 3; ++c) {
      const size_t j = size_t(c) * count + i;
      const double v = vector ? vector[j] : source(m, msat, first + i, c) - reference[j];
      for (int k = 0; k < columns; ++k)
        values[k] += v * (norm ? v : basis.source[k][j]);
    }
  }
  for (int k = 0; k < columns; ++k) sums[k][threadIdx.x] = values[k];
  __syncthreads();
  for (int stride = BLOCKDIM / 2; stride; stride /= 2) {
    if (threadIdx.x < stride)
      for (int k = 0; k < columns; ++k)
        sums[k][threadIdx.x] += sums[k][threadIdx.x + stride];
    __syncthreads();
  }
  if (!threadIdx.x)
    for (int k = 0; k < columns; ++k) blocks[6 * blockIdx.x + k] = sums[k][0];
}

// Save a reference, or form the exact source/response difference for a new column.
__global__ void k_saveSource(double* out, double* response, CuField m,
                              CuParameter msat, CuField field, real3 self,
                              const double* reference, const double* referenceField,
                              int first, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const double diagonal[] = {self.x, self.y, self.z};
  for (int c = 0; c < 3; ++c) {
    const size_t j = size_t(c) * count + i;
    const double M = source(m, msat, first + i, c);
    const double B = m.cellInGeometry(first + i) ? field.valueAt(first + i, c) : 0.;
    out[j] = M - (reference ? reference[j] : 0.);
    response[j] = B - diagonal[c] * M - (referenceField ? referenceField[j] : 0.);
  }
}

__global__ void k_subtractBasis(double* vector, double* response, Basis basis, size_t count) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  for (int k = 0; k < basis.size; ++k) {
    vector[i] -= basis.weights[k] * basis.source[k][i];
    response[i] -= basis.weights[k] * basis.field[k][i];
  }
}

__global__ void k_normalizeBasis(double* vector, double* response, double scale, size_t count) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) { vector[i] *= scale; response[i] *= scale; }
}

__global__ void k_reconstruct(CuField out, CuField m, CuParameter msat, real3 self,
                               const double* reference, const double* referenceField,
                               Basis basis, double constant, double* blocks,
                               int first, int count) {
  __shared__ double maxima[3][BLOCKDIM];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  double residual2 = 0, field2 = 0, round2 = 0;
  if (i < count) {
    const double diagonal[] = {self.x, self.y, self.z};
    for (int c = 0; c < 3; ++c) {
      const size_t j = size_t(c) * count + i;
      const double M = source(m, msat, first + i, c);
      double r = M - reference[j], B = diagonal[c] * M + referenceField[j];
      double sourceScale = fabs(M) + fabs(reference[j]);
      double fieldScale = fabs(diagonal[c] * M) + fabs(referenceField[j]);
      for (int k = 0; k < basis.size; ++k) {
        const double a = basis.weights[k] * basis.source[k][j];
        const double b = basis.weights[k] * basis.field[k][j];
        r -= a; B += b;
        sourceScale += fabs(a); fieldScale += fabs(b);
      }
      const real value = m.cellInGeometry(first + i) ? real(B) : real(0);
      out.setValueInCell(first + i, c, value);
      if (m.cellInGeometry(first + i)) {
        residual2 += r * r;
        field2 += double(value) * double(value);
        const double allowance = fabs(B - double(value)) +
            128 * 2.220446049250313e-16 * (fieldScale + constant * sourceScale);
        round2 += allowance * allowance;
      }
    }
  }
  if (!isfinite(residual2) || !isfinite(field2) || !isfinite(round2))
    residual2 = field2 = round2 = INFINITY;
  maxima[0][threadIdx.x] = residual2;
  maxima[1][threadIdx.x] = field2;
  maxima[2][threadIdx.x] = round2;
  __syncthreads();
  for (int stride = BLOCKDIM / 2; stride; stride /= 2) {
    if (threadIdx.x < stride)
      for (int k = 0; k < 3; ++k)
        maxima[k][threadIdx.x] = fmax(maxima[k][threadIdx.x], maxima[k][threadIdx.x + stride]);
    __syncthreads();
  }
  if (!threadIdx.x)
    for (int k = 0; k < 3; ++k) blocks[3 * blockIdx.x + k] = maxima[k][0];
}

__global__ void k_audit(CuField prediction, CuField exact, double* blocks, int first, int count) {
  __shared__ double maxima[2][BLOCKDIM];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  double error2 = 0, scale2 = 0;
  if (i < count && exact.cellInGeometry(first + i)) {
    for (int c = 0; c < 3; ++c) {
      const double B = exact.valueAt(first + i, c);
      const double d = double(prediction.valueAt(first + i, c)) - B;
      error2 += d*d; scale2 += B*B;
    }
  }
  if (!isfinite(error2) || !isfinite(scale2)) error2 = scale2 = INFINITY;
  maxima[0][threadIdx.x] = error2; maxima[1][threadIdx.x] = scale2;
  __syncthreads();
  for (int stride = BLOCKDIM / 2; stride; stride /= 2) {
    if (threadIdx.x < stride)
      for (int k = 0; k < 2; ++k)
        maxima[k][threadIdx.x] = fmax(maxima[k][threadIdx.x], maxima[k][threadIdx.x + stride]);
    __syncthreads();
  }
  if (!threadIdx.x)
    for (int k = 0; k < 2; ++k) blocks[2 * blockIdx.x + k] = maxima[k][0];
}
}  // namespace

void DemagSubspace::reduce(double* data, int count, MPI_Op operation) {
  const auto& session = magnet_->world()->session();
  if (session.multiGpuEnabled()) {
    const int result = MPI_Allreduce(MPI_IN_PLACE, data, count, MPI_DOUBLE,
                                     operation, session.communicator());
    if (result != MPI_SUCCESS) session.abort(result);
  }
}

DemagSubspace::DemagSubspace(const Ferromagnet* magnet, bool localOnly, real3 self,
                             double atol, double rtol)
    : magnet_(magnet), localOnly_(localOnly),
      slab_(magnet->grid().size().x, magnet->grid().size().y, magnet->grid().size().z,
            magnet->world()->session().rank(), magnet->world()->session().size()),
      self_(self), atol_(atol), rtol_(rtol),
      responseMargin_(sizeof(real) == 4 ? 1e-7 : 1e-12) {
  if (magnet_->grid().ncells() > std::numeric_limits<int>::max() / 3)
    throw std::overflow_error("Subspace vector exceeds supported launch size");
  const char* flag = std::getenv("MUMAXPLUS_SUBSPACE_AUDIT");
  double audit = flag && std::strcmp(flag, "0") != 0;
  if (const char* value = std::getenv("MUMAXPLUS_SUBSPACE_RESPONSE_MARGIN")) {
    char* end;
    responseMargin_ = std::strtod(value, &end);
    if (end == value || *end || !std::isfinite(responseMargin_) || responseMargin_ < 0)
      responseMargin_ = INFINITY;
  }
  reduce(&responseMargin_, 1, MPI_MAX);
  reduce(&audit, 1, MPI_MAX);
  if (!std::isfinite(responseMargin_)) throw std::invalid_argument("Invalid subspace response margin");
  audit_ = audit != 0;
  const auto& kernel = magnet_->getStrayField(magnet_)->kernel().field();
  const int blocks = (kernel.grid().ncells() - 1) / BLOCKDIM + 1;
  blocks_.allocate(blocks);
  cudaLaunch(kernel.grid().ncells(), k_kernelBound, kernel.cu(), magnet_->grid().size(), blocks_.get());
  const auto sums = blocks_.getData();
  for (double value : sums) constant_ += value;
  constant_ *= 1 + 128 * std::numeric_limits<double>::epsilon();
  reduce(&constant_, 1, MPI_MAX);
}

Field DemagSubspace::exact() {
  if (activeStepTimings) ++stepTimings().demagExact;
  return localOnly_ ? magnet_->getStrayField(magnet_)->evalLocalSlab() : evalDemagField(magnet_);
}

void DemagSubspace::saveReference(const Field& field) {
  size_ = 0;
  primed_ = true;
  reference_.allocate(size_t(3) * slab_.localCells);
  referenceField_.allocate(reference_.size());
  if (slab_.localCells)
    cudaLaunchAsync(slab_.localCells, k_saveSource, reference_.get(), referenceField_.get(),
                    magnet_->magnetization()->field().cu(), magnet_->msat.cu(), field.cu(), self_,
                    static_cast<const double*>(nullptr), static_cast<const double*>(nullptr),
                    slab_.firstCell, slab_.localCells);
}

std::array<double, 6> DemagSubspace::project(const double* vector, bool norm) {
  std::array<double, 6> weights{};
  const int columns = norm ? 1 : size_;
  if (!columns) return weights;
  Basis basis;
  basis.size = size_;
  for (int k = 0; k < size_; ++k) basis.source[k] = patterns_[k].get();
  const int blocks = (slab_.localCells + BLOCKDIM - 1) / BLOCKDIM;
  blocks_.allocate(size_t(6) * blocks);
  if (blocks)
    cudaLaunch(slab_.localCells, k_project, blocks_.get(), magnet_->magnetization()->field().cu(),
               magnet_->msat.cu(), static_cast<const double*>(reference_.get()), vector,
               basis, norm, slab_.firstCell, slab_.localCells);
  const auto partial = blocks_.getData();
  for (int block = 0; block < blocks; ++block)
    for (int k = 0; k < columns; ++k) weights[k] += partial[6 * block + k];
  reduce(weights.data(), columns, MPI_SUM);
  return weights;
}

void DemagSubspace::extend(const Field& exactField) {
  // A full basis restarts at the current exact state; no dense basis rotations.
  if (size_ == 6) { saveReference(exactField); return; }
  const size_t count = size_t(3) * slab_.localCells;
  work_.allocate(count); workField_.allocate(count);
  if (slab_.localCells)
    cudaLaunchAsync(slab_.localCells, k_saveSource, work_.get(), workField_.get(),
                    magnet_->magnetization()->field().cu(), magnet_->msat.cu(), exactField.cu(),
                    self_, static_cast<const double*>(reference_.get()),
                    static_cast<const double*>(referenceField_.get()), slab_.firstCell, slab_.localCells);
  double uncertainty = 2 * responseMargin_;
  // Reorthogonalize the source AND its response with the same coefficients.
  for (int pass = 0; pass < 2; ++pass) {
    const auto weights = project(work_.get());
    Basis basis;
    basis.size = size_;
    for (int k = 0; k < size_; ++k) {
      basis.source[k] = patterns_[k].get(); basis.field[k] = responses_[k].get();
      basis.weights[k] = weights[k];
      uncertainty += std::abs(weights[k]) * uncertainties_[k];
    }
    if (count && size_)
      cudaLaunchAsync(int(count), k_subtractBasis, work_.get(), workField_.get(), basis, count);
  }
  const double norm = std::sqrt(project(work_.get(), true)[0]);
  if (!std::isfinite(norm) || norm <= 1e-8) return;
  if (count) cudaLaunchAsync(int(count), k_normalizeBasis, work_.get(), workField_.get(), 1 / norm, count);
  patterns_[size_] = std::move(work_); responses_[size_] = std::move(workField_);
  uncertainties_[size_++] = uncertainty / norm;
}

Field DemagSubspace::eval() {
  auto& solver = magnet_->world()->timesolver();
  ++solver.demagStats.checks;
  if (activeStepTimings) ++stepTimings().demagChecks;
  if (!primed_) {
    Field field = exact();
    saveReference(field);
    return field;
  }
  StepCheckpoint checkpoint;
  const auto weights = project(nullptr);
  Basis basis;
  basis.size = size_;
  double uncertainty = responseMargin_;
  for (int k = 0; k < size_; ++k) {
    basis.source[k] = patterns_[k].get(); basis.field[k] = responses_[k].get();
    basis.weights[k] = weights[k];
    uncertainty += std::abs(weights[k]) * uncertainties_[k];
  }
  stepTimings().demagHistory += checkpoint();
  Field predicted(magnet_->system(), 3);
  const int blocks = (slab_.localCells + BLOCKDIM - 1) / BLOCKDIM;
  blocks_.allocate(size_t(3) * blocks);
  if (blocks)
    cudaLaunch(slab_.localCells, k_reconstruct, predicted.cu(), magnet_->magnetization()->field().cu(),
               magnet_->msat.cu(), self_, static_cast<const double*>(reference_.get()),
               static_cast<const double*>(referenceField_.get()), basis,
               constant_, blocks_.get(), slab_.firstCell, slab_.localCells);
  const auto partial = blocks_.getData();
  double maxima[3]{};
  for (int block = 0; block < blocks; ++block)
    for (int k = 0; k < 3; ++k) maxima[k] = std::max(maxima[k], partial[3 * block + k]);
  reduce(maxima, 3, MPI_MAX);
  const double delta = constant_ * std::sqrt(maxima[0]) + std::sqrt(maxima[2]) + uncertainty;
  const double limit = atol_ + rtol_ * std::sqrt(maxima[1]);
  const bool accepted = std::isfinite(delta) && std::isfinite(limit) && (1 + rtol_) * delta <= limit;
  stepTimings().demagPredict += checkpoint();
  if (!accepted) {
    Field field = exact();
    extend(field);
    stepTimings().demagHistory += checkpoint();
    return field;
  }
  if (audit_) {
    Field field = exact();
    blocks_.allocate(size_t(2) * blocks);
    if (blocks) cudaLaunch(slab_.localCells, k_audit, predicted.cu(), field.cu(), blocks_.get(),
                           slab_.firstCell, slab_.localCells);
    const auto errors = blocks_.getData();
    double maxima[2]{};
    for (int block = 0; block < blocks; ++block)
      for (int k = 0; k < 2; ++k) maxima[k] = std::max(maxima[k], errors[2 * block + k]);
    reduce(maxima, 2, MPI_MAX);
    if (std::sqrt(maxima[0]) > delta || std::sqrt(maxima[0]) > atol_ + rtol_ * std::sqrt(maxima[1])) {
      ++solver.demagStats.retries;
      if (activeStepTimings) ++stepTimings().demagRetries;
      saveReference(field);
      return field;
    }
  }
  ++solver.demagStats.predicted;
  if (activeStepTimings) ++stepTimings().demagPredicted;
  const auto& session = magnet_->world()->session();
  if (!localOnly_ && session.multiGpuEnabled()) gatherSlab(predicted, slab_, session);
  return predicted;
}
