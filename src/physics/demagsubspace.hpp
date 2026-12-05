#pragma once

#include <array>
#include <mpi.h>

#include "field.hpp"
#include "physicalslab.hpp"

class Ferromagnet;

// Experimental source-space predictor. Buffers contain only owned physical cells.
class DemagSubspace {
 public:
  DemagSubspace(const Ferromagnet*, bool localOnly, real3 self,
                double atol, double rtol);
  Field eval();
  void reset() { primed_ = false; size_ = 0; }

 private:
  Field exact();
  void saveReference(const Field&);
  void extend(const Field&);
  std::array<double, 6> project(const double* vector, bool norm = false);
  void reduce(double*, int, MPI_Op);

  const Ferromagnet* magnet_;
  bool localOnly_, primed_ = false, audit_ = false;
  PhysicalSlab slab_;
  real3 self_;
  double atol_, rtol_, constant_ = 0, responseMargin_;
  int size_ = 0;
  std::array<GpuBuffer<double>, 6> patterns_, responses_;
  std::array<double, 6> uncertainties_{};
  GpuBuffer<double> reference_, referenceField_, work_, workField_, blocks_;
};
