// LD_PRELOAD shim for the H6 oracle dumps (FGAT): MPAS-JEDI's variational application does not
// write the nonlinear trajectory it computes H(x) on, so this shim interposes
// mpas::Model::initialize and mpas::Model::step, calls the original, then (when WOOF_TRAJ_DIR is
// set) copies the state to an ATLAS fieldset (mpas::State::toFieldSet, read-only; owned cells,
// levels top-down as JEDI stores them) and writes it in binary64:
//   $WOOF_TRAJ_DIR/traj<run>.<YYYY-MM-DDTHH:MM:SSZ>.f64
//   per field: a text header "<name> <npoints> <nlevels>\n", then npoints*nlevels doubles,
//   point-major (point 0's levels top-down, then point 1's, ...).  Edge fields (u) come out as
//   garbage on the cell function space and are to be ignored.
// <run> counts the forecasts (1 = the first outer loop's trajectory, ...); the window-start state
// is written by initialize, each later step's state by step.  Writing the state through its MPAS
// stream instead (mpas::State::write) is not used: it copies the state back into the model's
// pools and moved 3dfgat's Jo in the fifth digit.  Nothing in MPAS-JEDI is patched or rebuilt;
// dump_h6.sh checks that the test channel is byte-identical with and without the shim.
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "atlas/array.h"
#include "atlas/field.h"
#include "mpasjedi/Model/Model.h"
#include "mpasjedi/State/State.h"

namespace {
int run = 0;
void dump(const mpas::State &xx) {
  const char *d = std::getenv("WOOF_TRAJ_DIR");
  if (!d) return;
  const std::string fn = std::string(d) + "/traj" + std::to_string(run) + "." + xx.validTime().toString() + ".f64";
  atlas::FieldSet fset;
  xx.toFieldSet(fset);
  FILE *f = std::fopen(fn.c_str(), "wb");
  if (!f) return;
  for (const auto &field : fset) {
    const auto view = atlas::array::make_view<double, 2>(field);
    const size_t np = view.shape(0), nl = view.shape(1);
    std::fprintf(f, "%s %zu %zu\n", field.name().c_str(), np, nl);
    std::vector<double> buf(np * nl);
    for (size_t i = 0; i < np; ++i)
      for (size_t j = 0; j < nl; ++j) buf[i * nl + j] = view(i, j);
    std::fwrite(buf.data(), sizeof(double), buf.size(), f);
  }
  std::fclose(f);
}
}  // namespace

namespace mpas {
void Model::initialize(State &xx) const {
  using fn_t = void (*)(const Model *, State &);
  static fn_t orig = reinterpret_cast<fn_t>(dlsym(RTLD_NEXT, "_ZNK4mpas5Model10initializeERNS_5StateE"));
  orig(this, xx);
  ++run;
  dump(xx);
}

void Model::step(State &xx, const ModelBias &bias) const {
  using fn_t = void (*)(const Model *, State &, const ModelBias &);
  static fn_t orig = reinterpret_cast<fn_t>(
      dlsym(RTLD_NEXT, "_ZNK4mpas5Model4stepERNS_5StateERKNS_9ModelBiasE"));
  orig(this, xx, bias);
  dump(xx);
}
}  // namespace mpas
