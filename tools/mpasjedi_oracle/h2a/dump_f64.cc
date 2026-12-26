// LD_PRELOAD shim for the H2a oracle dumps: IODA writes H(x) and UFO's GOMsaver writes GeoVaLs
// as binary32 (ioda ObsSpace::put_db(double) converts to float; ufo_geovals_write_netcdf uses
// nf90_float).  This shim interposes ioda::ObsVector::save and ufo::GeoVaLs::write, writes the
// binary64 values next to the normal output, then calls the original.  Nothing in MPAS-JEDI is
// patched or rebuilt.  Output (WOOF_F64_DIR, default "."):
//   obsvec_<obs space>_<name>.f64   text header "nlocs nvars\n<var> ...\n", then nlocs*nvars
//                                   doubles, location-major (ioda ObsVector order)
//   <GOMsaver filename>.f64         per variable: header "<var> <nlevs> <nlocs>\n", then
//                                   nlocs*nlevs doubles (GeoVaLs order, location-major)
//   bary.f64                        oops::GeometryData::containingTriangleAndBarycentricCoords,
//                                   one record of 9 doubles per call: lat, lon, the 3 node
//                                   indices (0-based), the 3 barycentric weights, found (0/1)
#include <dlfcn.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "eckit/config/Configuration.h"
#include "ioda/ObsSpace.h"
#include "ioda/ObsVector.h"
#include "oops/base/GeometryData.h"
#include "ufo/GeoVaLs.h"

namespace {
std::string outdir() {
  const char *d = std::getenv("WOOF_F64_DIR");
  return d ? std::string(d) : std::string(".");
}
std::string clean(std::string s) {
  for (char &c : s) if (c == ' ' || c == '/' || c == ',') c = '_';
  return s;
}
}  // namespace

namespace ioda {
void ObsVector::save(const std::string &name) const {
  const std::string fn = outdir() + "/obsvec_" + clean(obstype()) + "_" + clean(name) + ".f64";
  if (FILE *f = std::fopen(fn.c_str(), "wb")) {
    std::fprintf(f, "%zu %zu\n", nlocs(), nvars());
    for (const auto &v : varnames().variables()) std::fprintf(f, "%s ", v.c_str());
    std::fprintf(f, "\n");
    std::vector<double> vals(nlocs() * nvars());
    for (size_t i = 0; i < vals.size(); ++i) vals[i] = (*this)[i];
    std::fwrite(vals.data(), sizeof(double), vals.size(), f);
    std::fclose(f);
  }
  using fn_t = void (*)(const ObsVector *, const std::string &);
  static fn_t orig = reinterpret_cast<fn_t>(
      dlsym(RTLD_NEXT, "_ZNK4ioda9ObsVector4saveERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE"));
  if (orig) orig(this, name);
}
}  // namespace ioda

namespace ufo {
void GeoVaLs::write(const eckit::Configuration &config) const {
  const std::string fn = config.getString("filename") + ".f64";
  if (FILE *f = std::fopen(fn.c_str(), "wb")) {
    for (const auto &var : getVars()) {
      const size_t nlev = nlevs(var);
      std::fprintf(f, "%s %zu %zu\n", var.name().c_str(), nlev, nlocs());
      std::vector<double> col(nlev);
      for (size_t jl = 0; jl < nlocs(); ++jl) {
        getAtLocation(col, var, static_cast<int>(jl));
        std::fwrite(col.data(), sizeof(double), nlev, f);
      }
    }
    std::fclose(f);
  }
  using fn_t = void (*)(const GeoVaLs *, const eckit::Configuration &);
  static fn_t orig = reinterpret_cast<fn_t>(
      dlsym(RTLD_NEXT, "_ZNK3ufo7GeoVaLs5writeERKN5eckit13ConfigurationE"));
  if (orig) orig(this, config);
}
}  // namespace ufo

namespace oops {
bool GeometryData::containingTriangleAndBarycentricCoords(const double lat, const double lon,
    std::array<int, 3> &indices, std::array<double, 3> &baryCoords) const {
  using fn_t = bool (*)(const GeometryData *, double, double, std::array<int, 3> &, std::array<double, 3> &);
  static fn_t orig = reinterpret_cast<fn_t>(dlsym(RTLD_NEXT,
      "_ZNK4oops12GeometryData38containingTriangleAndBarycentricCoordsEddRSt5arrayIiLm3EERS1_IdLm3EE"));
  const bool ok = orig(this, lat, lon, indices, baryCoords);
  static FILE *f = std::fopen((outdir() + "/bary.f64").c_str(), "wb");
  if (f) {
    const double rec[9] = {lat, lon, double(indices[0]), double(indices[1]), double(indices[2]),
                           baryCoords[0], baryCoords[1], baryCoords[2], ok ? 1.0 : 0.0};
    std::fwrite(rec, sizeof(double), 9, f);
    std::fflush(f);
  }
  return ok;
}
}  // namespace oops
