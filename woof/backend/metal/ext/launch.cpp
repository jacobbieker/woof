// In-place launch of a translated CUDA kernel on MLX's Metal stream.
//
// mx.fast.metal_kernel allocates every output fresh, so a kernel that writes
// only some elements of a buffer leaves the rest undefined.  CUDA kernels
// mutate their pointer arguments in place, and woof's launchers depend on
// it.  LaunchTranslated is one MLX primitive that encodes a pipeline built
// from runtime MSL source, binds each pointer parameter at its byte offset,
// and makes every writable buffer's output share the input's storage
// (copy_shared_buffer), so unwritten words keep their values.
//
// Binding: a buffer goes to a Metal slot, or (past the 31-slot limit) into
// an argument table of GPU addresses; scalars arrive packed in blobs.
//
// Ordering: the output arrays depend on the inputs, so MLX schedules the
// launch after every producer of its buffers.  A lazy reader of an input's
// OLD value that is not an ancestor could run after the write;
// woof.backend.metal.runtime evaluates such readers before launching.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/optional.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <memory>
#include <cctype>
#include <chrono>
#include <unistd.h>
#include <sys/sysctl.h>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <unordered_set>
#include <unordered_map>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "mlx/array.h"
// MLX 0.32.5 renamed mlx/backend/common/metal_kernel.h to custom_kernel.h
// (its CompileOptions/MathMode moved into mlx::core::fast); this file uses
// neither, only the header's place in the include order.
#if __has_include("mlx/backend/common/custom_kernel.h")
#include "mlx/backend/common/custom_kernel.h"
#else
#include "mlx/backend/common/metal_kernel.h"
#endif
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

namespace nb = nanobind;
namespace mx = mlx::core;

// Pipelines built here, not by MLX's Device::get_kernel, so their
// descriptor is ours to set.  maxCallStackDepth stays Metal's default of 1:
// a deeper declared depth reserves stack per thread for every level, and the
// spectral-bin microphysics (fast_sbm) then exceeds the available stack.
// (Raising it did not cure the out-of-line call fault that inlining does;
// see translate.inline_pointer_functions.)
constexpr NS::UInteger kCallStackDepth = 1;

// WOOF_METAL_COMPILE_LOG=1: each library and pipeline build's seconds on
// stderr (where a cold unit's compile time goes).
static void compile_log(const char* what, const std::string& name,
                        std::chrono::steady_clock::time_point began) {
  static const bool on = std::getenv("WOOF_METAL_COMPILE_LOG") != nullptr;
  if (!on) return;
  double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
  std::fprintf(stderr, "[woof.metal] %s %s %.2f s\n", what, name.c_str(), seconds);
}

// WOOF_METAL_GPU_TIMES (set): each launch's GPU seconds, summed per kernel
// (gpu_times()).  A launch is evaluated in a command buffer of its own
// (woof.backend.facade: rebind_written), so the buffer's GPU interval is
// the kernel's; two launches sharing a buffer would each count it whole.
// That buffer also holds every lazy MLX operation the launch's inputs still
// waited on (a facade write's right-hand side), and its interval runs from
// the GPU's start of the buffer, so it can include waiting on the fences of
// work still in flight.
//
// WOOF_METAL_GPU_TIMES_ISOLATE (set, not 0; with WOOF_METAL_GPU_TIMES): a
// profiling mode that attributes each interval to one thing
// (woof.backend.facade: rebind_written).  Every earlier GPU operation is
// finished; a launch's lazy input work is evaluated in a command buffer of its
// own, counted under "mlx<" + the launch's key (only the first buffer, if it
// spans several), and finished; the launch then runs alone and is finished
// before the host goes on.  The key is the kernel's name, plus "@" and the
// label set_gpu_label() set when the launch was made (the facade's writes set
// their Python call site).  Words are unchanged; the host waits on every
// launch, so wall time is not the production wall time.
static const bool g_gpu_times = std::getenv("WOOF_METAL_GPU_TIMES") != nullptr;
static bool isolate_requested() {
  const char* v = std::getenv("WOOF_METAL_GPU_TIMES_ISOLATE");
  return v != nullptr && *v != '\0' && std::string(v) != "0";
}
static const bool g_isolate = g_gpu_times && isolate_requested();
struct GpuTime {
  uint64_t launches = 0;
  double seconds = 0.0;
  double min_seconds = 0.0;
  double max_seconds = 0.0;
};
// Never destroyed: a command buffer can complete while the process exits,
// after static destructors ran, and its handler still takes the lock.
static std::mutex& g_gpu_times_mutex = *new std::mutex;
static std::unordered_map<std::string, GpuTime>& g_gpu_time_totals =
    *new std::unordered_map<std::string, GpuTime>;
// Per calling thread: set_gpu_label and the launch it labels run on one
// thread, so free-threaded callers (no GIL) neither race on it nor key their
// launches by another thread's label.
static thread_local std::string g_gpu_label;

static void count_gpu_time(const std::string& key, double seconds) {
  std::lock_guard<std::mutex> lock(g_gpu_times_mutex);
  auto& total = g_gpu_time_totals[key];
  if (total.launches == 0 || seconds < total.min_seconds) total.min_seconds = seconds;
  if (seconds > total.max_seconds) total.max_seconds = seconds;
  total.launches += 1;
  total.seconds += seconds;
}

// The union of the timed buffers' GPU intervals (gpu_busy()): the time the
// GPU spent on this process's timed work, overlaps counted once.  Intervals
// are kept and merged; past a cap, merged spans that ended over a second
// before the latest end are folded into a total (buffers complete within
// milliseconds of each other, so no later interval reaches back to them).
struct GpuBusy {
  std::vector<std::pair<double, double>> spans;
  double folded = 0.0, first = 0.0, last = 0.0;
  size_t buffers = 0;
};
static GpuBusy& g_gpu_busy = *new GpuBusy;

static void merge_spans(std::vector<std::pair<double, double>>& spans) {
  std::sort(spans.begin(), spans.end());
  size_t w = 0;
  for (size_t r = 0; r < spans.size(); ++r) {
    if (w > 0 && spans[r].first <= spans[w - 1].second) {
      spans[w - 1].second = std::max(spans[w - 1].second, spans[r].second);
    } else {
      spans[w++] = spans[r];
    }
  }
  spans.resize(w);
}

static void add_busy(double start, double end) {
  auto& b = g_gpu_busy;
  if (end <= start) return;
  b.first = b.buffers ? std::min(b.first, start) : start;
  b.last = b.buffers ? std::max(b.last, end) : end;
  b.buffers += 1;
  b.spans.emplace_back(start, end);
  if (b.spans.size() < (1u << 20)) return;
  merge_spans(b.spans);
  size_t keep = 0;
  for (const auto& [lo, hi] : b.spans) {
    if (hi < b.last - 1.0) {
      b.folded += hi - lo;
    } else {
      b.spans[keep++] = {lo, hi};
    }
  }
  b.spans.resize(keep);
}

static void time_command_buffer(MTL::CommandBuffer* buffer, const std::string& key) {
  buffer->addCompletedHandler([key](MTL::CommandBuffer* done) {
    double start = done->GPUStartTime(), end = done->GPUEndTime();
    count_gpu_time(key, end - start);
    std::lock_guard<std::mutex> lock(g_gpu_times_mutex);
    add_busy(start, end);
  });
}

static MTL::CompileOptions* compile_options(int math_mode) {
  auto* options = MTL::CompileOptions::alloc()->init();
  if (__builtin_available(macOS 15, *)) {
    options->setMathMode(math_mode == 2 ? MTL::MathModeFast : math_mode == 1 ? MTL::MathModeRelaxed
                                                                            : MTL::MathModeSafe);
    options->setLanguageVersion(MTL::LanguageVersion3_2);
  } else {
    options->setFastMathEnabled(math_mode == 2);
    options->setLanguageVersion(MTL::LanguageVersion3_1);
  }
  return options;
}

// Compiled libraries persist across processes as serialized Metal dynamic
// libraries, one per unit under the directory set_library_dir names
// (woof.backend.metal.ext; empty: none).  woof.backend.metal.dylib cuts a
// unit into a body (the whole unit, kernels as ordinary functions behind
// exported wrappers) and a thin library of forwarding kernels.  The body is
// compiled once as a dynamic library and written to disk; a later process
// loads it in milliseconds and compiles only the thin library against it,
// where it used to compile the whole unit whenever the OS shader cache had
// lost it.  A unit with no split, or whose body does not build, is compiled
// whole as before.
// The library and archive directories are set from Python (ext.load) while
// prefetch threads may already compile without the GIL; read them as copies.
// What a compile touches is never destroyed: a prefetch thread's compile can
// still run while the process exits (stop_building).
static std::mutex& g_dirs_mutex = *new std::mutex;
static std::string& g_library_dir = *new std::string;
static std::string& g_archive_dir = *new std::string;
static std::string library_dir() {
  std::lock_guard<std::mutex> lock(g_dirs_mutex);
  return g_library_dir;
}
static std::string archive_dir() {
  std::lock_guard<std::mutex> lock(g_dirs_mutex);
  return g_archive_dir;
}
static void set_dir(std::string& dir, const std::string& path) {
  std::lock_guard<std::mutex> lock(g_dirs_mutex);
  dir = path;
}
static std::mutex& g_split_mutex = *new std::mutex;
static auto& g_splits = *new std::unordered_map<std::string, std::pair<std::string, std::string>>;
static auto& g_dylibs = *new std::unordered_map<std::string, NS::SharedPtr<MTL::DynamicLibrary>>;

// The device compiles use, kept past MLX's own teardown.
static MTL::Device* compile_device() {
  static MTL::Device* device = mx::metal::device(mx::Device::gpu).mtl_device()->retain();
  return device;
}

static std::string device_tag(MTL::Device* device) {
  std::string tag = "gpu";
  if (__builtin_available(macOS 14, *)) {
    if (device->architecture() != nullptr) tag = device->architecture()->name()->utf8String();
  }
  char build[64] = {0};
  size_t size = sizeof(build) - 1;
  if (sysctlbyname("kern.osversion", build, &size, nullptr, 0) == 0) tag += std::string("-") + build;
  for (auto& c : tag) {
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.')) c = '_';
  }
  return tag;
}

// A cache file's name for a key: the key's safe characters, and past 120 of
// them the first 96 plus a 64-bit FNV-1a digest of the whole key.  A unit
// with many integer defines has a key of hundreds of characters (SSiB with
// its eight table digests: 290), and a name past the file system's 255-byte
// limit made -[MTLBinaryArchive serializeToURL:] crash the process (SIGSEGV
// in objc_retain inside airntSerializeToURL) instead of failing.
static std::string file_stem(const std::string& key) {
  std::string name = key;
  for (auto& c : name) {
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-' || c == '.')) c = '_';
  }
  if (name.size() <= 120) return name;
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : key) { h ^= c; h *= 1099511628211ull; }
  char digest[17];
  std::snprintf(digest, sizeof(digest), "%016llx", static_cast<unsigned long long>(h));
  return name.substr(0, 96) + "-" + digest;
}

static std::string library_path(MTL::Device* device, const std::string& library_key) {
  return library_dir() + "/" + file_stem(library_key) + "." + device_tag(device) + ".metallib";
}

// The unit's body as a dynamic library: loaded from disk, or built and
// written there.  nullptr: its body did not build (the unit is compiled whole).
static MTL::DynamicLibrary* dynamic_library_for(MTL::Device* device, const std::string& library_key,
                                                const std::string& body, int math_mode) {
  std::string path = library_path(device, library_key);
  NS::Error* error = nullptr;
  auto began = std::chrono::steady_clock::now();
  if (access(path.c_str(), R_OK) == 0) {
    auto* url = NS::URL::fileURLWithPath(NS::String::string(path.c_str(), NS::UTF8StringEncoding));
    auto* stored = device->newDynamicLibrary(url, &error);
    if (stored != nullptr) {
      compile_log("dynamic library (disk)", library_key.substr(0, 40), began);
      return stored;
    }
  }
  // a unit whose body did not make a dynamic library once is compiled whole
  // from then on: the attempt can cost as much as the whole compile
  std::string refused = path + ".refused";
  if (access(refused.c_str(), R_OK) == 0) return nullptr;
  auto* options = compile_options(math_mode);
  options->setLibraryType(MTL::LibraryTypeDynamic);
  // the install name is where the library lives: the thin library links by it
  options->setInstallName(NS::String::string(path.c_str(), NS::UTF8StringEncoding));
  error = nullptr;
  auto* lib = device->newLibrary(NS::String::string(body.c_str(), NS::UTF8StringEncoding), options, &error);
  options->release();
  auto refuse = [&](const char* what) {
    std::string why = error ? error->localizedDescription()->utf8String() : "unknown error";
    compile_log(what, library_key.substr(0, 40) + ": " + why.substr(0, 400), began);
    if (FILE* f = std::fopen(refused.c_str(), "w")) {
      std::fprintf(f, "%s: %s\n", what, why.c_str());
      std::fclose(f);
    }
  };
  if (lib == nullptr) {
    refuse("dynamic library: the body did not compile");
    return nullptr;
  }
  auto* dynamic = device->newDynamicLibrary(lib, &error);
  lib->release();
  if (dynamic == nullptr) {
    refuse("dynamic library: not made");
    return nullptr;
  }
  // per process: xdist workers and their subprocesses build the same unit at once
  std::string partial = path + "." + std::to_string(getpid()) + ".partial";
  auto* partial_url = NS::URL::fileURLWithPath(NS::String::string(partial.c_str(), NS::UTF8StringEncoding));
  if (dynamic->serializeToURL(partial_url, &error)) std::rename(partial.c_str(), path.c_str());
  compile_log("dynamic library (built)", library_key.substr(0, 40), began);
  return dynamic;
}

static MTL::DynamicLibrary* dynamic_library_of(const std::string& library_key) {
  std::lock_guard<std::mutex> lock(g_split_mutex);
  auto it = g_dylibs.find(library_key);
  return it == g_dylibs.end() ? nullptr : it->second.get();
}

// A cache whose entries are each built once, and different entries in
// parallel: a unit's library or pipeline compiles under its own lock, not one
// lock for all, so the compile prefetch (woof.backend.metal.prefetch) builds
// many units at once while the forecast waits only for the one it needs.
template <typename T>
struct BuildCache {
  struct Slot {
    std::mutex building;
    std::atomic<T*> ready{nullptr};
    NS::SharedPtr<T> held;
  };
  std::mutex mutex;
  std::unordered_map<std::string, std::shared_ptr<Slot>> slots;
  std::shared_ptr<Slot> slot(const std::string& key) {
    std::lock_guard<std::mutex> lock(mutex);
    auto& found = slots[key];
    if (!found) found = std::make_shared<Slot>();
    return found;
  }
};

// Libraries built here too, beside the pipelines: one cache, our options.
// (LibraryOptimizationLevelSize was measured slower to compile: nssl2's
// fused unit took 991 s against 772 s at the default level.)
static MTL::Library* library_for(const std::string& library_key, const std::string& source, int math_mode) {
  static auto& cache = *new BuildCache<MTL::Library>;
  auto slot = cache.slot(library_key);
  if (auto* ready = slot->ready.load()) return ready;
  std::lock_guard<std::mutex> lock(slot->building);
  if (auto* ready = slot->ready.load()) return ready;
  if (source.empty()) {
    // a launch names a library its module built; it carries no source
    throw std::runtime_error("[woof.backend.metal] no library built for " + library_key);
  }
  auto pool = NS::AutoreleasePool::alloc()->init();
  auto* device = compile_device();
  std::pair<std::string, std::string> split;
  {
    std::lock_guard<std::mutex> split_lock(g_split_mutex);
    auto found = g_splits.find(library_key);
    if (found != g_splits.end() && !library_dir().empty()) split = found->second;
  }
  if (!split.first.empty()) {
    auto* dynamic = dynamic_library_for(device, library_key, split.first, math_mode);
    if (dynamic != nullptr) {
      auto* options = compile_options(math_mode);
      options->setLibraries(NS::Array::array(dynamic));
      NS::Error* error = nullptr;
      auto began = std::chrono::steady_clock::now();
      auto* thin = device->newLibrary(NS::String::string(split.second.c_str(), NS::UTF8StringEncoding),
                                      options, &error);
      options->release();
      compile_log("library (thin)", library_key.substr(0, 40), began);
      if (thin != nullptr) {
        {
          std::lock_guard<std::mutex> split_lock(g_split_mutex);
          g_dylibs.emplace(library_key, NS::TransferPtr(dynamic));
        }
        pool->release();
        slot->held = NS::TransferPtr(thin);
        slot->ready.store(thin);
        return thin;
      }
      dynamic->release();
    }
  }
  auto* options = compile_options(math_mode);
  NS::Error* error = nullptr;
  auto began = std::chrono::steady_clock::now();
  auto* lib = device->newLibrary(
      NS::String::string(source.c_str(), NS::UTF8StringEncoding), options, &error);
  compile_log("library", library_key.substr(0, 40), began);
  options->release();
  if (lib == nullptr) {
    std::string what = error ? error->localizedDescription()->utf8String() : "unknown error";
    pool->release();
    throw std::runtime_error("[metal::Device] Unable to build metal library from source\n" + what);
  }
  pool->release();
  slot->held = NS::TransferPtr(lib);
  slot->ready.store(lib);
  return lib;
}

// Built pipelines persist across processes in Metal binary archives, one
// per (library, kernel) under the directory set_pipeline_archive_dir names
// (woof.backend.metal.ext; empty: none).  The OS shader cache does not keep
// the largest pipelines: CLM lake's step kernel compiled again from scratch
// hours after its first build.  A cold pipeline is compiled once, into a
// fresh archive (addComputePipelineFunctions), which is written to disk and
// then supplies the pipeline itself (FailOnBinaryArchiveMiss).
static std::string archive_path(const std::string& library_key, const std::string& kernel) {
  return archive_dir() + "/" + file_stem(library_key + "__" + kernel) + ".metalarchive";
}

// One archive written at a time per process: the compile prefetch builds
// pipelines on several threads, and Metal's archive serializer is not
// documented as reentrant.
static std::mutex& g_serialize_mutex = *new std::mutex;

static MTL::BinaryArchive* open_archive(MTL::Device* device, const std::string& path) {
  auto* desc = MTL::BinaryArchiveDescriptor::alloc()->init();
  if (!path.empty()) desc->setUrl(NS::URL::fileURLWithPath(NS::String::string(path.c_str(), NS::UTF8StringEncoding)));
  NS::Error* error = nullptr;
  auto* archive = device->newBinaryArchive(desc, &error);
  desc->release();
  return archive;
}

static MTL::ComputePipelineState* pipeline_from(MTL::Device* device, MTL::ComputePipelineDescriptor* desc,
                                                MTL::BinaryArchive* archive) {
  desc->setBinaryArchives(NS::Array::array(archive));
  NS::Error* error = nullptr;
  auto* state = device->newComputePipelineState(desc, MTL::PipelineOptionFailOnBinaryArchiveMiss,
                                                nullptr, &error);
  desc->setBinaryArchives(nullptr);
  return state;
}

static MTL::ComputePipelineState* pipeline_for(MTL::Library* lib, const std::string& library_key,
                                               const std::string& kernel) {
  static auto& cache = *new BuildCache<MTL::ComputePipelineState>;
  auto slot = cache.slot(library_key + "\x1f" + kernel);
  if (auto* ready = slot->ready.load()) return ready;
  std::lock_guard<std::mutex> lock(slot->building);
  if (auto* ready = slot->ready.load()) return ready;
  auto pool = NS::AutoreleasePool::alloc()->init();
  auto* device = compile_device();
  auto* fn = lib->newFunction(NS::String::string(kernel.c_str(), NS::UTF8StringEncoding));
  if (fn == nullptr) {
    pool->release();
    throw std::runtime_error("[woof.backend.metal] no kernel " + kernel + " in its library");
  }
  auto* desc = MTL::ComputePipelineDescriptor::alloc()->init();
  desc->setComputeFunction(fn);
  desc->setMaxCallStackDepth(kCallStackDepth);
  // a thin library's kernels call into the unit's dynamic library, whose
  // code is compiled already: their pipelines take milliseconds, no archive
  auto* dynamic = dynamic_library_of(library_key);
  if (dynamic != nullptr) desc->setPreloadedLibraries(NS::Array::array(dynamic));
  NS::Error* error = nullptr;
  MTL::ComputePipelineState* state = nullptr;
  auto began = std::chrono::steady_clock::now();
  if (!archive_dir().empty() && dynamic == nullptr) {
    std::string path = archive_path(library_key, kernel);
    auto* stored = access(path.c_str(), R_OK) == 0 ? open_archive(device, path) : nullptr;
    if (stored == nullptr) stored = open_archive(device, std::string());   // none, or another OS's
    if (stored != nullptr) {
      state = pipeline_from(device, desc, stored);          // a hit: no compile
      if (state != nullptr) {
        compile_log("pipeline (archive)", kernel, began);
      } else if (stored->addComputePipelineFunctions(desc, &error)) {
        // the one compile, into the archive; written atomically beside, under
        // a per-process name: concurrent processes archive the same kernel,
        // and one shared .partial lets their writes interleave (a cold xdist
        // run crashed inside -[MTLBinaryArchive serializeToURL:])
        std::string partial = path + "." + std::to_string(getpid()) + ".partial";
        auto* url = NS::URL::fileURLWithPath(NS::String::string(partial.c_str(), NS::UTF8StringEncoding));
        {
          std::lock_guard<std::mutex> serialize(g_serialize_mutex);
          error = nullptr;
          if (stored->serializeToURL(url, &error)) std::rename(partial.c_str(), path.c_str());
        }
        state = pipeline_from(device, desc, stored);
        compile_log("pipeline (archived)", kernel, began);
      }
      stored->release();
    }
  }
  if (state == nullptr) {
    error = nullptr;
    state = device->newComputePipelineState(desc, MTL::PipelineOptionNone, nullptr, &error);
    compile_log("pipeline", kernel, began);
  }
  desc->release();
  fn->release();
  if (state == nullptr) {
    std::string what = error ? error->localizedDescription()->utf8String() : "unknown error";
    pool->release();
    throw std::runtime_error("[woof.backend.metal] cannot build the pipeline of " + kernel + ": " + what);
  }
  pool->release();
  slot->held = NS::TransferPtr(state);
  slot->ready.store(state);
  return state;
}

namespace {

using Dim3 = std::tuple<size_t, size_t, size_t>;

// Metal's last buffer slot: never bound by a translated kernel in table mode
// (table at 0, scalars at 1), used to show MLX the table's buffers.
constexpr int kHazardSlot = 30;

class LaunchTranslated : public mx::Primitive {
 public:
  LaunchTranslated(
      mx::Stream stream,
      std::string library_key,
      std::string source,
      std::string kernel,
      Dim3 groups,
      Dim3 threads,
      std::vector<int64_t> offsets,
      std::vector<bool> writable,
      std::vector<int> buffer_slots,
      int table_slot,
      std::vector<std::string> blobs,
      std::vector<int> blob_slots,
      size_t threadgroup_bytes,
      int math_mode,
      std::vector<int> null_slots,
      std::vector<int> null_table)
      : mx::Primitive(stream),
        library_key_(std::move(library_key)),
        source_(std::move(source)),
        kernel_(std::move(kernel)),
        groups_(groups),
        threads_(threads),
        offsets_(std::move(offsets)),
        writable_(std::move(writable)),
        buffer_slots_(std::move(buffer_slots)),
        table_slot_(table_slot),
        blobs_(std::move(blobs)),
        blob_slots_(std::move(blob_slots)),
        threadgroup_bytes_(threadgroup_bytes),
        math_mode_(math_mode),
        null_slots_(std::move(null_slots)),
        null_table_(std::move(null_table)),
        time_key_(g_gpu_label.empty() ? kernel_ : kernel_ + "@" + g_gpu_label) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&)
      override {
    throw std::runtime_error(
        "[woof.backend.metal] LaunchTranslated runs on the GPU stream only; "
        "the CPU backend launches through woof.backend.host");
  }

  void eval_gpu(
      const std::vector<mx::array>& inputs,
      std::vector<mx::array>& outputs) override {
    auto& s = stream();
    auto& d = mx::metal::device(s.device);
    auto* lib = library_for(library_key_, source_, math_mode_);
    auto* pipeline = pipeline_for(lib, library_key_, kernel_);
    size_t per_group = std::get<0>(threads_) * std::get<1>(threads_) * std::get<2>(threads_);
    if (per_group > pipeline->maxTotalThreadsPerThreadgroup()) {
      throw std::runtime_error(
          "[woof.backend.metal] " + kernel_ + ": " + std::to_string(per_group) +
          " threads per threadgroup exceed the pipeline's limit of " +
          std::to_string(pipeline->maxTotalThreadsPerThreadgroup()));
    }
    auto& enc = mx::metal::get_command_encoder(s);
    // Write-after-read across encoders: MLX fences an encoder only after
    // earlier encoders whose OUTPUTS it reads (it never writes in place).
    // This kernel writes its buffers in place, and an earlier encoder -- in
    // this command buffer or one still in flight -- may still be reading
    // them.  So it runs in a pass of its own: the earlier work ends its pass
    // here, and this pass ends below with wait_in_flight, which waits on
    // every in-flight encoder's fence (CUDA's stream order, on the GPU).
    enc.end_encoding();
    enc.set_compute_pipeline_state(pipeline);

    // Every buffer must be dense memory of its own size: a broadcast or
    // strided view would hand the kernel a buffer holding fewer elements
    // than it indexes.
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (!inputs[i].flags().row_contiguous || inputs[i].data_size() != inputs[i].size()) {
        throw std::runtime_error(
            "[woof.backend.metal] buffer " + std::to_string(i) + " of " + kernel_ +
            " is not dense row-contiguous memory");
      }
    }
    // Writable buffers: the output IS the input's storage.
    std::vector<int> out_of(inputs.size(), -1);
    int o = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (writable_[i]) {
        outputs[o].copy_shared_buffer(inputs[i]);
        out_of[i] = o++;
      }
    }
    // Direct slots, or entries of the argument table (Metal binds at most 31
    // buffers; a table of GPU addresses reaches the rest).  Table entries
    // are resident through MLX's residency sets, and their writes are
    // registered so MLX orders later readers after this launch.
    std::vector<uint64_t> table;
    for (size_t i = 0; i < inputs.size(); ++i) {
      int slot = buffer_slots_[i];
      const mx::array& a = out_of[i] >= 0 ? outputs[out_of[i]] : inputs[i];
      if (slot >= 0) {
        if (out_of[i] >= 0) {
          enc.set_output_array(outputs[out_of[i]], slot, offsets_[i]);
        } else {
          enc.set_input_array(inputs[i], slot, offsets_[i]);
        }
      } else {
        auto* buf = static_cast<const MTL::Buffer*>(a.buffer().ptr());
        table.push_back(buf->gpuAddress() + uint64_t(a.offset()) + uint64_t(offsets_[i]));
        // MLX inserts barriers only for hazards it sees through bound
        // buffers.  A table entry is reached by address, so bind it at a
        // slot the kernel never reads (the last one): MLX then tracks its
        // reads and writes like any other buffer's.
        if (out_of[i] >= 0) {
          enc.set_output_array(outputs[out_of[i]], kHazardSlot);
        } else {
          enc.set_input_array(inputs[i], kHazardSlot);
        }
      }
    }
    // Null pointers: a direct slot left without a buffer reads as null in
    // the kernel; a table entry is the address 0, at its pointer's position.
    for (int slot : null_slots_) {
      enc.set_buffer(nullptr, slot);
    }
    for (int pos : null_table_) {   // ascending
      table.insert(table.begin() + std::min<size_t>(size_t(pos), table.size()), uint64_t(0));
    }
    if (table_slot_ >= 0) {
      if (table.empty()) table.push_back(0);
      enc.set_bytes(table.data(), int(table.size()), table_slot_);
    }
    for (size_t k = 0; k < blobs_.size(); ++k) {
      const std::string& bytes = blobs_[k];
      if (bytes.empty()) continue;
      enc.set_bytes(bytes.data(), int(bytes.size()), blob_slots_[k]);
    }
    if (threadgroup_bytes_ > 0) {
      // Metal requires threadgroup memory lengths in multiples of 16.
      enc.set_threadgroup_memory_length((threadgroup_bytes_ + 15) & ~size_t(15), 0);
    }
    // MLX encodes concurrently and fences only read-after-write.  An earlier
    // dispatch may still be reading a buffer this kernel writes in place.
    enc.barrier();
    auto [gx, gy, gz] = groups_;
    auto [tx, ty, tz] = threads_;
    enc.dispatch_threadgroups(MTL::Size(gx, gy, gz), MTL::Size(tx, ty, tz));
    // The completion handler must be added before the buffer is committed,
    // and end_encoding may commit it.
    if (g_gpu_times) {
      time_command_buffer(enc.get_command_buffer(), time_key_);
    }
    enc.end_encoding(/* wait_in_flight = */ true);
  }

  const char* name() const override {
    return "LaunchTranslated";
  }

  const std::string& time_key() const {
    return time_key_;
  }

  std::vector<mx::Shape> output_shapes(const std::vector<mx::array>& inputs)
      override {
    std::vector<mx::Shape> shapes;
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (writable_[i]) shapes.push_back(inputs[i].shape());
    }
    return shapes;
  }

 private:
  std::string library_key_;
  std::string source_;
  std::string kernel_;
  Dim3 groups_;
  Dim3 threads_;
  std::vector<int64_t> offsets_;
  std::vector<bool> writable_;
  std::vector<int> buffer_slots_;
  int table_slot_;
  std::vector<std::string> blobs_;
  std::vector<int> blob_slots_;
  size_t threadgroup_bytes_;
  std::vector<int> null_slots_;
  std::vector<int> null_table_;
  int math_mode_;
  std::string time_key_;
};

// buffer_slots[i] >= 0 binds buffers[i] there; -1 puts its GPU address in
// the argument table (in buffer order) bound at table_slot.  blobs[k] is
// set_bytes'd at blob_slots[k].  Returns one array per writable buffer, in
// buffer order; each shares that buffer's storage.
std::vector<mx::array> launch(
    const std::string& library_key,
    const std::string& source,
    const std::string& kernel,
    Dim3 groups,
    Dim3 threads,
    const std::vector<mx::array>& buffers,
    const std::vector<int64_t>& offsets,
    const std::vector<bool>& writable,
    const std::vector<int>& buffer_slots,
    int table_slot,
    const std::vector<nb::bytes>& blobs,
    const std::vector<int>& blob_slots,
    size_t threadgroup_bytes,
    int math_mode,
    std::vector<int> null_slots,
    std::vector<int> null_table) {
  size_t n = buffers.size();
  if (offsets.size() != n || writable.size() != n || buffer_slots.size() != n) {
    throw std::invalid_argument("offsets, writable and buffer_slots must match buffers");
  }
  if (blobs.size() != blob_slots.size()) {
    throw std::invalid_argument("blobs and blob_slots must match");
  }
  if (math_mode < 0 || math_mode > 2) {
    throw std::invalid_argument("math_mode must be 0 (safe), 1 (relaxed) or 2 (fast)");
  }
  for (int slot : buffer_slots) {
    if (slot > 30) throw std::out_of_range("Metal buffer slots are 0..30");
  }
  std::vector<std::string> blob_bytes;
  for (const auto& b : blobs) blob_bytes.emplace_back(b.c_str(), b.size());
  std::vector<mx::Shape> shapes;
  std::vector<mx::Dtype> dtypes;
  for (size_t i = 0; i < n; ++i) {
    if (writable[i]) {
      shapes.push_back(buffers[i].shape());
      dtypes.push_back(buffers[i].dtype());
    }
  }
  if (shapes.empty()) {
    // MLX schedules a primitive only through its outputs.
    throw std::invalid_argument("kernel launch needs at least one writable buffer");
  }
  auto stream = mx::default_stream(mx::Device::gpu);
  auto primitive = std::make_shared<LaunchTranslated>(
      stream, library_key, source, kernel, groups, threads, offsets, writable,
      buffer_slots, table_slot, std::move(blob_bytes), blob_slots, threadgroup_bytes, math_mode,
      std::move(null_slots), std::move(null_table));
  return mx::array::make_arrays(std::move(shapes), dtypes, primitive, buffers);
}

// Build the library and each kernel's pipeline now, so a unit that does
// not compile fails where it is loaded rather than at a later evaluation.
// Returns each kernel's maxTotalThreadsPerThreadgroup.
std::vector<int> compile(
    const std::string& library_key,
    const std::string& source,
    const std::vector<std::string>& kernels,
    int math_mode) {
  auto* lib = library_for(library_key, source, math_mode);
  std::vector<int> limits;
  for (const auto& k : kernels) {
    limits.push_back(int(pipeline_for(lib, library_key, k)->maxTotalThreadsPerThreadgroup()));
  }
  return limits;
}

// The compile prefetch's stop.  Apple's compiler takes no cancel, and one
// library can take minutes, so a compile still running at exit is left behind:
// nothing it touches is destroyed (above), and its thread never returns to an
// interpreter that has gone.  An archive being written is finished first.
static std::atomic<bool> g_stop_building{false};

void stop_building() { g_stop_building.store(true); }

static void finish_archive_at_exit() {
  g_stop_building.store(true);
  g_serialize_mutex.lock();      // kept: no archive write starts after this
}

// compile() for a prefetch thread: false when stopped before the last kernel.
bool build_ahead(const std::string& library_key, const std::string& source,
                 const std::vector<std::string>& kernels, int math_mode) {
  // registered after MLX's device exists, so it runs before that is destroyed
  static const int registered = (compile_device(), std::atexit(finish_archive_at_exit));
  (void)registered;
  auto leave = [] { while (g_stop_building.load()) pause(); };
  bool whole = false;
  try {
    if (!g_stop_building.load()) {
      auto* lib = library_for(library_key, source, math_mode);
      size_t built = 0;
      while (built < kernels.size() && !g_stop_building.load()) pipeline_for(lib, library_key, kernels[built++]);
      whole = built == kernels.size();
    }
  } catch (...) {
    leave();
    throw;
  }
  leave();
  return whole;
}

// The GPU address of an evaluated array's first element: what CUDA code
// stores when it builds tables of device pointers.  Valid while the array's
// buffer lives and stays resident (MLX's residency sets).
uint64_t gpu_address(const mx::array& a) {
  if (a.status() == mx::array::Status::unscheduled) {
    throw std::invalid_argument("gpu_address needs an evaluated array");
  }
  auto* buf = static_cast<const MTL::Buffer*>(a.buffer().ptr());
  return buf->gpuAddress() + uint64_t(a.offset());
}

// WOOF_METAL_GPU_TIMES_ISOLATE (woof.backend.facade: rebind_written): an
// unevaluated launch's key and input arrays, so the lazy work they still need
// can be evaluated and counted on its own before the launch (None: not a
// launch, or evaluated already).
std::optional<std::tuple<std::string, std::vector<mx::array>>> launch_inputs(const mx::array& out) {
  if (!out.has_primitive()) return std::nullopt;
  auto* launch = dynamic_cast<LaunchTranslated*>(&out.primitive());
  if (launch == nullptr) return std::nullopt;
  return std::make_tuple(launch->time_key(), out.inputs());
}

// Whether mx.eval / mx.async_eval of ``arrays`` would encode anything: MLX
// returns at once when none is unscheduled (transforms.cpp), so the timing
// wrapper must not open, time or wait for a command buffer for such a call.
bool any_unscheduled(const std::vector<mx::array>& arrays) {
  return std::any_of(arrays.begin(), arrays.end(), [](const mx::array& a) {
    return a.status() == mx::array::Status::unscheduled;
  });
}

// WOOF_METAL_GPU_TIMES_ISOLATE: the unevaluated launches in the graph of
// ``arrays``, inputs before the launches that read them, so each can be run
// and timed on its own before the eval that would otherwise encode it inside
// a command buffer counted under that eval's call site as well.
std::vector<mx::array> pending_launches(const std::vector<mx::array>& arrays) {
  std::vector<mx::array> order;
  std::unordered_set<std::uintptr_t> seen;
  std::vector<std::pair<mx::array, size_t>> stack;
  for (const auto& root : arrays) {
    if (root.status() != mx::array::Status::unscheduled || !seen.insert(root.id()).second) continue;
    stack.emplace_back(root, 0);
    while (!stack.empty()) {
      auto& [a, next] = stack.back();
      if (next < a.inputs().size()) {
        const auto& in = a.inputs()[next++];
        if (in.status() == mx::array::Status::unscheduled && seen.insert(in.id()).second) {
          stack.emplace_back(in, 0);
        }
        continue;
      }
      if (a.has_primitive() && dynamic_cast<LaunchTranslated*>(&a.primitive()) != nullptr) {
        order.push_back(a);
      }
      stack.pop_back();
    }
  }
  return order;
}

// Count the GPU interval of the default GPU stream's current (uncommitted)
// command buffer under ``key``.  MLX keeps pointing at a buffer it committed
// (a synchronize leaves it so) until the next encode opens a new one, and a
// completion handler cannot be added to a committed buffer (Metal aborts), so
// then nothing is attached and the spent buffer's address is returned for
// time_finished_buffer; 0 when the handler was added.
std::uintptr_t time_current_buffer(const std::string& key) {
  auto stream = mx::default_stream(mx::Device::gpu);
  auto* buffer = mx::metal::get_command_encoder(stream).get_command_buffer();
  if (buffer == nullptr) return 0;
  if (buffer->status() != MTL::CommandBufferStatusNotEnqueued) {
    return reinterpret_cast<std::uintptr_t>(buffer);
  }
  time_command_buffer(buffer, key);
  return 0;
}

// After a synchronize: count under ``key`` the default GPU stream's current
// command buffer if it is another than ``spent`` (time_current_buffer's
// return) and has completed.
void time_finished_buffer(const std::string& key, std::uintptr_t spent) {
  auto stream = mx::default_stream(mx::Device::gpu);
  auto* buffer = mx::metal::get_command_encoder(stream).get_command_buffer();
  if (buffer == nullptr || reinterpret_cast<std::uintptr_t>(buffer) == spent) return;
  if (buffer->status() != MTL::CommandBufferStatusCompleted) return;
  double start = buffer->GPUStartTime(), end = buffer->GPUEndTime();
  count_gpu_time(key, end - start);
  std::lock_guard<std::mutex> lock(g_gpu_times_mutex);
  add_busy(start, end);
}

}  // namespace

NB_MODULE(_woof_metal_launch, m) {
  m.doc() = "In-place launches of translated CUDA kernels on MLX's Metal stream.";
  m.def(
      "launch",
      &launch,
      nb::arg("library_key"),
      nb::arg("source"),
      nb::arg("kernel"),
      nb::arg("groups"),
      nb::arg("threads"),
      nb::arg("buffers"),
      nb::arg("offsets"),
      nb::arg("writable"),
      nb::arg("buffer_slots"),
      nb::arg("table_slot"),
      nb::arg("blobs"),
      nb::arg("blob_slots"),
      nb::arg("threadgroup_bytes") = 0,
      nb::arg("math_mode") = 0,
      nb::arg("null_slots") = std::vector<int>{},
      nb::arg("null_table") = std::vector<int>{});
  m.def("gpu_address", &gpu_address, nb::arg("array"));
  m.def("set_pipeline_archive_dir", [](const std::string& path) { set_dir(g_archive_dir, path); },
        nb::arg("path"));
  m.def("set_library_dir", [](const std::string& path) { set_dir(g_library_dir, path); }, nb::arg("path"));
  m.def("set_library_split", [](const std::string& library_key, const std::string& body,
                                const std::string& thin) {
          std::lock_guard<std::mutex> lock(g_split_mutex);
          g_splits[library_key] = {body, thin};
        }, nb::arg("library_key"), nb::arg("body"), nb::arg("thin"));
  // without the GIL: prefetch threads compile units while Python runs on
  m.def("compile", &compile, nb::arg("library_key"), nb::arg("source"),
        nb::arg("kernels"), nb::arg("math_mode") = 0, nb::call_guard<nb::gil_scoped_release>());
  m.def("build_ahead", &build_ahead, nb::arg("library_key"), nb::arg("source"),
        nb::arg("kernels"), nb::arg("math_mode") = 0, nb::call_guard<nb::gil_scoped_release>());
  m.def("stop_building", &stop_building);
  m.def("gpu_times", []() {
          std::lock_guard<std::mutex> lock(g_gpu_times_mutex);
          std::vector<std::tuple<std::string, uint64_t, double, double, double>> rows;
          for (const auto& [key, total] : g_gpu_time_totals) {
            rows.emplace_back(key, total.launches, total.seconds, total.min_seconds, total.max_seconds);
          }
          return rows;
        });
  m.def("reset_gpu_times", []() {
          std::lock_guard<std::mutex> lock(g_gpu_times_mutex);
          g_gpu_time_totals.clear();
          g_gpu_busy.spans.clear();
          g_gpu_busy.folded = g_gpu_busy.first = g_gpu_busy.last = 0.0;
          g_gpu_busy.buffers = 0;
        });
  // (busy GPU seconds, first start to last end in seconds, buffers) since the
  // last reset: the union of the timed command buffers' GPU intervals
  m.def("gpu_busy", []() {
          std::lock_guard<std::mutex> lock(g_gpu_times_mutex);
          auto spans = g_gpu_busy.spans;
          merge_spans(spans);
          double busy = g_gpu_busy.folded;
          for (const auto& [lo, hi] : spans) busy += hi - lo;
          return std::make_tuple(busy, g_gpu_busy.buffers ? g_gpu_busy.last - g_gpu_busy.first : 0.0,
                                 g_gpu_busy.buffers);
        });
  // the label later launches' GPU times are keyed by ("" for none)
  m.def("set_gpu_label", [](const std::string& label) { g_gpu_label = label; }, nb::arg("label"));
  m.def("gpu_times_isolated", []() { return g_isolate; });
  m.def("launch_inputs", &launch_inputs, nb::arg("out"));
  m.def("time_current_buffer", &time_current_buffer, nb::arg("key"));
  m.def("time_finished_buffer", &time_finished_buffer, nb::arg("key"), nb::arg("spent"));
  m.def("any_unscheduled", &any_unscheduled, nb::arg("arrays"));
  m.def("pending_launches", &pending_launches, nb::arg("arrays"));
}
