/*
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 RDNA4intosh Contributors
 *
 * rdna4ctl — Production macOS diagnostic, telemetry & performance-tuning CLI
 * for RDNA4intosh (AMD Radeon RX 9060 XT 16GB / Navi 44 / GFX1200 / RDNA 4).
 *
 * Supports BOTH:
 *   1. Live IOKit RDNA4Core hardware (RDNA4UserClient via IOConnectCallStructMethod)
 *   2. Virtual Navi 44 Silicon Simulator (--sim or RDNA4_SIM=1, dynamically
 *      loading librdna4_sim.dylib via dlopen)
 *
 * Subcommands:
 *   info [--json]
 *   clocks [--json]
 *   set-perf <auto|3d|high> [--min-mhz N] [--max-mhz N] [--json]
 *   stats [--json]
 *   reset-queue <gfx|compute|sdma> [inst] [--json]
 *   verify-fw [dir] [--json]
 *   bench-submit [count] [--engine gfx|compute|sdma] [--json]
 */

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/IOReturn.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "hw/amd_ucode_hdr.h"
#include "hw/pm4_gfx12.h"
#include "rdna4_uapi.h"
#include "sim_uapi_bridge.h"

namespace {

/* =========================================================================
 * Baseline Constants (from docs/RX6600_BASELINE.json & PERFORMANCE_TARGETS.md)
 * ========================================================================= */
static constexpr double kRx6600SubmitUsPerCb     = 92.3325;
static constexpr double kRx6600SubmitsPerSec     = 10700.5;
static constexpr double kRx6600SyncRoundtripUs   = 228.377;
static constexpr double kTargetSubmitUsPerCb     = 15.0;
static constexpr double kTargetSubmitsPerSec     = 60000.0;
static constexpr double kTargetSyncRoundtripTb3  = 120.0;

/* =========================================================================
 * Self-Contained FIPS 180-4 SHA-256 (zero macOS SDK deprecation warnings)
 * ========================================================================= */
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_[0] = 0x6a09e667u;
        state_[1] = 0xbb67ae85u;
        state_[2] = 0x3c6ef372u;
        state_[3] = 0xa54ff53au;
        state_[4] = 0x510e527fu;
        state_[5] = 0x9b05688cu;
        state_[6] = 0x1f83d9abu;
        state_[7] = 0x5be0cd19u;
        bitlen_   = 0ULL;
        buflen_   = 0u;
    }

    void update(const uint8_t *data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf_[buflen_++] = data[i];
            if (buflen_ == 64u) {
                transform(buf_);
                bitlen_ += 512ULL;
                buflen_ = 0u;
            }
        }
    }

    std::string final_hex() {
        uint64_t total_bits = bitlen_ + static_cast<uint64_t>(buflen_) * 8ULL;
        buf_[buflen_++] = 0x80u;
        if (buflen_ > 56u) {
            while (buflen_ < 64u) buf_[buflen_++] = 0u;
            transform(buf_);
            buflen_ = 0u;
        }
        while (buflen_ < 56u) buf_[buflen_++] = 0u;
        for (int i = 7; i >= 0; --i) {
            buf_[buflen_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFFu);
        }
        transform(buf_);

        static const char kHex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (size_t i = 0; i < 8u; ++i) {
            for (size_t j = 0; j < 4u; ++j) {
                uint8_t byte = static_cast<uint8_t>((state_[i] >> (24u - j * 8u)) & 0xFFu);
                out[(i * 4u + j) * 2u]     = kHex[byte >> 4u];
                out[(i * 4u + j) * 2u + 1u] = kHex[byte & 0x0Fu];
            }
        }
        return out;
    }

    static std::string digest_bytes(const uint8_t *data, size_t len) {
        Sha256 ctx;
        ctx.update(data, len);
        return ctx.final_hex();
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t kK[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };

        uint32_t w[64];
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4u]) << 24u) |
                   (static_cast<uint32_t>(block[i * 4u + 1u]) << 16u) |
                   (static_cast<uint32_t>(block[i * 4u + 2u]) << 8u) |
                   (static_cast<uint32_t>(block[i * 4u + 3u]));
        }
        for (size_t i = 16u; i < 64u; ++i) {
            uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }

        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];

        for (size_t i = 0; i < 64u; ++i) {
            uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + s1 + ch + kK[i] + w[i];
            uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = s0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    uint32_t state_[8];
    uint64_t bitlen_;
    uint8_t  buf_[64];
    size_t   buflen_;
};

/* =========================================================================
 * Formatting & Utility Helpers
 * ========================================================================= */
static std::string ip_ver_str(uint32_t packed) {
    uint32_t maj = (packed >> 16u) & 0xFFu;
    uint32_t min = (packed >> 8u) & 0xFFu;
    uint32_t rev = packed & 0xFFu;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%u.%u.%u", maj, min, rev);
    return std::string(buf);
}

static std::string hex32_str(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return std::string(buf);
}

static std::string hex64_str(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%016" PRIx64, v);
    return std::string(buf);
}

static std::string format_bytes(uint64_t bytes) {
    char buf[48];
    const double gib = 1024.0 * 1024.0 * 1024.0;
    const double mib = 1024.0 * 1024.0;
    const double kib = 1024.0;
    if (bytes >= static_cast<uint64_t>(gib)) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / gib);
    } else if (bytes >= static_cast<uint64_t>(mib)) {
        std::snprintf(buf, sizeof(buf), "%.2f MiB", static_cast<double>(bytes) / mib);
    } else if (bytes >= static_cast<uint64_t>(kib)) {
        std::snprintf(buf, sizeof(buf), "%.2f KiB", static_cast<double>(bytes) / kib);
    } else {
        std::snprintf(buf, sizeof(buf), "%" PRIu64 " B", bytes);
    }
    return std::string(buf);
}

static const char *vram_type_name(uint32_t t) {
    switch (t) {
    case 1:  return "GDDR1";
    case 2:  return "DDR2";
    case 3:  return "GDDR3";
    case 4:  return "GDDR4";
    case 5:  return "GDDR5";
    case 6:  return "HBM";
    case 7:  return "DDR3";
    case 8:  return "DDR4";
    case 9:  return "GDDR6";
    case 10: return "DDR5";
    case 11: return "LPDDR4";
    case 12: return "LPDDR5";
    default: return "GDDR6";
    }
}

static const char *smu_profile_name(uint32_t p) {
    switch (p) {
    case 0:  return "AUTO (DEFAULT)";
    case 1:  return "FULLSCREEN_3D (PP_SMC_POWER_PROFILE_FULLSCREEN3D)";
    case 2:  return "HIGH_DPM (PEAK 3130 MHz)";
    default: return "CUSTOM";
    }
}

static std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (char c : s) {
        switch (c) {
        case '\"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:   out.push_back(c); break;
        }
    }
    return out;
}

static bool path_exists(const std::string &p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0;
}

static bool is_directory(const std::string &p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string get_executable_dir() {
    uint32_t sz = 0u;
    (void)_NSGetExecutablePath(nullptr, &sz);
    if (sz == 0u) return ".";
    std::vector<char> buf(sz + 1u, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) != 0) return ".";
    char resolved[PATH_MAX];
    std::string path = (realpath(buf.data(), resolved) != nullptr)
                           ? std::string(resolved)
                           : std::string(buf.data());
    size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    return path.substr(0, slash);
}

static std::string resolve_fw_dir(const std::string &explicit_dir) {
    if (!explicit_dir.empty()) return explicit_dir;
    const char *env_dir = std::getenv("RDNA4_FW_DIR");
    if (env_dir && env_dir[0] != '\0' && is_directory(env_dir)) {
        return std::string(env_dir);
    }
    const std::string exe_dir = get_executable_dir();
    const std::vector<std::string> candidates = {
        "firmware/navi44",
        exe_dir + "/../../firmware/navi44",
        exe_dir + "/../firmware/navi44",
        "/Library/Application Support/RDNA4intosh/firmware/navi44"
    };
    for (const auto &c : candidates) {
        if (is_directory(c) && path_exists(c + "/MANIFEST.json")) {
            return c;
        }
    }
    return "firmware/navi44";
}

static bool read_file_bytes(const std::string &path, std::vector<uint8_t> &out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) return false;
    std::streamsize sz = f.tellg();
    if (sz < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && !f.read(reinterpret_cast<char *>(out.data()), sz)) {
        return false;
    }
    return true;
}

/* =========================================================================
 * Dual-Mode Transport: Live IOKit RDNA4Core OR dlopen librdna4_sim.dylib
 * ========================================================================= */
class Rdna4Transport {
public:
    Rdna4Transport() = default;
    ~Rdna4Transport() { close(); }

    Rdna4Transport(const Rdna4Transport &) = delete;
    Rdna4Transport &operator=(const Rdna4Transport &) = delete;

    bool open(bool use_sim, const std::string &sim_lib_opt, const std::string &fw_dir_opt,
              std::string &err_out) {
        close();
        use_sim_ = use_sim;

        if (use_sim_) {
            return open_sim(sim_lib_opt, fw_dir_opt, err_out);
        }
        return open_iokit(err_out);
    }

    void close() {
        if (sim_handle_ != nullptr && fn_sim_close_ != nullptr) {
            fn_sim_close_(sim_handle_);
            sim_handle_ = nullptr;
        }
        if (sim_dl_ != nullptr) {
            dlclose(sim_dl_);
            sim_dl_ = nullptr;
        }
        if (iokit_conn_ != IO_OBJECT_NULL) {
            IOServiceClose(iokit_conn_);
            iokit_conn_ = IO_OBJECT_NULL;
        }
        if (iokit_svc_ != IO_OBJECT_NULL) {
            IOObjectRelease(iokit_svc_);
            iokit_svc_ = IO_OBJECT_NULL;
        }
    }

    bool is_sim() const { return use_sim_; }
    const std::string &backend_desc() const { return backend_desc_; }

    int call(uint32_t selector,
             const void *in_buf, size_t in_size,
             void *out_buf, size_t *out_size) {
        if (use_sim_) {
            if (!sim_handle_ || !fn_sim_call_) return -19;
            return fn_sim_call_(sim_handle_, selector, in_buf, in_size, out_buf, out_size);
        }
        size_t sz = (out_size != nullptr) ? *out_size : 0u;
        kern_return_t kr = IOConnectCallStructMethod(
            iokit_conn_, selector, in_buf, in_size, out_buf, out_size ? &sz : nullptr);
        if (out_size != nullptr) {
            *out_size = sz;
        }
        return (kr == KERN_SUCCESS) ? 0 : static_cast<int>(kr);
    }

    int mmap_bo(uint64_t mmap_token, void **out_ptr, uint64_t *out_size) {
        if (use_sim_) {
            if (!sim_handle_ || !fn_sim_mmap_) return -19;
            return fn_sim_mmap_(sim_handle_, mmap_token, out_ptr, out_size);
        }
        mach_vm_address_t addr = 0;
        mach_vm_size_t sz = 0;
        kern_return_t kr = IOConnectMapMemory64(
            iokit_conn_, static_cast<uint32_t>(mmap_token & 0xFFFFFFFFULL),
            mach_task_self(), &addr, &sz, kIOMapAnywhere);
        if (kr != KERN_SUCCESS) return static_cast<int>(kr);
        if (out_ptr)  *out_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(addr));
        if (out_size) *out_size = static_cast<uint64_t>(sz);
        return 0;
    }

    int munmap_bo(uint64_t mmap_token, void *ptr, uint64_t size) {
        if (use_sim_) {
            if (!sim_handle_ || !fn_sim_munmap_) return -19;
            return fn_sim_munmap_(sim_handle_, ptr, size);
        }
        kern_return_t kr = IOConnectUnmapMemory64(
            iokit_conn_, static_cast<uint32_t>(mmap_token & 0xFFFFFFFFULL),
            mach_task_self(), static_cast<mach_vm_address_t>(reinterpret_cast<uintptr_t>(ptr)));
        return (kr == KERN_SUCCESS) ? 0 : static_cast<int>(kr);
    }

    bool get_sim_stats(struct rdna4_sim_stats *out_stats) {
        if (!use_sim_ || !sim_handle_ || !fn_sim_get_stats_ || !out_stats) {
            return false;
        }
        return fn_sim_get_stats_(sim_handle_, out_stats) == 0;
    }

private:
    using fn_open_t      = rdna4_sim_handle_t (*)(const char *);
    using fn_close_t     = void (*)(rdna4_sim_handle_t);
    using fn_call_t      = int (*)(rdna4_sim_handle_t, uint32_t, const void *, size_t, void *, size_t *);
    using fn_mmap_t      = int (*)(rdna4_sim_handle_t, uint64_t, void **, uint64_t *);
    using fn_munmap_t    = int (*)(rdna4_sim_handle_t, void *, uint64_t);
    using fn_get_stats_t = int (*)(rdna4_sim_handle_t, struct rdna4_sim_stats *);

    bool open_sim(const std::string &sim_lib_opt, const std::string &fw_dir_opt,
                  std::string &err_out) {
        std::vector<std::string> candidates;
        if (!sim_lib_opt.empty()) {
            candidates.push_back(sim_lib_opt);
        }
        if (const char *env_lib = std::getenv("RDNA4_SIM_LIB"); env_lib && env_lib[0] != '\0') {
            candidates.push_back(env_lib);
        }
        const std::string exe_dir = get_executable_dir();
        candidates.push_back(exe_dir + "/librdna4_sim.dylib");
        candidates.push_back(exe_dir + "/lib/librdna4_sim.dylib");
        candidates.push_back("build/Release/librdna4_sim.dylib");
        candidates.push_back("/Library/Application Support/RDNA4intosh/lib/librdna4_sim.dylib");
        candidates.push_back("/Library/Application Support/RDNA4intosh/librdna4_sim.dylib");
        candidates.push_back("librdna4_sim.dylib");

        std::string loaded_path;
        std::string last_dlerr;
        for (const auto &c : candidates) {
            void *h = dlopen(c.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (h != nullptr) {
                sim_dl_ = h;
                loaded_path = c;
                break;
            }
            const char *e = dlerror();
            if (e) last_dlerr = e;
        }
        if (sim_dl_ == nullptr) {
            err_out = "Failed to dlopen librdna4_sim.dylib (" + last_dlerr + ")";
            return false;
        }

        fn_sim_open_      = reinterpret_cast<fn_open_t>(dlsym(sim_dl_, "rdna4_sim_open"));
        fn_sim_close_     = reinterpret_cast<fn_close_t>(dlsym(sim_dl_, "rdna4_sim_close"));
        fn_sim_call_      = reinterpret_cast<fn_call_t>(dlsym(sim_dl_, "rdna4_sim_call"));
        fn_sim_mmap_      = reinterpret_cast<fn_mmap_t>(dlsym(sim_dl_, "rdna4_sim_mmap"));
        fn_sim_munmap_    = reinterpret_cast<fn_munmap_t>(dlsym(sim_dl_, "rdna4_sim_munmap"));
        fn_sim_get_stats_ = reinterpret_cast<fn_get_stats_t>(dlsym(sim_dl_, "rdna4_sim_get_stats"));

        if (!fn_sim_open_ || !fn_sim_close_ || !fn_sim_call_ || !fn_sim_mmap_ || !fn_sim_munmap_) {
            err_out = "librdna4_sim.dylib is missing required UAPI bridge symbols";
            close();
            return false;
        }

        std::string fw_dir = resolve_fw_dir(fw_dir_opt);
        sim_handle_ = fn_sim_open_(fw_dir.c_str());
        if (sim_handle_ == nullptr) {
            err_out = "rdna4_sim_open(\"" + fw_dir + "\") failed to boot Virtual Navi 44";
            close();
            return false;
        }

        backend_desc_ = "Virtual Navi 44 Simulator (" + loaded_path + ")";
        return true;
    }

    bool open_iokit(std::string &err_out) {
#if defined(kIOMainPortDefault)
        mach_port_t main_port = kIOMainPortDefault;
#else
        mach_port_t main_port = 0;
#endif
        CFMutableDictionaryRef match = IOServiceMatching(RDNA4_SERVICE_NAME);
        if (match == nullptr) {
            err_out = "IOServiceMatching(\"" RDNA4_SERVICE_NAME "\") failed";
            return false;
        }
        iokit_svc_ = IOServiceGetMatchingService(main_port, match);
        if (iokit_svc_ == IO_OBJECT_NULL) {
            err_out = "No live IOKit '" RDNA4_SERVICE_NAME "' service found. "
                      "Ensure RDNA4Core.kext is loaded (kmutil showloaded | grep RDNA4) "
                      "or pass --sim (RDNA4_SIM=1) for Virtual Navi 44 simulation.";
            return false;
        }

        kern_return_t kr = IOServiceOpen(iokit_svc_, mach_task_self(), 0u, &iokit_conn_);
        if (kr != KERN_SUCCESS || iokit_conn_ == IO_OBJECT_NULL) {
            char buf[128];
            std::snprintf(buf, sizeof(buf),
                          "IOServiceOpen(RDNA4Core) failed: kern_return_t=0x%08x",
                          static_cast<unsigned int>(kr));
            err_out = buf;
            close();
            return false;
        }

        backend_desc_ = "Live IOKit RDNA4Core (RDNA4UserClient)";
        return true;
    }

    bool               use_sim_      = false;
    std::string        backend_desc_;
    void              *sim_dl_       = nullptr;
    rdna4_sim_handle_t sim_handle_   = nullptr;
    fn_open_t          fn_sim_open_  = nullptr;
    fn_close_t         fn_sim_close_ = nullptr;
    fn_call_t          fn_sim_call_  = nullptr;
    fn_mmap_t          fn_sim_mmap_  = nullptr;
    fn_munmap_t        fn_sim_munmap_ = nullptr;
    fn_get_stats_t     fn_sim_get_stats_ = nullptr;
    io_service_t       iokit_svc_    = IO_OBJECT_NULL;
    io_connect_t       iokit_conn_   = IO_OBJECT_NULL;
};

/* =========================================================================
 * IOReturn / Simulator Error Formatting & Actionable Hardware Hints
 * ========================================================================= */
static const char *iokit_return_name(uint32_t kr) {
    switch (static_cast<IOReturn>(kr)) {
    case kIOReturnSuccess:         return "kIOReturnSuccess";
    case kIOReturnError:           return "kIOReturnError";
    case kIOReturnNoMemory:        return "kIOReturnNoMemory";
    case kIOReturnNoResources:     return "kIOReturnNoResources";
    case kIOReturnIPCError:        return "kIOReturnIPCError";
    case kIOReturnNoDevice:        return "kIOReturnNoDevice";
    case kIOReturnNotPrivileged:   return "kIOReturnNotPrivileged";
    case kIOReturnBadArgument:     return "kIOReturnBadArgument";
    case kIOReturnLockedRead:      return "kIOReturnLockedRead";
    case kIOReturnLockedWrite:     return "kIOReturnLockedWrite";
    case kIOReturnExclusiveAccess: return "kIOReturnExclusiveAccess";
    case kIOReturnUnsupported:     return "kIOReturnUnsupported";
    case kIOReturnVMError:         return "kIOReturnVMError";
    case kIOReturnInternalError:   return "kIOReturnInternalError";
    case kIOReturnIOError:         return "kIOReturnIOError";
    case kIOReturnCannotLock:      return "kIOReturnCannotLock";
    case kIOReturnNotOpen:         return "kIOReturnNotOpen";
    case kIOReturnNotReadable:     return "kIOReturnNotReadable";
    case kIOReturnNotWritable:     return "kIOReturnNotWritable";
    case kIOReturnNotAligned:      return "kIOReturnNotAligned";
    case kIOReturnBadMedia:        return "kIOReturnBadMedia";
    case kIOReturnStillOpen:       return "kIOReturnStillOpen";
    case kIOReturnRLDError:        return "kIOReturnRLDError";
    case kIOReturnDMAError:        return "kIOReturnDMAError";
    case kIOReturnBusy:            return "kIOReturnBusy";
    case kIOReturnTimeout:         return "kIOReturnTimeout";
    case kIOReturnOffline:         return "kIOReturnOffline";
    case kIOReturnNotReady:        return "kIOReturnNotReady";
    case kIOReturnNotAttached:     return "kIOReturnNotAttached";
    case kIOReturnNoChannels:      return "kIOReturnNoChannels";
    case kIOReturnNoSpace:         return "kIOReturnNoSpace";
    case kIOReturnPortExists:      return "kIOReturnPortExists";
    case kIOReturnCannotWire:      return "kIOReturnCannotWire";
    case kIOReturnNoInterrupt:     return "kIOReturnNoInterrupt";
    case kIOReturnNoFrames:        return "kIOReturnNoFrames";
    case kIOReturnMessageTooLarge: return "kIOReturnMessageTooLarge";
    case kIOReturnNotPermitted:    return "kIOReturnNotPermitted";
    case kIOReturnNoPower:         return "kIOReturnNoPower";
    case kIOReturnNoMedia:         return "kIOReturnNoMedia";
    case kIOReturnUnformattedMedia:return "kIOReturnUnformattedMedia";
    case kIOReturnUnsupportedMode: return "kIOReturnUnsupportedMode";
    case kIOReturnUnderrun:        return "kIOReturnUnderrun";
    case kIOReturnOverrun:         return "kIOReturnOverrun";
    case kIOReturnDeviceError:     return "kIOReturnDeviceError";
    case kIOReturnNoCompletion:    return "kIOReturnNoCompletion";
    case kIOReturnAborted:         return "kIOReturnAborted";
    case kIOReturnNoBandwidth:     return "kIOReturnNoBandwidth";
    case kIOReturnNotResponding:   return "kIOReturnNotResponding";
    case kIOReturnInvalid:         return "kIOReturnInvalid";
    default:                       return "IOReturn(unknown)";
    }
}

static std::string format_rc(int rc, bool is_sim) {
    char buf[192];
    if (is_sim) {
        int err_no = (rc < 0) ? -rc : rc;
        const char *msg = std::strerror(err_no);
        std::snprintf(buf, sizeof(buf), "rc=%d (%s)", rc, msg ? msg : "sim error");
        return buf;
    }
    uint32_t kr = static_cast<uint32_t>(rc);
    std::snprintf(buf, sizeof(buf), "%s (0x%08x, rc=%d)", iokit_return_name(kr), kr, rc);
    return buf;
}

static void print_actionable_hint(Rdna4Transport &dev, const char *subcmd, int rc) {
    if (dev.is_sim()) {
        return;
    }
    IOReturn kr = static_cast<IOReturn>(static_cast<uint32_t>(rc));
    if (kr == kIOReturnNotPrivileged || kr == kIOReturnNotPermitted) {
        std::fprintf(stderr, "  Hint (%s): requires root privileges (euid=%u) — re-run with sudo.\n",
                     subcmd, static_cast<unsigned>(geteuid()));
        return;
    }
    struct rdna4_uapi_hw_info info {};
    size_t isz = sizeof(info);
    if (dev.call(RDNA4_UC_GET_INFO, nullptr, 0u, &info, &isz) == 0) {
        if (kr == kIOReturnNotReady || kr == kIOReturnNotAttached ||
            kr == kIOReturnOffline || kr == kIOReturnNoDevice ||
            kr == kIOReturnUnsupported) {
            std::fprintf(stderr,
                         "  Hint (%s): device state — queues: %u GFX, %u Compute, %u SDMA | "
                         "SMU FW=0x%08x, PFP=0x%08x, MES=0x%08x\n",
                         subcmd,
                         info.has_gfx_queue, info.has_compute_queues, info.has_sdma_queues,
                         info.smu_fw_version, info.pfp_fw_version, info.mes_fw_version);
            if (info.has_gfx_queue == 0u && info.has_compute_queues == 0u && info.has_sdma_queues == 0u) {
                std::fprintf(stderr,
                             "  Hint (%s): GPU hardware queues/VM are not online yet "
                             "(kernel cold-boot did not complete GFX/GMC/MES bring-up; inspect kernel logs).\n",
                             subcmd);
            } else if (info.smu_fw_version == 0u) {
                std::fprintf(stderr,
                             "  Hint (%s): SMU 14.0.2 is not ready (smu_fw_version=0).\n",
                             subcmd);
            }
        }
    }
}

/* =========================================================================
 * Subcommand 1: info [--json]
 * ========================================================================= */
static int cmd_info(Rdna4Transport &dev, bool json_mode) {
    struct rdna4_uapi_hw_info info {};
    size_t out_sz = sizeof(info);
    int rc = dev.call(RDNA4_UC_GET_INFO, nullptr, 0u, &info, &out_sz);
    if (rc != 0) {
        std::fprintf(stderr, "rdna4ctl info: RDNA4_UC_GET_INFO failed: %s\n",
                     format_rc(rc, dev.is_sim()).c_str());
        return 1;
    }

    /* Refresh live clocks if SMU is online */
    struct rdna4_uapi_smu_in smu_in {};
    struct rdna4_uapi_smu_out smu_out {};
    smu_in.opcode = RDNA4_SMU_OP_GET_TELEMETRY;
    size_t smu_sz = sizeof(smu_out);
    if (dev.call(RDNA4_UC_SMU_PERF_OP, &smu_in, sizeof(smu_in), &smu_out, &smu_sz) == 0) {
        if (smu_out.gfxclk_mhz > 0u) info.cur_engine_clk_khz = smu_out.gfxclk_mhz * 1000u;
        if (smu_out.uclk_mhz > 0u)   info.cur_memory_clk_khz = smu_out.uclk_mhz * 1000u;
        if (smu_out.smu_fw_version > 0u && info.smu_fw_version == 0u) {
            info.smu_fw_version = smu_out.smu_fw_version;
        }
    }

    std::string dev_name(info.device_name, strnlen(info.device_name, sizeof(info.device_name)));
    if (dev_name.empty()) dev_name = "AMD Radeon RX 9060 XT 16GB";

    const bool full_rebar = (info.vram_size > 0ULL && info.vram_cpu_visible_size >= info.vram_size);

    if (json_mode) {
        std::printf("{\n");
        std::printf("  \"backend\": \"%s\",\n", json_escape(dev.backend_desc()).c_str());
        std::printf("  \"is_simulated\": %s,\n", info.is_simulated ? "true" : "false");
        std::printf("  \"uapi_version\": \"%u.%u\",\n", info.uapi_version_major, info.uapi_version_minor);
        std::printf("  \"device_name\": \"%s\",\n", json_escape(dev_name).c_str());
        std::printf("  \"pci\": {\n");
        std::printf("    \"vendor_id\": \"0x%04x\",\n", info.vendor_id);
        std::printf("    \"device_id\": \"0x%04x\",\n", info.device_id);
        std::printf("    \"revision_id\": \"0x%02x\",\n", info.revision_id);
        std::printf("    \"bdf\": \"%04x:%02x:%02x.%u\",\n",
                    info.pci_domain, info.pci_bus, info.pci_dev, info.pci_func);
        std::printf("    \"family_id\": %u,\n", info.family_id);
        std::printf("    \"chip_external_rev\": \"0x%02x\",\n", info.chip_external_rev);
        std::printf("    \"is_egpu_tunnel\": %s\n", info.is_egpu_tunnel ? "true" : "false");
        std::printf("  },\n");
        std::printf("  \"ip_versions\": {\n");
        std::printf("    \"gc\": \"%s\",\n", ip_ver_str(info.ip_gc_ver).c_str());
        std::printf("    \"sdma\": \"%s\",\n", ip_ver_str(info.ip_sdma_ver).c_str());
        std::printf("    \"psp\": \"%s\",\n", ip_ver_str(info.ip_psp_ver).c_str());
        std::printf("    \"smu\": \"%s\",\n", ip_ver_str(info.ip_smu_ver).c_str());
        std::printf("    \"dcn\": \"%s\",\n", ip_ver_str(info.ip_dcn_ver).c_str());
        std::printf("    \"vcn\": \"%s\",\n", ip_ver_str(info.ip_vcn_ver).c_str());
        std::printf("    \"mmhub\": \"%s\",\n", ip_ver_str(info.ip_mmhub_ver).c_str());
        std::printf("    \"ih\": \"%s\"\n", ip_ver_str(info.ip_ih_ver).c_str());
        std::printf("  },\n");
        std::printf("  \"geometry\": {\n");
        std::printf("    \"num_se\": %u,\n", info.num_se);
        std::printf("    \"num_sh_per_se\": %u,\n", info.num_sh_per_se);
        std::printf("    \"num_cu_per_sh\": %u,\n", info.num_cu_per_sh);
        std::printf("    \"num_active_cu\": %u,\n", info.num_active_cu);
        std::printf("    \"num_rb_pipes\": %u,\n", info.num_rb_pipes);
        std::printf("    \"simds_per_cu\": %u,\n", info.simds_per_cu);
        std::printf("    \"max_wave64_per_simd\": %u,\n", info.max_wave64_per_simd);
        std::printf("    \"gb_addr_config\": \"%s\"\n", hex32_str(info.gb_addr_config).c_str());
        std::printf("  },\n");
        std::printf("  \"memory\": {\n");
        std::printf("    \"vram_size_bytes\": %" PRIu64 ",\n", info.vram_size);
        std::printf("    \"vram_cpu_visible_bytes\": %" PRIu64 ",\n", info.vram_cpu_visible_size);
        std::printf("    \"rebar_full_window\": %s,\n", full_rebar ? "true" : "false");
        std::printf("    \"vram_usage_bytes\": %" PRIu64 ",\n", info.vram_usage);
        std::printf("    \"gtt_size_bytes\": %" PRIu64 ",\n", info.gtt_size);
        std::printf("    \"gtt_usage_bytes\": %" PRIu64 ",\n", info.gtt_usage);
        std::printf("    \"vram_type\": \"%s\",\n", vram_type_name(info.vram_type));
        std::printf("    \"vram_bit_width\": %u,\n", info.vram_bit_width);
        std::printf("    \"mall_size_bytes\": %u,\n", info.mall_size_bytes);
        std::printf("    \"l2_cache_size_bytes\": %u,\n", info.l2_cache_size_bytes);
        std::printf("    \"va_start\": \"%s\",\n", hex64_str(info.va_start).c_str());
        std::printf("    \"va_end\": \"%s\"\n", hex64_str(info.va_end).c_str());
        std::printf("  },\n");
        std::printf("  \"clocks_khz\": {\n");
        std::printf("    \"max_engine_clk\": %u,\n", info.max_engine_clk_khz);
        std::printf("    \"cur_engine_clk\": %u,\n", info.cur_engine_clk_khz);
        std::printf("    \"max_memory_clk\": %u,\n", info.max_memory_clk_khz);
        std::printf("    \"cur_memory_clk\": %u,\n", info.cur_memory_clk_khz);
        std::printf("    \"gpu_counter_freq\": %u\n", info.gpu_counter_freq_khz);
        std::printf("  },\n");
        std::printf("  \"firmware\": {\n");
        std::printf("    \"pfp\": \"%s\",\n", hex32_str(info.pfp_fw_version).c_str());
        std::printf("    \"me\": \"%s\",\n", hex32_str(info.me_fw_version).c_str());
        std::printf("    \"mec\": \"%s\",\n", hex32_str(info.mec_fw_version).c_str());
        std::printf("    \"mes\": \"%s\",\n", hex32_str(info.mes_fw_version).c_str());
        std::printf("    \"sdma\": \"%s\",\n", hex32_str(info.sdma_fw_version).c_str());
        std::printf("    \"smu\": \"%s\",\n", hex32_str(info.smu_fw_version).c_str());
        std::printf("    \"dmub\": \"%s\"\n", hex32_str(info.dmub_fw_version).c_str());
        std::printf("  },\n");
        std::printf("  \"features\": {\n");
        std::printf("    \"gfx_queues\": %u,\n", info.has_gfx_queue);
        std::printf("    \"compute_queues\": %u,\n", info.has_compute_queues);
        std::printf("    \"sdma_queues\": %u,\n", info.has_sdma_queues);
        std::printf("    \"gfx12_dcc\": %s,\n", info.has_dcc ? "true" : "false");
        std::printf("    \"huge_pages\": %s,\n", info.has_huge_pages ? "true" : "false");
        std::printf("    \"display_active\": %s\n", info.has_display ? "true" : "false");
        std::printf("  }\n");
        std::printf("}\n");
        return 0;
    }

    std::printf("======================================================================\n");
    std::printf(" RDNA4intosh GPU Device Information\n");
    std::printf("======================================================================\n");
    std::printf("  ASIC Name          : %s\n", dev_name.c_str());
    std::printf("  Backend            : %s\n", dev.backend_desc().c_str());
    std::printf("  UAPI Version       : %u.%u\n", info.uapi_version_major, info.uapi_version_minor);
    std::printf("  PCI ID / Rev       : %04x:%04x (rev 0x%02x) @ %04x:%02x:%02x.%u\n",
                info.vendor_id, info.device_id, info.revision_id,
                info.pci_domain, info.pci_bus, info.pci_dev, info.pci_func);
    std::printf("  Family / Ext Rev   : %u (GC_12_0_0 / GFX1200) / 0x%02x\n",
                info.family_id, info.chip_external_rev);
    std::printf("  eGPU Tunnel        : %s\n",
                info.is_egpu_tunnel ? "Yes (Thunderbolt PCIe Tunnel)" : "No (Native PCIe / Direct)");
    std::printf("  Display Engine     : %s\n",
                info.has_display ? "Active (DCN 4.0.1)" : "Headless eGPU / Inactive");

    std::printf("\n[IP Discovery Versions]\n");
    std::printf("  GC    : %-10s   SDMA  : %-10s   PSP   : %-10s   SMU : %s\n",
                ip_ver_str(info.ip_gc_ver).c_str(),
                ip_ver_str(info.ip_sdma_ver).c_str(),
                ip_ver_str(info.ip_psp_ver).c_str(),
                ip_ver_str(info.ip_smu_ver).c_str());
    std::printf("  DCN   : %-10s   MMHUB : %-10s   IH    : %-10s   VCN : %s\n",
                ip_ver_str(info.ip_dcn_ver).c_str(),
                ip_ver_str(info.ip_mmhub_ver).c_str(),
                ip_ver_str(info.ip_ih_ver).c_str(),
                ip_ver_str(info.ip_vcn_ver).c_str());

    std::printf("\n[Compute & Raster Geometry]\n");
    std::printf("  Compute Units      : %u Active CUs (%u SE x %u SH/SE x %u CU/SH)\n",
                info.num_active_cu, info.num_se, info.num_sh_per_se, info.num_cu_per_sh);
    std::printf("  Stream Processors  : %u SPs (%u SIMDs/CU, %u max wave64/SIMD)\n",
                info.num_active_cu * 64u, info.simds_per_cu, info.max_wave64_per_simd);
    std::printf("  Render Backends    : %u RB pipes (%u ROPs)  |  GB_ADDR_CONFIG: 0x%08x\n",
                info.num_rb_pipes, info.num_rb_pipes * 8u, info.gb_addr_config);
    std::printf("  Queues             : %u GFX, %u Async Compute, %u SDMA\n",
                info.has_gfx_queue, info.has_compute_queues, info.has_sdma_queues);

    std::printf("\n[VRAM, ReBAR & Caches]\n");
    std::printf("  Total VRAM         : %s (%s, %u-bit)\n",
                format_bytes(info.vram_size).c_str(),
                vram_type_name(info.vram_type), info.vram_bit_width);
    std::printf("  ReBAR Visible Win  : %s (%s)\n",
                format_bytes(info.vram_cpu_visible_size).c_str(),
                full_rebar ? "Full ReBAR Active" : "Legacy 256 MiB Aperture");
    std::printf("  MALL / L2 Cache    : %s Infinity Cache (MALL)  |  %s L2\n",
                format_bytes(info.mall_size_bytes).c_str(),
                format_bytes(info.l2_cache_size_bytes).c_str());
    std::printf("  VRAM / GTT Usage   : %s / %s  (GTT Aperture: %s)\n",
                format_bytes(info.vram_usage).c_str(),
                format_bytes(info.gtt_usage).c_str(),
                format_bytes(info.gtt_size).c_str());
    std::printf("  GPUVA Range        : %s .. %s\n",
                hex64_str(info.va_start).c_str(), hex64_str(info.va_end).c_str());
    std::printf("  Memory Features    : GFX12 DCC=%s  |  64KB/2MB Huge Pages=%s\n",
                info.has_dcc ? "ON" : "OFF", info.has_huge_pages ? "ON" : "OFF");

    std::printf("\n[Clocks & Firmware Versions]\n");
    std::printf("  GFXCLK             : %u MHz current / %u MHz boost max\n",
                info.cur_engine_clk_khz / 1000u, info.max_engine_clk_khz / 1000u);
    std::printf("  UCLK (GDDR6)       : %u MHz current / %u MHz max (%.1f Gbps)\n",
                info.cur_memory_clk_khz / 1000u, info.max_memory_clk_khz / 1000u,
                (static_cast<double>(info.max_memory_clk_khz) / 1000.0) * 16.0 / 1000.0);
    std::printf("  Firmware           : PFP=0x%08x  ME=0x%08x  MEC=0x%08x  MES=0x%08x\n",
                info.pfp_fw_version, info.me_fw_version, info.mec_fw_version, info.mes_fw_version);
    std::printf("                       SDMA=0x%08x SMU=0x%08x DMUB=0x%08x\n",
                info.sdma_fw_version, info.smu_fw_version, info.dmub_fw_version);
    std::printf("======================================================================\n");
    return 0;
}

/* =========================================================================
 * Subcommand 2: clocks [--json]
 * ========================================================================= */
static void print_smu_telemetry(const struct rdna4_uapi_smu_out &t, bool json_mode) {
    const double power_w = static_cast<double>(t.power_mw) / 1000.0;
    const double gddr6_gbps = (static_cast<double>(t.uclk_mhz) * 16.0) / 1000.0;

    if (json_mode) {
        std::printf("{\n");
        std::printf("  \"gfxclk_mhz\": %u,\n", t.gfxclk_mhz);
        std::printf("  \"uclk_mhz\": %u,\n", t.uclk_mhz);
        std::printf("  \"gddr6_effective_gbps\": %.2f,\n", gddr6_gbps);
        std::printf("  \"fclk_mhz\": %u,\n", t.fclk_mhz);
        std::printf("  \"socclk_mhz\": %u,\n", t.socclk_mhz);
        std::printf("  \"temp_edge_c\": %u,\n", t.temp_edge_c);
        std::printf("  \"temp_hotspot_c\": %u,\n", t.temp_hotspot_c);
        std::printf("  \"temp_mem_c\": %u,\n", t.temp_mem_c);
        std::printf("  \"power_w\": %.2f,\n", power_w);
        std::printf("  \"power_mw\": %u,\n", t.power_mw);
        std::printf("  \"fan_rpm\": %u,\n", t.fan_rpm);
        std::printf("  \"gfx_busy_pct\": %u,\n", t.gfx_busy_pct);
        std::printf("  \"mem_busy_pct\": %u,\n", t.mem_busy_pct);
        std::printf("  \"gfxoff_enabled\": %s,\n", t.gfxoff_enabled ? "true" : "false");
        std::printf("  \"active_profile_id\": %u,\n", t.active_profile);
        std::printf("  \"active_profile\": \"%s\",\n", smu_profile_name(t.active_profile));
        std::printf("  \"smu_fw_version\": \"%s\"\n", hex32_str(t.smu_fw_version).c_str());
        std::printf("}\n");
        return;
    }

    std::printf("======================================================================\n");
    std::printf(" SMU 14.0.2 Live Clocks & Telemetry\n");
    std::printf("======================================================================\n");
    std::printf("  GFXCLK             : %4u MHz\n", t.gfxclk_mhz);
    std::printf("  UCLK (GDDR6)       : %4u MHz (%.1f Gbps effective)\n", t.uclk_mhz, gddr6_gbps);
    std::printf("  FCLK               : %4u MHz\n", t.fclk_mhz);
    std::printf("  SOCCLK             : %4u MHz\n", t.socclk_mhz);
    std::printf("  Temperatures       : Edge %u C  |  Hotspot %u C  |  VRAM %u C\n",
                t.temp_edge_c, t.temp_hotspot_c, t.temp_mem_c);
    std::printf("  Power / Fan        : %.2f W (%u mW)  |  %u RPM\n",
                power_w, t.power_mw, t.fan_rpm);
    std::printf("  Utilization        : GPU Busy %u%%  |  Memory Busy %u%%\n",
                t.gfx_busy_pct, t.mem_busy_pct);
    std::printf("  GFXOFF State       : %s\n", t.gfxoff_enabled ? "ENABLED" : "DISABLED");
    std::printf("  Active DPM Profile : %u — %s\n", t.active_profile, smu_profile_name(t.active_profile));
    std::printf("  SMU FW Version     : 0x%08x\n", t.smu_fw_version);
    std::printf("======================================================================\n");
}

static int cmd_clocks(Rdna4Transport &dev, bool json_mode) {
    struct rdna4_uapi_smu_in in {};
    struct rdna4_uapi_smu_out out {};
    in.opcode = RDNA4_SMU_OP_GET_TELEMETRY;
    size_t out_sz = sizeof(out);

    int rc = dev.call(RDNA4_UC_SMU_PERF_OP, &in, sizeof(in), &out, &out_sz);
    if (rc != 0) {
        std::fprintf(stderr, "rdna4ctl clocks: RDNA4_UC_SMU_PERF_OP failed: %s\n",
                     format_rc(rc, dev.is_sim()).c_str());
        print_actionable_hint(dev, "clocks", rc);
        return 1;
    }
    print_smu_telemetry(out, json_mode);
    return 0;
}

/* =========================================================================
 * Subcommand 3: set-perf <auto|3d|high> [--min-mhz N] [--max-mhz N] [--json]
 * ========================================================================= */
static int cmd_set_perf(Rdna4Transport &dev, const std::vector<std::string> &args, bool json_mode) {
    if (args.empty()) {
        std::fprintf(stderr,
                     "Usage: rdna4ctl set-perf <auto|3d|high> [--min-mhz N] [--max-mhz N]\n");
        return 2;
    }

    uint32_t profile = 0u;
    std::string mode = args[0];
    std::transform(mode.begin(), mode.end(), mode.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (mode == "auto" || mode == "default" || mode == "0") {
        profile = 0u;
    } else if (mode == "3d" || mode == "fullscreen3d" || mode == "1") {
        profile = 1u;
    } else if (mode == "high" || mode == "peak" || mode == "2") {
        profile = 2u;
    } else {
        std::fprintf(stderr, "Invalid profile '%s'. Expected: auto, 3d, or high.\n",
                     args[0].c_str());
        return 2;
    }

    bool set_clocks = false;
    uint32_t min_mhz = 0u;
    uint32_t max_mhz = 0u;

    for (size_t i = 1u; i < args.size(); ++i) {
        if (args[i] == "--min-mhz" && i + 1u < args.size()) {
            min_mhz = static_cast<uint32_t>(std::strtoul(args[++i].c_str(), nullptr, 10));
            set_clocks = true;
        } else if (args[i] == "--max-mhz" && i + 1u < args.size()) {
            max_mhz = static_cast<uint32_t>(std::strtoul(args[++i].c_str(), nullptr, 10));
            set_clocks = true;
        } else {
            std::fprintf(stderr, "Unknown set-perf option: %s\n", args[i].c_str());
            return 2;
        }
    }

    if (set_clocks && min_mhz > 0u && max_mhz > 0u && min_mhz > max_mhz) {
        std::fprintf(stderr, "Invalid clock range: --min-mhz (%u) > --max-mhz (%u)\n",
                     min_mhz, max_mhz);
        return 2;
    }

    /* Capture pre-transition clocks */
    struct rdna4_uapi_smu_in before_in {};
    struct rdna4_uapi_smu_out before_out {};
    before_in.opcode = RDNA4_SMU_OP_GET_TELEMETRY;
    size_t out_sz = sizeof(before_out);
    (void)dev.call(RDNA4_UC_SMU_PERF_OP, &before_in, sizeof(before_in), &before_out, &out_sz);

    /* Apply SMU 14.0.2 DPM workload profile */
    struct rdna4_uapi_smu_in prof_in {};
    struct rdna4_uapi_smu_out after_out {};
    prof_in.opcode  = RDNA4_SMU_OP_SET_PROFILE;
    prof_in.profile = profile;
    out_sz = sizeof(after_out);
    int rc = dev.call(RDNA4_UC_SMU_PERF_OP, &prof_in, sizeof(prof_in), &after_out, &out_sz);
    if (rc != 0) {
        std::fprintf(stderr, "rdna4ctl set-perf: RDNA4_SMU_OP_SET_PROFILE failed: %s\n",
                     format_rc(rc, dev.is_sim()).c_str());
        print_actionable_hint(dev, "set-perf", rc);
        return 1;
    }

    /* Optional manual GFXCLK soft-min / hard-max override */
    if (set_clocks) {
        struct rdna4_uapi_smu_in clk_in {};
        clk_in.opcode         = RDNA4_SMU_OP_SET_CLOCKS;
        clk_in.min_gfxclk_mhz = min_mhz;
        clk_in.max_gfxclk_mhz = max_mhz;
        out_sz = sizeof(after_out);
        rc = dev.call(RDNA4_UC_SMU_PERF_OP, &clk_in, sizeof(clk_in), &after_out, &out_sz);
        if (rc != 0) {
            std::fprintf(stderr, "rdna4ctl set-perf: RDNA4_SMU_OP_SET_CLOCKS failed: %s\n",
                         format_rc(rc, dev.is_sim()).c_str());
            print_actionable_hint(dev, "set-perf", rc);
            return 1;
        }
    }

    /* Live readback verification */
    struct rdna4_uapi_smu_in verify_in {};
    struct rdna4_uapi_smu_out verify_out {};
    verify_in.opcode = RDNA4_SMU_OP_GET_TELEMETRY;
    out_sz = sizeof(verify_out);
    rc = dev.call(RDNA4_UC_SMU_PERF_OP, &verify_in, sizeof(verify_in), &verify_out, &out_sz);
    if (rc == 0) {
        after_out = verify_out;
    }

    if (json_mode) {
        std::printf("{\n");
        std::printf("  \"requested_profile_id\": %u,\n", profile);
        std::printf("  \"requested_profile\": \"%s\",\n", smu_profile_name(profile));
        std::printf("  \"custom_clocks_applied\": %s,\n", set_clocks ? "true" : "false");
        std::printf("  \"before\": { \"gfxclk_mhz\": %u, \"uclk_mhz\": %u, \"profile_id\": %u },\n",
                    before_out.gfxclk_mhz, before_out.uclk_mhz, before_out.active_profile);
        std::printf("  \"after\": { \"gfxclk_mhz\": %u, \"uclk_mhz\": %u, \"fclk_mhz\": %u, "
                    "\"socclk_mhz\": %u, \"profile_id\": %u, \"profile\": \"%s\" }\n",
                    after_out.gfxclk_mhz, after_out.uclk_mhz, after_out.fclk_mhz,
                    after_out.socclk_mhz, after_out.active_profile,
                    smu_profile_name(after_out.active_profile));
        std::printf("}\n");
        return 0;
    }

    std::printf("SMU 14.0.2 DPM Profile Updated:\n");
    std::printf("  Profile : %u (%s) -> %u (%s)\n",
                before_out.active_profile, smu_profile_name(before_out.active_profile),
                after_out.active_profile, smu_profile_name(after_out.active_profile));
    if (set_clocks) {
        std::printf("  Clocks  : requested min=%u MHz, max=%u MHz\n", min_mhz, max_mhz);
    }
    std::printf("  GFXCLK  : %u MHz -> %u MHz (verified live)\n",
                before_out.gfxclk_mhz, after_out.gfxclk_mhz);
    std::printf("  UCLK    : %u MHz -> %u MHz (%.1f Gbps GDDR6)\n",
                before_out.uclk_mhz, after_out.uclk_mhz,
                (static_cast<double>(after_out.uclk_mhz) * 16.0) / 1000.0);
    return 0;
}

/* =========================================================================
 * Subcommand 4: stats [--json]
 * ========================================================================= */
static int cmd_stats(Rdna4Transport &dev, bool json_mode) {
    struct rdna4_uapi_debug_stats st {};
    size_t out_sz = sizeof(st);
    int rc = dev.call(RDNA4_UC_DEBUG_STATS, nullptr, 0u, &st, &out_sz);
    if (rc != 0) {
        std::fprintf(stderr, "rdna4ctl stats: RDNA4_UC_DEBUG_STATS failed: %s\n",
                     format_rc(rc, dev.is_sim()).c_str());
        print_actionable_hint(dev, "stats", rc);
        return 1;
    }

    struct rdna4_sim_stats sim_st {};
    bool has_sim_st = dev.get_sim_stats(&sim_st);

    if (json_mode) {
        std::printf("{\n");
        std::printf("  \"total_submits\": %" PRIu64 ",\n", st.total_submits);
        std::printf("  \"gfx_submits\": %" PRIu64 ",\n", st.gfx_submits);
        std::printf("  \"compute_submits\": %" PRIu64 ",\n", st.compute_submits);
        std::printf("  \"sdma_submits\": %" PRIu64 ",\n", st.sdma_submits);
        std::printf("  \"total_fences_signaled\": %" PRIu64 ",\n", st.total_fences_signaled);
        std::printf("  \"total_irqs\": %" PRIu64 ",\n", st.total_irqs);
        std::printf("  \"total_vm_faults\": %" PRIu64 ",\n", st.total_vm_faults);
        std::printf("  \"last_vm_fault_addr\": \"%s\",\n", hex64_str(st.last_vm_fault_addr).c_str());
        std::printf("  \"last_vm_fault_status\": \"%s\",\n", hex32_str(st.last_vm_fault_status).c_str());
        std::printf("  \"queue_resets\": %u,\n", st.queue_resets);
        std::printf("  \"gfx_wptr\": %" PRIu64 ",\n", st.gfx_wptr);
        std::printf("  \"gfx_rptr\": %" PRIu64 ",\n", st.gfx_rptr);
        std::printf("  \"sdma0_wptr\": %" PRIu64 ",\n", st.sdma0_wptr);
        std::printf("  \"sdma0_rptr\": %" PRIu64 ",\n", st.sdma0_rptr);
        std::printf("  \"vram_allocated_bytes\": %" PRIu64 ",\n", st.vram_allocated_bytes);
        std::printf("  \"vram_visible_allocated_bytes\": %" PRIu64 ",\n", st.vram_visible_allocated_bytes);
        std::printf("  \"gtt_allocated_bytes\": %" PRIu64 ",\n", st.gtt_allocated_bytes);
        std::printf("  \"avg_submit_latency_ns\": %" PRIu64 ",\n", st.avg_submit_latency_ns);
        std::printf("  \"active_clients\": %u,\n", st.active_clients);
        std::printf("  \"active_bos\": %u,\n", st.active_bos);
        std::printf("  \"active_vmids\": %u,\n", st.active_vmids);
        std::printf("  \"display_flips\": %u", st.display_flips);
        if (has_sim_st) {
            std::printf(",\n  \"sim_hw_counters\": {\n");
            std::printf("    \"psp_fw_loaded_count\": %u,\n", sim_st.psp_fw_loaded_count);
            std::printf("    \"smu_msgs_processed\": %u,\n", sim_st.smu_msgs_processed);
            std::printf("    \"mes_queues_added\": %u,\n", sim_st.mes_queues_added);
            std::printf("    \"mes_resets\": %u,\n", sim_st.mes_resets);
            std::printf("    \"pm4_packets_parsed\": %" PRIu64 ",\n", sim_st.pm4_packets_parsed);
            std::printf("    \"pm4_ibs_executed\": %" PRIu64 ",\n", sim_st.pm4_ibs_executed);
            std::printf("    \"vm_translations\": %" PRIu64 ",\n", sim_st.vm_translations);
            std::printf("    \"doorbell_writes\": %" PRIu64 "\n", sim_st.doorbell_writes);
            std::printf("  }\n");
        } else {
            std::printf("\n");
        }
        std::printf("}\n");
        return 0;
    }

    std::printf("======================================================================\n");
    std::printf(" RDNA4Core Driver & Ring Statistics\n");
    std::printf("======================================================================\n");
    std::printf("  Submissions        : %" PRIu64 " total (GFX=%" PRIu64 ", Compute=%" PRIu64 ", SDMA=%" PRIu64 ")\n",
                st.total_submits, st.gfx_submits, st.compute_submits, st.sdma_submits);
    std::printf("  Avg Submit Latency : %" PRIu64 " ns (%.2f us)\n",
                st.avg_submit_latency_ns, static_cast<double>(st.avg_submit_latency_ns) / 1000.0);
    std::printf("  Fences Signaled    : %" PRIu64 "   |  Total IH7 IRQs : %" PRIu64 "\n",
                st.total_fences_signaled, st.total_irqs);
    std::printf("  Queue Resets       : %u   |  Display Flips  : %u\n",
                st.queue_resets, st.display_flips);
    std::printf("  GFX Ring Pointers  : wptr=%" PRIu64 "  rptr=%" PRIu64 "\n",
                st.gfx_wptr, st.gfx_rptr);
    std::printf("  SDMA0 Ring Ptrs    : wptr=%" PRIu64 "  rptr=%" PRIu64 "\n",
                st.sdma0_wptr, st.sdma0_rptr);
    std::printf("  VM Faults          : %" PRIu64 " (last addr=%s, status=0x%08x)\n",
                st.total_vm_faults, hex64_str(st.last_vm_fault_addr).c_str(),
                st.last_vm_fault_status);
    std::printf("  VRAM Allocated     : %s (CPU-visible: %s)\n",
                format_bytes(st.vram_allocated_bytes).c_str(),
                format_bytes(st.vram_visible_allocated_bytes).c_str());
    std::printf("  GTT Allocated      : %s\n", format_bytes(st.gtt_allocated_bytes).c_str());
    std::printf("  Active Resources   : clients=%u, BOs=%u, VMIDs=%u\n",
                st.active_clients, st.active_bos, st.active_vmids);
    if (has_sim_st) {
        std::printf("\n[Virtual Navi 44 Silicon Counters]\n");
        std::printf("  PSP FW Loaded      : %u blobs   |  SMU Msgs   : %u\n",
                    sim_st.psp_fw_loaded_count, sim_st.smu_msgs_processed);
        std::printf("  MES Queues Added   : %u         |  MES Resets : %u\n",
                    sim_st.mes_queues_added, sim_st.mes_resets);
        std::printf("  PM4 Packets / IBs  : %" PRIu64 " / %" PRIu64 "   |  Doorbells  : %" PRIu64 "\n",
                    sim_st.pm4_packets_parsed, sim_st.pm4_ibs_executed, sim_st.doorbell_writes);
        std::printf("  GMC12 Translations : %" PRIu64 " (64K=%" PRIu64 ", 2M=%" PRIu64 ", DCC=%" PRIu64 ")\n",
                    sim_st.vm_translations, sim_st.vm_huge_64k_translations,
                    sim_st.vm_huge_2m_translations, sim_st.vm_dcc_translations);
    }
    std::printf("======================================================================\n");
    return 0;
}

/* =========================================================================
 * Subcommand 5: reset-queue <gfx|compute|sdma> [inst] [--json]
 * ========================================================================= */
static int cmd_reset_queue(Rdna4Transport &dev, const std::vector<std::string> &args, bool json_mode) {
    if (args.empty()) {
        std::fprintf(stderr, "Usage: rdna4ctl reset-queue <gfx|compute|sdma> [inst]\n");
        return 2;
    }

    std::string eng = args[0];
    std::transform(eng.begin(), eng.end(), eng.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    uint32_t ip_type = 0u;
    uint32_t max_inst = 0u;
    if (eng == "gfx") {
        ip_type = RDNA4_HW_IP_GFX;
        max_inst = 0u;
    } else if (eng == "compute" || eng == "comp") {
        ip_type = RDNA4_HW_IP_COMPUTE;
        max_inst = 3u;
    } else if (eng == "sdma" || eng == "dma") {
        ip_type = RDNA4_HW_IP_DMA;
        max_inst = 1u;
    } else {
        std::fprintf(stderr, "Invalid queue engine '%s'. Expected: gfx, compute, or sdma.\n",
                     args[0].c_str());
        return 2;
    }

    uint32_t inst = 0u;
    if (args.size() >= 2u) {
        inst = static_cast<uint32_t>(std::strtoul(args[1].c_str(), nullptr, 10));
    }
    if (inst > max_inst) {
        std::fprintf(stderr, "Invalid instance %u for engine '%s' (valid range: 0..%u)\n",
                     inst, eng.c_str(), max_inst);
        return 2;
    }

    struct rdna4_uapi_debug_stats before_st {}, after_st {};
    size_t st_sz = sizeof(before_st);
    (void)dev.call(RDNA4_UC_DEBUG_STATS, nullptr, 0u, &before_st, &st_sz);

    uint32_t payload[2] = { ip_type, inst };
    int rc = dev.call(RDNA4_UC_RING_RESET, payload, sizeof(payload), nullptr, nullptr);
    if (rc != 0) {
        std::fprintf(stderr, "rdna4ctl reset-queue: RDNA4_UC_RING_RESET(%s[%u]) failed: %s\n",
                     eng.c_str(), inst, format_rc(rc, dev.is_sim()).c_str());
        print_actionable_hint(dev, "reset-queue", rc);
        return 1;
    }

    st_sz = sizeof(after_st);
    (void)dev.call(RDNA4_UC_DEBUG_STATS, nullptr, 0u, &after_st, &st_sz);

    if (json_mode) {
        std::printf("{\n");
        std::printf("  \"engine\": \"%s\",\n", eng.c_str());
        std::printf("  \"ip_type\": %u,\n", ip_type);
        std::printf("  \"instance\": %u,\n", inst);
        std::printf("  \"status\": \"OK\",\n");
        std::printf("  \"queue_resets_before\": %u,\n", before_st.queue_resets);
        std::printf("  \"queue_resets_after\": %u\n", after_st.queue_resets);
        std::printf("}\n");
        return 0;
    }

    std::printf("MES 12.0 Per-Queue Soft Reset Succeeded:\n");
    std::printf("  Target Queue : %s[%u] (ip_type=%u)\n", eng.c_str(), inst, ip_type);
    std::printf("  Queue Resets : %u -> %u\n", before_st.queue_resets, after_st.queue_resets);
    return 0;
}

/* =========================================================================
 * Subcommand 6: verify-fw [dir] [--json]
 * Lightweight parser for firmware/navi44/MANIFEST.json + SHA-256 + AMD header
 * ========================================================================= */
struct FwManifestEntry {
    std::string filename;
    uint64_t    file_size_bytes   = 0ULL;
    std::string sha256;
    uint32_t    hdr_size_bytes    = 0u;
    uint32_t    hdr_ver_major     = 0u;
    uint32_t    hdr_ver_minor     = 0u;
    uint32_t    ip_ver_major      = 0u;
    uint32_t    ip_ver_minor      = 0u;
    uint32_t    ucode_version     = 0u;
    uint32_t    ucode_size_bytes  = 0u;
    uint32_t    ucode_offset      = 0u;
};

static bool extract_json_string(const std::string &block, const std::string &key, std::string &out) {
    std::string needle = "\"" + key + "\"";
    size_t pos = block.find(needle);
    if (pos == std::string::npos) return false;
    pos = block.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    size_t q1 = block.find('\"', pos + 1u);
    if (q1 == std::string::npos) return false;
    size_t q2 = block.find('\"', q1 + 1u);
    if (q2 == std::string::npos) return false;
    out = block.substr(q1 + 1u, q2 - q1 - 1u);
    return true;
}

static bool extract_json_uint64(const std::string &block, const std::string &key, uint64_t &out) {
    std::string needle = "\"" + key + "\"";
    size_t pos = block.find(needle);
    if (pos == std::string::npos) return false;
    pos = block.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < block.size() && (block[pos] == ' ' || block[pos] == '\t' || block[pos] == '\n')) {
        ++pos;
    }
    if (pos >= block.size() || !std::isdigit(static_cast<unsigned char>(block[pos]))) return false;
    out = std::strtoull(block.c_str() + pos, nullptr, 10);
    return true;
}

static bool parse_fw_manifest(const std::string &json_text,
                              std::string &license_file,
                              std::string &license_sha256,
                              std::vector<FwManifestEntry> &entries) {
    (void)extract_json_string(json_text, "license_file", license_file);
    (void)extract_json_string(json_text, "license_sha256", license_sha256);

    size_t arr_pos = json_text.find("\"firmware\"");
    if (arr_pos == std::string::npos) return false;
    arr_pos = json_text.find('[', arr_pos);
    if (arr_pos == std::string::npos) return false;

    size_t cur = arr_pos + 1u;
    while (cur < json_text.size()) {
        size_t obj_start = json_text.find('{', cur);
        if (obj_start == std::string::npos) break;

        /* Find matching closing brace accounting for nested common_header {} */
        int depth = 0;
        size_t obj_end = obj_start;
        for (; obj_end < json_text.size(); ++obj_end) {
            if (json_text[obj_end] == '{') ++depth;
            else if (json_text[obj_end] == '}') {
                --depth;
                if (depth == 0) break;
            }
        }
        if (depth != 0) break;

        std::string obj = json_text.substr(obj_start, obj_end - obj_start + 1u);
        FwManifestEntry e;
        if (extract_json_string(obj, "filename", e.filename) &&
            extract_json_string(obj, "sha256", e.sha256)) {
            uint64_t tmp = 0ULL;
            if (extract_json_uint64(obj, "file_size_bytes", tmp)) e.file_size_bytes = tmp;
            if (extract_json_uint64(obj, "header_size_bytes", tmp)) e.hdr_size_bytes = static_cast<uint32_t>(tmp);
            if (extract_json_uint64(obj, "header_version_major", tmp)) e.hdr_ver_major = static_cast<uint32_t>(tmp);
            if (extract_json_uint64(obj, "header_version_minor", tmp)) e.hdr_ver_minor = static_cast<uint32_t>(tmp);
            if (extract_json_uint64(obj, "ip_version_major", tmp)) e.ip_ver_major = static_cast<uint32_t>(tmp);
            if (extract_json_uint64(obj, "ip_version_minor", tmp)) e.ip_ver_minor = static_cast<uint32_t>(tmp);
            if (extract_json_uint64(obj, "ucode_version", tmp)) e.ucode_version = static_cast<uint32_t>(tmp);
            if (extract_json_uint64(obj, "ucode_size_bytes", tmp)) e.ucode_size_bytes = static_cast<uint32_t>(tmp);
            if (extract_json_uint64(obj, "ucode_array_offset_bytes", tmp)) e.ucode_offset = static_cast<uint32_t>(tmp);
            entries.push_back(e);
        }

        cur = obj_end + 1u;
        size_t next_bracket = json_text.find(']', cur);
        size_t next_brace = json_text.find('{', cur);
        if (next_brace == std::string::npos ||
            (next_bracket != std::string::npos && next_bracket < next_brace)) {
            break;
        }
    }

    return !entries.empty();
}

static int cmd_verify_fw(const std::string &dir_arg, bool json_mode) {
    const std::string fw_dir = resolve_fw_dir(dir_arg);
    const std::string manifest_path = fw_dir + "/MANIFEST.json";

    std::vector<uint8_t> manifest_bytes;
    if (!read_file_bytes(manifest_path, manifest_bytes)) {
        std::fprintf(stderr, "rdna4ctl verify-fw: cannot read %s\n", manifest_path.c_str());
        return 1;
    }
    std::string manifest_str(reinterpret_cast<const char *>(manifest_bytes.data()),
                             manifest_bytes.size());

    std::string lic_file, lic_sha;
    std::vector<FwManifestEntry> entries;
    if (!parse_fw_manifest(manifest_str, lic_file, lic_sha, entries)) {
        std::fprintf(stderr, "rdna4ctl verify-fw: failed to parse %s\n", manifest_path.c_str());
        return 1;
    }

    bool lic_ok = true;
    std::string lic_actual_sha;
    if (!lic_file.empty()) {
        std::vector<uint8_t> lic_data;
        if (!read_file_bytes(fw_dir + "/" + lic_file, lic_data)) {
            lic_ok = false;
        } else {
            lic_actual_sha = Sha256::digest_bytes(lic_data.data(), lic_data.size());
            if (!lic_sha.empty() && lic_actual_sha != lic_sha) {
                lic_ok = false;
            }
        }
    }

    struct VerifyRow {
        std::string filename;
        bool        ok = false;
        uint64_t    actual_size = 0ULL;
        uint16_t    hdr_maj = 0u, hdr_min = 0u;
        uint16_t    ip_maj = 0u, ip_min = 0u;
        uint32_t    ucode_ver = 0u;
        std::string actual_sha256;
        std::string error;
    };

    std::vector<VerifyRow> results;
    results.reserve(entries.size());
    size_t passed = 0u;

    for (const auto &e : entries) {
        VerifyRow r;
        r.filename = e.filename;

        std::vector<uint8_t> blob;
        if (!read_file_bytes(fw_dir + "/" + e.filename, blob)) {
            r.error = "file missing or unreadable";
            results.push_back(r);
            continue;
        }
        r.actual_size = blob.size();
        r.actual_sha256 = Sha256::digest_bytes(blob.data(), blob.size());

        if (blob.size() < sizeof(struct common_firmware_header)) {
            r.error = "file smaller than 32-byte common_firmware_header";
            results.push_back(r);
            continue;
        }

        struct common_firmware_header hdr {};
        std::memcpy(&hdr, blob.data(), sizeof(hdr));
        r.hdr_maj   = hdr.header_version_major;
        r.hdr_min   = hdr.header_version_minor;
        r.ip_maj    = hdr.ip_version_major;
        r.ip_min    = hdr.ip_version_minor;
        r.ucode_ver = hdr.ucode_version;

        std::vector<std::string> errs;
        if (e.file_size_bytes != 0ULL && r.actual_size != e.file_size_bytes) {
            errs.push_back("size mismatch");
        }
        if (r.actual_sha256 != e.sha256) {
            errs.push_back("SHA-256 mismatch");
        }
        if (hdr.size_bytes != r.actual_size) {
            errs.push_back("hdr.size_bytes != file_size");
        }
        if (hdr.header_size_bytes < sizeof(struct common_firmware_header) ||
            hdr.header_size_bytes > hdr.ucode_array_offset_bytes) {
            errs.push_back("invalid hdr.header_size_bytes");
        }
        if (hdr.ucode_array_offset_bytes >= r.actual_size ||
            static_cast<uint64_t>(hdr.ucode_array_offset_bytes) +
                static_cast<uint64_t>(hdr.ucode_size_bytes) > r.actual_size) {
            errs.push_back("ucode payload out of bounds");
        }
        if (hdr.header_version_major != e.hdr_ver_major ||
            hdr.header_version_minor != e.hdr_ver_minor ||
            hdr.ip_version_major != e.ip_ver_major ||
            hdr.ip_version_minor != e.ip_ver_minor ||
            hdr.ucode_version != e.ucode_version) {
            errs.push_back("common_firmware_header metadata mismatch");
        }

        if (errs.empty()) {
            r.ok = true;
            ++passed;
        } else {
            for (size_t i = 0; i < errs.size(); ++i) {
                if (i > 0u) r.error += "; ";
                r.error += errs[i];
            }
        }
        results.push_back(r);
    }

    const bool all_ok = lic_ok && (passed == entries.size());

    if (json_mode) {
        std::printf("{\n");
        std::printf("  \"firmware_dir\": \"%s\",\n", json_escape(fw_dir).c_str());
        std::printf("  \"license_verified\": %s,\n", lic_ok ? "true" : "false");
        std::printf("  \"total_blobs\": %zu,\n", entries.size());
        std::printf("  \"verified_blobs\": %zu,\n", passed);
        std::printf("  \"all_valid\": %s,\n", all_ok ? "true" : "false");
        std::printf("  \"blobs\": [\n");
        for (size_t i = 0; i < results.size(); ++i) {
            const auto &r = results[i];
            std::printf("    { \"filename\": \"%s\", \"valid\": %s, \"size_bytes\": %" PRIu64
                        ", \"header_ver\": \"%u.%u\", \"ip_ver\": \"%u.%u\", "
                        "\"ucode_version\": \"0x%08x\", \"sha256\": \"%s\"",
                        json_escape(r.filename).c_str(), r.ok ? "true" : "false",
                        r.actual_size, r.hdr_maj, r.hdr_min, r.ip_maj, r.ip_min,
                        r.ucode_ver, r.actual_sha256.c_str());
            if (!r.error.empty()) {
                std::printf(", \"error\": \"%s\"", json_escape(r.error).c_str());
            }
            std::printf(" }%s\n", (i + 1u < results.size()) ? "," : "");
        }
        std::printf("  ]\n");
        std::printf("}\n");
        return all_ok ? 0 : 1;
    }

    std::printf("==================================================================================\n");
    std::printf(" Navi 44 Firmware Integrity & AMD common_firmware_header Verification\n");
    std::printf(" Directory: %s\n", fw_dir.c_str());
    std::printf("==================================================================================\n");
    std::printf("  %-24s %9s  %-6s %-6s %-10s  %-16s  %s\n",
                "Firmware Blob", "Size", "Hdr", "IP", "uCode Ver", "SHA-256 Prefix", "Status");
    std::printf("  --------------------------------------------------------------------------------\n");
    for (const auto &r : results) {
        char hdr_s[16], ip_s[16];
        std::snprintf(hdr_s, sizeof(hdr_s), "%u.%u", r.hdr_maj, r.hdr_min);
        std::snprintf(ip_s, sizeof(ip_s), "%u.%u", r.ip_maj, r.ip_min);
        std::string sha_pref = r.actual_sha256.size() >= 16u
                                   ? r.actual_sha256.substr(0, 16)
                                   : r.actual_sha256;
        if (r.ok) {
            std::printf("  %-24s %9" PRIu64 "  %-6s %-6s 0x%08x  %s  PASS\n",
                        r.filename.c_str(), r.actual_size, hdr_s, ip_s,
                        r.ucode_ver, sha_pref.c_str());
        } else {
            std::printf("  %-24s %9" PRIu64 "  %-6s %-6s 0x%08x  %s  FAIL (%s)\n",
                        r.filename.c_str(), r.actual_size, hdr_s, ip_s,
                        r.ucode_ver, sha_pref.c_str(), r.error.c_str());
        }
    }
    std::printf("  --------------------------------------------------------------------------------\n");
    std::printf("  %-24s %9s  %-24s  %-16s  %s\n",
                lic_file.empty() ? "LICENSE.amdgpu" : lic_file.c_str(),
                "-", "AMD Redist License",
                lic_actual_sha.size() >= 16u ? lic_actual_sha.substr(0, 16).c_str() : "-",
                lic_ok ? "PASS" : "FAIL");
    std::printf("==================================================================================\n");
    std::printf("  Summary: %zu/%zu firmware blobs + LICENSE.amdgpu -> %s\n",
                passed, entries.size(), all_ok ? "ALL VERIFIED (PASS)" : "VERIFICATION FAILED");
    return all_ok ? 0 : 1;
}

/* =========================================================================
 * Subcommand 7: bench-submit [count] [--engine gfx|compute|sdma] [--json]
 * Benchmarks raw RDNA4_UC_CS_SUBMIT + fence completion latency & throughput
 * vs. RX 6600 eGPU baseline (92.33 us/CB, 10,700 submits/s, 228.38 us sync)
 * ========================================================================= */
static int cmd_bench_submit(Rdna4Transport &dev, const std::vector<std::string> &args, bool json_mode) {
    uint32_t count = 2000u;
    uint32_t ip_type = RDNA4_HW_IP_GFX;
    std::string engine_name = "gfx";

    for (size_t i = 0u; i < args.size(); ++i) {
        if (args[i] == "--engine" && i + 1u < args.size()) {
            engine_name = args[++i];
            std::transform(engine_name.begin(), engine_name.end(), engine_name.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (engine_name == "gfx")          ip_type = RDNA4_HW_IP_GFX;
            else if (engine_name == "compute") ip_type = RDNA4_HW_IP_COMPUTE;
            else if (engine_name == "sdma")    ip_type = RDNA4_HW_IP_DMA;
            else {
                std::fprintf(stderr, "Invalid --engine '%s' (gfx|compute|sdma)\n", engine_name.c_str());
                return 2;
            }
        } else if (std::isdigit(static_cast<unsigned char>(args[i][0]))) {
            unsigned long v = std::strtoul(args[i].c_str(), nullptr, 10);
            if (v == 0ul || v > 200000ul) {
                std::fprintf(stderr, "Submit count must be between 1 and 200000\n");
                return 2;
            }
            count = static_cast<uint32_t>(v);
        } else {
            std::fprintf(stderr, "Unknown bench-submit argument: %s\n", args[i].c_str());
            return 2;
        }
    }

    /* 1. Create GPU context */
    struct rdna4_uapi_ctx_in ctx_in {};
    struct rdna4_uapi_ctx_out ctx_out {};
    ctx_in.opcode = RDNA4_CTX_OP_ALLOC;
    size_t sz = sizeof(ctx_out);
    int rc = dev.call(RDNA4_UC_CTX_OP, &ctx_in, sizeof(ctx_in), &ctx_out, &sz);
    if (rc != 0) {
        std::fprintf(stderr, "bench-submit: RDNA4_CTX_OP_ALLOC failed: %s\n",
                     format_rc(rc, dev.is_sim()).c_str());
        print_actionable_hint(dev, "bench-submit", rc);
        return 1;
    }
    const uint32_t ctx_id = ctx_out.ctx_id;

    /* 2. Allocate 4 KiB GTT Indirect Buffer (IB) BO, map CPU + GPU VA */
    struct rdna4_uapi_bo_create_in bo_in {};
    struct rdna4_uapi_bo_create_out bo_out {};
    bo_in.size      = 4096ULL;
    bo_in.alignment = 4096ULL;
    bo_in.domains   = RDNA4_DOMAIN_GTT;
    bo_in.flags     = RDNA4_BO_CPU_ACCESS_REQUIRED | RDNA4_BO_CPU_GTT_USWC;
    sz = sizeof(bo_out);
    rc = dev.call(RDNA4_UC_BO_CREATE, &bo_in, sizeof(bo_in), &bo_out, &sz);
    if (rc != 0) {
        std::fprintf(stderr, "bench-submit: RDNA4_UC_BO_CREATE failed: %s\n",
                     format_rc(rc, dev.is_sim()).c_str());
        print_actionable_hint(dev, "bench-submit", rc);
        return 1;
    }

    void *ib_cpu = nullptr;
    uint64_t ib_map_sz = 0ULL;
    rc = dev.mmap_bo(bo_out.mmap_token, &ib_cpu, &ib_map_sz);
    if (rc != 0 || ib_cpu == nullptr) {
        std::fprintf(stderr, "bench-submit: mmap IB BO failed: %s\n",
                     format_rc(rc, dev.is_sim()).c_str());
        print_actionable_hint(dev, "bench-submit", rc);
        return 1;
    }

    /* Populate valid GFX12 PM4 NOP packets (or SDMA NOP packets) */
    uint32_t *ib_dw = static_cast<uint32_t *>(ib_cpu);
    const uint32_t ib_dw_count = 8u;
    const uint32_t nop_word = (ip_type == RDNA4_HW_IP_DMA) ? 0x00000000u : RDNA4_PM4_NOP_DWORD;
    for (uint32_t i = 0; i < ib_dw_count; ++i) {
        ib_dw[i] = nop_word;
    }

    const uint64_t ib_gpu_va = 0x0000000100000000ULL;
    struct rdna4_uapi_va_op_in va_in {};
    va_in.bo_handle    = bo_out.handle;
    va_in.opcode       = RDNA4_VA_OP_MAP;
    va_in.flags        = RDNA4_VM_PAGE_READABLE | RDNA4_VM_PAGE_EXECUTABLE;
    va_in.va_address   = ib_gpu_va;
    va_in.offset_in_bo = 0ULL;
    va_in.map_size     = bo_out.allocated_size;
    rc = dev.call(RDNA4_UC_VA_OP, &va_in, sizeof(va_in), nullptr, nullptr);
    if (rc != 0) {
        std::fprintf(stderr, "bench-submit: RDNA4_UC_VA_OP(MAP) failed: %s\n",
                     format_rc(rc, dev.is_sim()).c_str());
        print_actionable_hint(dev, "bench-submit", rc);
        return 1;
    }

    /* 3. Create timeline syncobj */
    struct rdna4_uapi_syncobj_in so_in {};
    struct rdna4_uapi_syncobj_out so_out {};
    so_in.opcode = RDNA4_SYNCOBJ_CREATE;
    sz = sizeof(so_out);
    rc = dev.call(RDNA4_UC_SYNCOBJ_OP, &so_in, sizeof(so_in), &so_out, &sz);
    if (rc != 0) {
        std::fprintf(stderr, "bench-submit: RDNA4_SYNCOBJ_CREATE failed: %s\n",
                     format_rc(rc, dev.is_sim()).c_str());
        print_actionable_hint(dev, "bench-submit", rc);
        return 1;
    }
    const uint32_t syncobj = so_out.handle;

    auto make_submit = [&](uint64_t timeline_pt) {
        struct rdna4_uapi_cs_submit_in cs {};
        cs.ctx_id                   = ctx_id;
        cs.ip_type                  = ip_type;
        cs.ip_instance              = 0u;
        cs.ring_index               = 0u;
        cs.num_ibs                  = 1u;
        cs.ibs[0].gpu_addr          = ib_gpu_va;
        cs.ibs[0].dw_count          = ib_dw_count;
        cs.ibs[0].flags             = 0u;
        cs.num_signal_syncobjs      = 1u;
        cs.signal_syncobjs[0].handle = syncobj;
        cs.signal_syncobjs[0].point  = timeline_pt;
        return cs;
    };

    auto wait_timeline = [&](uint64_t pt) -> int {
        struct rdna4_uapi_syncobj_in w {};
        struct rdna4_uapi_syncobj_out wout {};
        w.opcode           = RDNA4_SYNCOBJ_WAIT;
        w.count            = 1u;
        w.flags            = 1u; /* WAIT_ALL */
        w.timeout_ns       = 5000000000ULL; /* 5s */
        w.points[0].handle = syncobj;
        w.points[0].point  = pt;
        size_t wsz = sizeof(wout);
        return dev.call(RDNA4_UC_SYNCOBJ_OP, &w, sizeof(w), &wout, &wsz);
    };

    /* 4. Warmup (32 submits + fence wait) so VMID & ring caches are hot */
    uint64_t next_pt = 1ULL;
    for (uint32_t i = 0; i < 32u; ++i) {
        auto cs = make_submit(next_pt++);
        struct rdna4_uapi_cs_submit_out cs_out {};
        size_t csz = sizeof(cs_out);
        rc = dev.call(RDNA4_UC_CS_SUBMIT, &cs, sizeof(cs), &cs_out, &csz);
        if (rc != 0) {
            std::fprintf(stderr, "bench-submit: warmup CS_SUBMIT failed: %s\n",
                         format_rc(rc, dev.is_sim()).c_str());
            print_actionable_hint(dev, "bench-submit", rc);
            return 1;
        }
    }
    rc = wait_timeline(next_pt - 1ULL);
    if (rc != 0) {
        std::fprintf(stderr, "bench-submit: warmup fence wait failed: %s\n",
                     format_rc(rc, dev.is_sim()).c_str());
        print_actionable_hint(dev, "bench-submit", rc);
        return 1;
    }

    /* 5. Pipelined Burst Benchmark (count submits + final fence completion) */
    using Clock = std::chrono::steady_clock;
    std::vector<double> submit_us;
    submit_us.reserve(count);

    const auto burst_t0 = Clock::now();
    for (uint32_t i = 0; i < count; ++i) {
        auto cs = make_submit(next_pt++);
        struct rdna4_uapi_cs_submit_out cs_out {};
        size_t csz = sizeof(cs_out);
        const auto s0 = Clock::now();
        rc = dev.call(RDNA4_UC_CS_SUBMIT, &cs, sizeof(cs), &cs_out, &csz);
        const auto s1 = Clock::now();
        if (rc != 0) {
            std::fprintf(stderr, "bench-submit: CS_SUBMIT #%u failed: %s\n",
                         i, format_rc(rc, dev.is_sim()).c_str());
            print_actionable_hint(dev, "bench-submit", rc);
            return 1;
        }
        submit_us.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
    }
    const auto burst_submit_done = Clock::now();
    rc = wait_timeline(next_pt - 1ULL);
    const auto burst_t1 = Clock::now();
    if (rc != 0) {
        std::fprintf(stderr, "bench-submit: burst final fence wait failed: %s\n",
                     format_rc(rc, dev.is_sim()).c_str());
        print_actionable_hint(dev, "bench-submit", rc);
        return 1;
    }

    const double burst_submit_ms =
        std::chrono::duration<double, std::milli>(burst_submit_done - burst_t0).count();
    const double burst_total_ms =
        std::chrono::duration<double, std::milli>(burst_t1 - burst_t0).count();
    const double safe_count = std::max(static_cast<double>(count), 1.0);
    const double us_per_submit = (burst_total_ms * 1000.0) / safe_count;
    const double submits_per_sec = safe_count / std::max(burst_total_ms / 1000.0, 1e-9);

    std::sort(submit_us.begin(), submit_us.end());
    const double p50_us = submit_us[submit_us.size() / 2u];
    const double p95_us = submit_us[std::min(submit_us.size() - 1u, (submit_us.size() * 95u) / 100u)];
    const double p99_us = submit_us[std::min(submit_us.size() - 1u, (submit_us.size() * 99u) / 100u)];

    /* 6. Synchronous Single-Submit + Fence Roundtrip Benchmark */
    const uint32_t sync_iters = std::min(count, 200u);
    std::vector<double> sync_us;
    sync_us.reserve(sync_iters);
    double sync_sum_us = 0.0;

    for (uint32_t i = 0; i < sync_iters; ++i) {
        const uint64_t pt = next_pt++;
        auto cs = make_submit(pt);
        struct rdna4_uapi_cs_submit_out cs_out {};
        size_t csz = sizeof(cs_out);
        const auto t0 = Clock::now();
        rc = dev.call(RDNA4_UC_CS_SUBMIT, &cs, sizeof(cs), &cs_out, &csz);
        if (rc == 0) {
            rc = wait_timeline(pt);
        }
        const auto t1 = Clock::now();
        if (rc != 0) {
            std::fprintf(stderr, "bench-submit: sync roundtrip #%u failed: %s\n",
                         i, format_rc(rc, dev.is_sim()).c_str());
            print_actionable_hint(dev, "bench-submit", rc);
            return 1;
        }
        double d = std::chrono::duration<double, std::micro>(t1 - t0).count();
        sync_us.push_back(d);
        sync_sum_us += d;
    }
    std::sort(sync_us.begin(), sync_us.end());
    const double sync_avg_us = sync_sum_us / static_cast<double>(sync_iters);
    const double sync_min_us = sync_us.front();
    const double sync_p99_us = sync_us[std::min(sync_us.size() - 1u, (sync_us.size() * 99u) / 100u)];

    /* 7. Snapshot stats before clean teardown */
    struct rdna4_uapi_debug_stats dbg {};
    sz = sizeof(dbg);
    (void)dev.call(RDNA4_UC_DEBUG_STATS, nullptr, 0u, &dbg, &sz);

    /* 8. Leak-free teardown */
    struct rdna4_uapi_syncobj_in so_del {};
    struct rdna4_uapi_syncobj_out so_del_out {};
    so_del.opcode           = RDNA4_SYNCOBJ_DESTROY;
    so_del.count            = 1u;
    so_del.points[0].handle = syncobj;
    sz = sizeof(so_del_out);
    (void)dev.call(RDNA4_UC_SYNCOBJ_OP, &so_del, sizeof(so_del), &so_del_out, &sz);

    va_in.opcode = RDNA4_VA_OP_UNMAP;
    (void)dev.call(RDNA4_UC_VA_OP, &va_in, sizeof(va_in), nullptr, nullptr);
    (void)dev.munmap_bo(bo_out.mmap_token, ib_cpu, ib_map_sz);
    uint32_t bo_handle = bo_out.handle;
    (void)dev.call(RDNA4_UC_BO_DESTROY, &bo_handle, sizeof(bo_handle), nullptr, nullptr);

    ctx_in.opcode = RDNA4_CTX_OP_FREE;
    ctx_in.ctx_id = ctx_id;
    sz = sizeof(ctx_out);
    (void)dev.call(RDNA4_UC_CTX_OP, &ctx_in, sizeof(ctx_in), &ctx_out, &sz);

    const double speedup_latency = kRx6600SubmitUsPerCb / std::max(us_per_submit, 1e-9);
    const double speedup_rate    = submits_per_sec / kRx6600SubmitsPerSec;
    const double speedup_sync    = kRx6600SyncRoundtripUs / std::max(sync_avg_us, 1e-9);
    const bool meets_target      = (us_per_submit < kTargetSubmitUsPerCb &&
                                    submits_per_sec > kTargetSubmitsPerSec);

    if (json_mode) {
        std::printf("{\n");
        std::printf("  \"backend\": \"%s\",\n", json_escape(dev.backend_desc()).c_str());
        std::printf("  \"is_simulated\": %s,\n", dev.is_sim() ? "true" : "false");
        std::printf("  \"engine\": \"%s\",\n", engine_name.c_str());
        std::printf("  \"burst_count\": %u,\n", count);
        std::printf("  \"burst_submit_ms\": %.3f,\n", burst_submit_ms);
        std::printf("  \"burst_total_ms\": %.3f,\n", burst_total_ms);
        std::printf("  \"avg_us_per_submit\": %.3f,\n", us_per_submit);
        std::printf("  \"p50_us\": %.3f,\n", p50_us);
        std::printf("  \"p95_us\": %.3f,\n", p95_us);
        std::printf("  \"p99_us\": %.3f,\n", p99_us);
        std::printf("  \"submits_per_sec\": %.1f,\n", submits_per_sec);
        std::printf("  \"sync_iters\": %u,\n", sync_iters);
        std::printf("  \"sync_avg_us\": %.3f,\n", sync_avg_us);
        std::printf("  \"sync_min_us\": %.3f,\n", sync_min_us);
        std::printf("  \"sync_p99_us\": %.3f,\n", sync_p99_us);
        std::printf("  \"vm_faults\": %" PRIu64 ",\n", dbg.total_vm_faults);
        std::printf("  \"fences_signaled\": %" PRIu64 ",\n", dbg.total_fences_signaled);
        std::printf("  \"vs_rx6600_baseline\": {\n");
        std::printf("    \"rx6600_us_per_cb\": %.4f,\n", kRx6600SubmitUsPerCb);
        std::printf("    \"rx6600_submits_per_sec\": %.1f,\n", kRx6600SubmitsPerSec);
        std::printf("    \"rx6600_sync_roundtrip_us\": %.3f,\n", kRx6600SyncRoundtripUs);
        std::printf("    \"latency_speedup_x\": %.2f,\n", speedup_latency);
        std::printf("    \"throughput_speedup_x\": %.2f,\n", speedup_rate);
        std::printf("    \"sync_roundtrip_speedup_x\": %.2f,\n", speedup_sync);
        std::printf("    \"meets_target_gate\": %s\n", meets_target ? "true" : "false");
        std::printf("  }\n");
        std::printf("}\n");
        return (dbg.total_vm_faults == 0ULL) ? 0 : 1;
    }

    std::printf("======================================================================\n");
    std::printf(" RDNA4intosh Command Submission Benchmark (%u submits on %s)\n",
                count, engine_name.c_str());
    std::printf(" Backend: %s\n", dev.backend_desc().c_str());
    std::printf("======================================================================\n");
    std::printf("  [Pipelined Burst + Fence Completion]\n");
    std::printf("    Total Wall Time     : %.3f ms (submit loop: %.3f ms)\n",
                burst_total_ms, burst_submit_ms);
    std::printf("    Avg Latency         : %.3f us/submit  (p50=%.2f  p95=%.2f  p99=%.2f us)\n",
                us_per_submit, p50_us, p95_us, p99_us);
    std::printf("    Sustained Rate      : %.1f submits/sec\n", submits_per_sec);
    std::printf("\n  [Synchronous Single-Submit + Fence Roundtrip (%u iters)]\n", sync_iters);
    std::printf("    Avg / Min / p99     : %.3f us  /  %.3f us  /  %.3f us\n",
                sync_avg_us, sync_min_us, sync_p99_us);
    std::printf("\n  [Integrity Verification]\n");
    std::printf("    Submits Completed   : %" PRIu64 " (seqno=%" PRIu64 ")  |  IRQ Fences : %" PRIu64 "  |  VM Faults : %" PRIu64 " (%s)\n",
                dbg.total_submits, next_pt - 1ULL, dbg.total_fences_signaled, dbg.total_vm_faults,
                dbg.total_vm_faults == 0ULL ? "PASS" : "FAIL");
    std::printf("\n  [Comparison vs. RX 6600 eGPU Baseline (AMDRadeonX6000MTLDriver)]\n");
    std::printf("    Metric               | RX 6600 Base  | Target Gate   | Measured      | Ratio vs Base\n");
    std::printf("    ---------------------+---------------+---------------+---------------+--------------\n");
    std::printf("    Latency (us/submit)  | %9.2f us  | < %7.1f us  | %9.2f us  | %.2fx %s\n",
                kRx6600SubmitUsPerCb, kTargetSubmitUsPerCb, us_per_submit, speedup_latency,
                speedup_latency >= 1.0 ? "faster" : "(sim SW)");
    std::printf("    Rate (submits/sec)   | %11.1f   | > %9.0f   | %11.1f   | %.2fx %s\n",
                kRx6600SubmitsPerSec, kTargetSubmitsPerSec, submits_per_sec, speedup_rate,
                speedup_rate >= 1.0 ? "higher" : "(sim SW)");
    std::printf("    Sync Roundtrip (us)  | %9.2f us  | <=%7.1f us  | %9.2f us  | %.2fx %s\n",
                kRx6600SyncRoundtripUs, kTargetSyncRoundtripTb3, sync_avg_us, speedup_sync,
                speedup_sync >= 1.0 ? "faster" : "(sim SW)");
    std::printf("======================================================================\n");
    if (dev.is_sim()) {
        std::printf("  Note: Measured on Virtual Navi 44 Silicon Simulator (--sim), where each\n");
        std::printf("        doorbell synchronously runs the full C++ GMC12 4-level PT walker\n");
        std::printf("        and PM4 parser. On live RX 9060 XT hardware, ring submission is\n");
        std::printf("        asynchronous (< 15 us/submit, > 60,000 submits/sec target).\n");
    }
    return (dbg.total_vm_faults == 0ULL) ? 0 : 1;
}

/* =========================================================================
 * Usage & Main Argument Dispatcher
 * ========================================================================= */
static void print_usage(const char *prog) {
    std::printf(
        "RDNA4intosh GPU Diagnostic, Telemetry & Performance CLI (rdna4ctl)\n"
        "\n"
        "Usage:\n"
        "  %s [global-options] <command> [command-options]\n"
        "\n"
        "Global Options:\n"
        "  --sim                 Use Virtual Navi 44 Silicon Simulator (or RDNA4_SIM=1)\n"
        "  --sim-lib <path>      Explicit path to librdna4_sim.dylib\n"
        "  --fw-dir <dir>        Firmware directory (default: firmware/navi44)\n"
        "  --json                Emit machine-readable JSON output\n"
        "  -h, --help            Show this help message\n"
        "\n"
        "Commands:\n"
        "  info [--json]\n"
        "      Print PCI ID, ASIC name, IP Discovery versions, 32 CUs, 16 GiB VRAM,\n"
        "      ReBAR window, 32 MiB MALL, firmware versions, and eGPU tunnel status.\n"
        "  clocks [--json]\n"
        "      Query SMU 14.0.2 live clocks (GFXCLK/UCLK/FCLK/SOCCLK), temps, power,\n"
        "      fan RPM, GPU/Mem busy %%, GFXOFF state, and active DPM profile.\n"
        "  set-perf <auto|3d|high> [--min-mhz N] [--max-mhz N] [--json]\n"
        "      Set SMU 14.0.2 DPM workload profile (3d/high unlocks 3130 MHz boost)\n"
        "      and verify live clock transition.\n"
        "  stats [--json]\n"
        "      Query kernel submit counts, fences, IRQs, VM faults, ring wptr/rptr,\n"
        "      VRAM/GTT usage, avg submit latency, queue resets, and display flips.\n"
        "  reset-queue <gfx|compute|sdma> [inst] [--json]\n"
        "      Trigger per-queue MES 12.0 soft reset (RDNA4_UC_RING_RESET).\n"
        "  verify-fw [dir] [--json]\n"
        "      Validate all Navi 44 firmware blobs against MANIFEST.json SHA-256 and\n"
        "      AMD common_firmware_header structure (works offline).\n"
        "  bench-submit [count] [--engine gfx|compute|sdma] [--json]\n"
        "      Benchmark raw RDNA4_UC_CS_SUBMIT + fence completion latency & rate\n"
        "      vs. RX 6600 eGPU baseline (92.33 us/CB, 10,700 submits/s).\n",
        prog);
}

} /* namespace */

int main(int argc, char **argv) {
    bool use_sim   = false;
    bool json_mode = false;
    std::string sim_lib_opt;
    std::string fw_dir_opt;

    if (const char *env_sim = std::getenv("RDNA4_SIM");
        env_sim != nullptr && std::strcmp(env_sim, "1") == 0) {
        use_sim = true;
    }

    std::string subcmd;
    std::vector<std::string> sub_args;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--sim") {
            use_sim = true;
        } else if (a == "--json") {
            json_mode = true;
        } else if (a == "--sim-lib" && i + 1 < argc) {
            sim_lib_opt = argv[++i];
            use_sim = true;
        } else if (a == "--fw-dir" && i + 1 < argc) {
            fw_dir_opt = argv[++i];
        } else if (subcmd.empty() && !a.empty() && a[0] != '-') {
            subcmd = a;
        } else {
            sub_args.push_back(a);
        }
    }

    if (subcmd.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    /* Offline subcommand: verify-fw does not require kernel/sim connection */
    if (subcmd == "verify-fw") {
        std::string dir = !sub_args.empty() ? sub_args[0] : fw_dir_opt;
        return cmd_verify_fw(dir, json_mode);
    }

    Rdna4Transport dev;
    std::string err;
    if (!dev.open(use_sim, sim_lib_opt, fw_dir_opt, err)) {
        std::fprintf(stderr, "rdna4ctl: %s\n", err.c_str());
        return 1;
    }

    if (subcmd == "info") {
        return cmd_info(dev, json_mode);
    } else if (subcmd == "clocks") {
        return cmd_clocks(dev, json_mode);
    } else if (subcmd == "set-perf") {
        return cmd_set_perf(dev, sub_args, json_mode);
    } else if (subcmd == "stats") {
        return cmd_stats(dev, json_mode);
    } else if (subcmd == "reset-queue") {
        return cmd_reset_queue(dev, sub_args, json_mode);
    } else if (subcmd == "bench-submit") {
        return cmd_bench_submit(dev, sub_args, json_mode);
    }

    std::fprintf(stderr, "rdna4ctl: unknown subcommand '%s'\n", subcmd.c_str());
    print_usage(argv[0]);
    return 2;
}
