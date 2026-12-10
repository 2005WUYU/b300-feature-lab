#pragma once

#include <cstdint>
#include <string>

#if defined(__linux__) || defined(__APPLE__)
#include <dlfcn.h>
#endif

#include "json_writer.hpp"

namespace gpucalib {

struct NvmlSnapshot {
    bool available = false;
    uint32_t sm_clock_mhz = 0;
    uint32_t mem_clock_mhz = 0;
    uint32_t max_sm_clock_mhz = 0;
    uint32_t max_mem_clock_mhz = 0;
    uint32_t temperature_c = 0;
    uint32_t power_mw = 0;

    JsonValue to_json() const {
        JsonValue j = JsonValue::object();
        j["nvml_available"] = available;
        if (available) {
            j["sm_clock_mhz"] = sm_clock_mhz;
            j["mem_clock_mhz"] = mem_clock_mhz;
            j["max_sm_clock_mhz"] = max_sm_clock_mhz;
            j["max_mem_clock_mhz"] = max_mem_clock_mhz;
            j["temperature_c"] = temperature_c;
            j["power_watts"] = static_cast<double>(power_mw) / 1000.0;
        }
        return j;
    }
};

// Zero-build-dependency NVML dynamic loader via dlopen("libnvidia-ml.so.1").
// Works inside container environments without requiring libnvidia-ml.so link stubs.
class NvmlMonitor {
public:
    NvmlMonitor() {
#if defined(__linux__)
        handle_ = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!handle_) {
            handle_ = dlopen("libnvidia-ml.so", RTLD_LAZY | RTLD_LOCAL);
        }
        if (!handle_) return;

        fn_init_ = reinterpret_cast<InitFn>(dlsym(handle_, "nvmlInit_v2"));
        if (!fn_init_) fn_init_ = reinterpret_cast<InitFn>(dlsym(handle_, "nvmlInit"));
        fn_shutdown_ = reinterpret_cast<ShutdownFn>(dlsym(handle_, "nvmlShutdown"));
        fn_get_handle_ = reinterpret_cast<GetHandleByIdxFn>(dlsym(handle_, "nvmlDeviceGetHandleByIndex_v2"));
        if (!fn_get_handle_) {
            fn_get_handle_ = reinterpret_cast<GetHandleByIdxFn>(dlsym(handle_, "nvmlDeviceGetHandleByIndex"));
        }
        fn_get_clock_ = reinterpret_cast<GetClockInfoFn>(dlsym(handle_, "nvmlDeviceGetClockInfo"));
        fn_get_max_clock_ = reinterpret_cast<GetClockInfoFn>(dlsym(handle_, "nvmlDeviceGetMaxClockInfo"));
        fn_get_temp_ = reinterpret_cast<GetTempFn>(dlsym(handle_, "nvmlDeviceGetTemperature"));
        fn_get_power_ = reinterpret_cast<GetPowerFn>(dlsym(handle_, "nvmlDeviceGetPowerUsage"));

        if (fn_init_ && fn_get_handle_ && fn_get_clock_ && fn_init_() == 0) {
            initialized_ = true;
        }
#endif
    }

    ~NvmlMonitor() {
#if defined(__linux__)
        if (initialized_ && fn_shutdown_) {
            fn_shutdown_();
        }
        if (handle_) {
            dlclose(handle_);
        }
#endif
    }

    NvmlMonitor(const NvmlMonitor&) = delete;
    NvmlMonitor& operator=(const NvmlMonitor&) = delete;

    NvmlSnapshot query(int device_index) const {
        NvmlSnapshot snap{};
#if defined(__linux__)
        if (!initialized_) return snap;
        void* dev = nullptr;
        if (fn_get_handle_(static_cast<unsigned int>(device_index), &dev) != 0 || !dev) {
            return snap;
        }
        snap.available = true;
        // NVML_CLOCK_SM = 1, NVML_CLOCK_MEM = 2, NVML_TEMPERATURE_GPU = 0
        (void)fn_get_clock_(dev, 1u, &snap.sm_clock_mhz);
        (void)fn_get_clock_(dev, 2u, &snap.mem_clock_mhz);
        if (fn_get_max_clock_) {
            (void)fn_get_max_clock_(dev, 1u, &snap.max_sm_clock_mhz);
            (void)fn_get_max_clock_(dev, 2u, &snap.max_mem_clock_mhz);
        }
        if (fn_get_temp_) {
            (void)fn_get_temp_(dev, 0u, &snap.temperature_c);
        }
        if (fn_get_power_) {
            (void)fn_get_power_(dev, &snap.power_mw);
        }
#else
        (void)device_index;
#endif
        return snap;
    }

private:
#if defined(__linux__)
    using InitFn = int (*)();
    using ShutdownFn = int (*)();
    using GetHandleByIdxFn = int (*)(unsigned int, void**);
    using GetClockInfoFn = int (*)(void*, unsigned int, unsigned int*);
    using GetTempFn = int (*)(void*, unsigned int, unsigned int*);
    using GetPowerFn = int (*)(void*, unsigned int*);

    void* handle_ = nullptr;
    bool initialized_ = false;
    InitFn fn_init_ = nullptr;
    ShutdownFn fn_shutdown_ = nullptr;
    GetHandleByIdxFn fn_get_handle_ = nullptr;
    GetClockInfoFn fn_get_clock_ = nullptr;
    GetClockInfoFn fn_get_max_clock_ = nullptr;
    GetTempFn fn_get_temp_ = nullptr;
    GetPowerFn fn_get_power_ = nullptr;
#endif
};

}  // namespace gpucalib
