#include <cstdint>
#include <dlfcn.h>
#include <thread>
#include <vector>

#include <emscripten/emscripten.h>
#include <usearch.h>

// The supplied Emscripten side module leaves USearch's C++ template ABI in the
// main module. Compile the matching upstream C implementation here, but rename
// its C entry points so the bridge can resolve the side module's exported API.
#define usearch_version demi_host_usearch_version
#define usearch_hardware_acceleration_compiled demi_host_usearch_hardware_acceleration_compiled
#define usearch_hardware_acceleration_available demi_host_usearch_hardware_acceleration_available
#define usearch_init demi_host_usearch_init
#define usearch_free demi_host_usearch_free
#define usearch_serialized_length demi_host_usearch_serialized_length
#define usearch_save demi_host_usearch_save
#define usearch_load demi_host_usearch_load
#define usearch_view demi_host_usearch_view
#define usearch_metadata demi_host_usearch_metadata
#define usearch_save_buffer demi_host_usearch_save_buffer
#define usearch_load_buffer demi_host_usearch_load_buffer
#define usearch_view_buffer demi_host_usearch_view_buffer
#define usearch_metadata_buffer demi_host_usearch_metadata_buffer
#define usearch_size demi_host_usearch_size
#define usearch_capacity demi_host_usearch_capacity
#define usearch_dimensions demi_host_usearch_dimensions
#define usearch_connectivity demi_host_usearch_connectivity
#define usearch_expansion_add demi_host_usearch_expansion_add
#define usearch_expansion_search demi_host_usearch_expansion_search
#define usearch_memory_usage demi_host_usearch_memory_usage
#define usearch_hardware_acceleration demi_host_usearch_hardware_acceleration
#define usearch_change_expansion_add demi_host_usearch_change_expansion_add
#define usearch_change_expansion_search demi_host_usearch_change_expansion_search
#define usearch_change_threads_add demi_host_usearch_change_threads_add
#define usearch_change_threads_search demi_host_usearch_change_threads_search
#define usearch_change_metric_kind demi_host_usearch_change_metric_kind
#define usearch_change_metric demi_host_usearch_change_metric
#define usearch_reserve demi_host_usearch_reserve
#define usearch_add demi_host_usearch_add
#define usearch_contains demi_host_usearch_contains
#define usearch_count demi_host_usearch_count
#define usearch_search demi_host_usearch_search
#define usearch_filtered_search demi_host_usearch_filtered_search
#define usearch_get demi_host_usearch_get
#define usearch_remove demi_host_usearch_remove
#define usearch_rename demi_host_usearch_rename
#define usearch_distance demi_host_usearch_distance
#define usearch_exact_search demi_host_usearch_exact_search
#define usearch_clear demi_host_usearch_clear
#include <lib.cpp>
#undef usearch_version
#undef usearch_hardware_acceleration_compiled
#undef usearch_hardware_acceleration_available
#undef usearch_init
#undef usearch_free
#undef usearch_serialized_length
#undef usearch_save
#undef usearch_load
#undef usearch_view
#undef usearch_metadata
#undef usearch_save_buffer
#undef usearch_load_buffer
#undef usearch_view_buffer
#undef usearch_metadata_buffer
#undef usearch_size
#undef usearch_capacity
#undef usearch_dimensions
#undef usearch_connectivity
#undef usearch_expansion_add
#undef usearch_expansion_search
#undef usearch_memory_usage
#undef usearch_hardware_acceleration
#undef usearch_change_expansion_add
#undef usearch_change_expansion_search
#undef usearch_change_threads_add
#undef usearch_change_threads_search
#undef usearch_change_metric_kind
#undef usearch_change_metric
#undef usearch_reserve
#undef usearch_add
#undef usearch_contains
#undef usearch_count
#undef usearch_search
#undef usearch_filtered_search
#undef usearch_get
#undef usearch_remove
#undef usearch_rename
#undef usearch_distance
#undef usearch_exact_search
#undef usearch_clear

namespace {
usearch_error_t last_error = nullptr;

void clear_error() {
    last_error = nullptr;
}

int32_t fail_if_error() {
    return last_error ? -1 : 0;
}

template <typename Function>
Function resolve_api(const char* name) {
    void* symbol = dlsym(RTLD_DEFAULT, name);
    if (!symbol) {
        last_error = "USearch side module is missing a required C API symbol.";
        return nullptr;
    }
    return reinterpret_cast<Function>(symbol);
}
} // namespace

extern "C" {

// NumKong is an optional SIMD backend in the supplied USearch build. Return no SIMD
// capabilities so USearch selects its portable autovec implementation in the browser.
EMSCRIPTEN_KEEPALIVE nk_capability_t nk_capabilities_compiled() { return 0; }
EMSCRIPTEN_KEEPALIVE nk_capability_t nk_capabilities() { return 0; }
EMSCRIPTEN_KEEPALIVE int nk_configure_thread(nk_capability_t) { return 0; }
EMSCRIPTEN_KEEPALIVE nk_capability_t nk_capabilities_available() { return 0; }
EMSCRIPTEN_KEEPALIVE void nk_find_kernel_punned(
    nk_kernel_kind_t,
    nk_dtype_t,
    nk_capability_t,
    nk_kernel_punned_t* kernel,
    nk_capability_t* capability
) {
    if (kernel) *kernel = nullptr;
    if (capability) *capability = 0;
}

// Keep the single-thread libc++ ABI symbol available to the imported side module.
EMSCRIPTEN_KEEPALIVE uint32_t demi_usearch_runtime_thread_hint() {
    return std::thread::hardware_concurrency();
}

EMSCRIPTEN_KEEPALIVE const char* demi_usearch_version() {
    clear_error();
    auto api = resolve_api<decltype(&usearch_version)>("usearch_version");
    return api ? api() : "";
}

EMSCRIPTEN_KEEPALIVE const char* demi_usearch_last_error() {
    return last_error ? last_error : "";
}

EMSCRIPTEN_KEEPALIVE uintptr_t demi_usearch_create(uint32_t dimensions) {
    clear_error();
    if (dimensions == 0) {
        last_error = "USearch dimensions must be positive.";
        return 0;
    }

    auto init = resolve_api<decltype(&usearch_init)>("usearch_init");
    if (!init) return 0;

    usearch_init_options_t options{};
    options.metric_kind = usearch_metric_cos_k;
    options.quantization = usearch_scalar_i8_k;
    options.dimensions = dimensions;
    options.connectivity = 16;
    options.expansion_add = 128;
    options.expansion_search = 64;
    options.multi = false;

    usearch_index_t index = init(&options, &last_error);
    return reinterpret_cast<uintptr_t>(index);
}

EMSCRIPTEN_KEEPALIVE uintptr_t demi_usearch_restore(
    uint32_t dimensions,
    const uint8_t* bytes,
    size_t length
) {
    clear_error();
    if (!bytes || length == 0) {
        last_error = "USearch checkpoint buffer is empty.";
        return 0;
    }

    const uintptr_t handle = demi_usearch_create(dimensions);
    if (!handle) return 0;
    usearch_index_t index = reinterpret_cast<usearch_index_t>(handle);

    auto load = resolve_api<decltype(&usearch_load_buffer)>("usearch_load_buffer");
    auto get_dimensions = resolve_api<decltype(&usearch_dimensions)>("usearch_dimensions");
    if (!load || !get_dimensions) {
        auto release = resolve_api<decltype(&usearch_free)>("usearch_free");
        if (release) release(index, &last_error);
        return 0;
    }

    load(index, bytes, length, &last_error);
    if (!last_error && get_dimensions(index, &last_error) != dimensions) {
        last_error = "USearch checkpoint dimensions do not match the requested dimensions.";
    }
    if (last_error) {
        auto release = resolve_api<decltype(&usearch_free)>("usearch_free");
        if (release) release(index, &last_error);
        return 0;
    }
    return handle;
}

EMSCRIPTEN_KEEPALIVE int32_t demi_usearch_reserve(uintptr_t handle, uint32_t capacity) {
    clear_error();
    if (!handle || capacity == 0) {
        last_error = "USearch reserve received an invalid handle or capacity.";
        return -1;
    }
    auto api = resolve_api<decltype(&usearch_reserve)>("usearch_reserve");
    if (!api) return -1;
    api(reinterpret_cast<usearch_index_t>(handle), capacity, &last_error);
    return fail_if_error();
}

EMSCRIPTEN_KEEPALIVE int32_t demi_usearch_add(
    uintptr_t handle,
    uint32_t key,
    const float* vector
) {
    clear_error();
    if (!handle || !vector) {
        last_error = "USearch add received an invalid handle or vector.";
        return -1;
    }
    auto api = resolve_api<decltype(&usearch_add)>("usearch_add");
    if (!api) return -1;
    api(
        reinterpret_cast<usearch_index_t>(handle),
        static_cast<usearch_key_t>(key),
        vector,
        usearch_scalar_f32_k,
        &last_error
    );
    return fail_if_error();
}

EMSCRIPTEN_KEEPALIVE int32_t demi_usearch_search(
    uintptr_t handle,
    const float* query,
    uint32_t wanted,
    uint32_t* output_keys,
    float* output_distances
) {
    clear_error();
    if (!handle || !query || !output_keys || !output_distances || wanted == 0) {
        last_error = "USearch search received invalid arguments.";
        return -1;
    }

    auto api = resolve_api<decltype(&usearch_search)>("usearch_search");
    if (!api) return -1;
    std::vector<usearch_key_t> keys(wanted);
    const size_t found = api(
        reinterpret_cast<usearch_index_t>(handle),
        query,
        usearch_scalar_f32_k,
        wanted,
        keys.data(),
        output_distances,
        &last_error
    );
    if (last_error) return -1;
    for (size_t i = 0; i < found; ++i) {
        if (keys[i] > UINT32_MAX) {
            last_error = "USearch key exceeds Demi's 32-bit browser key space.";
            return -1;
        }
        output_keys[i] = static_cast<uint32_t>(keys[i]);
    }
    return static_cast<int32_t>(found);
}

EMSCRIPTEN_KEEPALIVE int32_t demi_usearch_remove(uintptr_t handle, uint32_t key) {
    clear_error();
    if (!handle) {
        last_error = "USearch remove received an invalid handle.";
        return -1;
    }
    auto api = resolve_api<decltype(&usearch_remove)>("usearch_remove");
    if (!api) return -1;
    const size_t removed = api(
        reinterpret_cast<usearch_index_t>(handle),
        static_cast<usearch_key_t>(key),
        &last_error
    );
    return last_error ? -1 : static_cast<int32_t>(removed);
}

EMSCRIPTEN_KEEPALIVE uint32_t demi_usearch_size(uintptr_t handle) {
    clear_error();
    if (!handle) {
        last_error = "USearch size received an invalid handle.";
        return 0;
    }
    auto api = resolve_api<decltype(&usearch_size)>("usearch_size");
    if (!api) return 0;
    const size_t size = api(reinterpret_cast<usearch_index_t>(handle), &last_error);
    return last_error ? 0 : static_cast<uint32_t>(size);
}

EMSCRIPTEN_KEEPALIVE size_t demi_usearch_memory_usage(uintptr_t handle) {
    clear_error();
    if (!handle) {
        last_error = "USearch memory usage received an invalid handle.";
        return 0;
    }
    auto api = resolve_api<decltype(&usearch_memory_usage)>("usearch_memory_usage");
    return api ? api(reinterpret_cast<usearch_index_t>(handle), &last_error) : 0;
}

EMSCRIPTEN_KEEPALIVE size_t demi_usearch_serialized_length(uintptr_t handle) {
    clear_error();
    if (!handle) {
        last_error = "USearch serialization received an invalid handle.";
        return 0;
    }
    auto api = resolve_api<decltype(&usearch_serialized_length)>("usearch_serialized_length");
    return api ? api(reinterpret_cast<usearch_index_t>(handle), &last_error) : 0;
}

EMSCRIPTEN_KEEPALIVE int32_t demi_usearch_save_buffer(
    uintptr_t handle,
    uint8_t* output,
    size_t length
) {
    clear_error();
    if (!handle || !output || length == 0) {
        last_error = "USearch save buffer received invalid arguments.";
        return -1;
    }
    auto api = resolve_api<decltype(&usearch_save_buffer)>("usearch_save_buffer");
    if (!api) return -1;
    api(
        reinterpret_cast<usearch_index_t>(handle),
        output,
        length,
        &last_error
    );
    return fail_if_error();
}

EMSCRIPTEN_KEEPALIVE void demi_usearch_free(uintptr_t handle) {
    clear_error();
    if (!handle) return;
    auto api = resolve_api<decltype(&usearch_free)>("usearch_free");
    if (api) api(reinterpret_cast<usearch_index_t>(handle), &last_error);
}

} // extern "C"
