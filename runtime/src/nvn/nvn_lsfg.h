// Lossless Scaling-style Frame Generation (LSFG) runtime integration for NVN/Vulkan.
// Disabled by default (NX_LSFG=0): allocates 0 bytes and leaves gpu_present() on its original codepath.
#pragma once

#include <cstdint>

#include "nvn_vk.h"

namespace nx::nvn {

struct LsfgStats {
    bool enabled = false;
    bool active = false;
    bool show_stats = false;
    bool adaptive = true;
    bool unstable_clamped = false;
    bool display_clamped = false;
    bool unsupported = false;
    uint32_t requested_mult = 2;  // 2, 3, or 4
    uint32_t active_mult = 1;     // 1 (pass-through) .. 4
    uint32_t target_fps = 0;      // 0 = auto
    int quality = 1;              // 0 = performance, 1 = balanced, 2 = quality
    float orig_fps = 0.0f;        // strictly native rendered FPS (never counts generated frames)
    float gen_fps = 0.0f;         // strictly interpolated frames presented per second
    float out_fps = 0.0f;         // total presented FPS (orig + gen)
    float ratio = 1.0f;           // effective output / original ratio
    float gpu_ms = 0.0f;          // Vulkan timestamped LSFG compute duration (ms)
    float latency_ms = 0.0f;      // estimated frame-generation latency added (ms)
    float display_hz = 60.0f;     // current display refresh rate
    uint64_t vram_bytes = 0;      // GPU memory currently held by LSFG
    uint64_t stale_dropped = 0;   // stale subframes cancelled before presentation
};

// Opaque handle carrying the prepared frame batch between lsfg_record_compute() and lsfg_publish_batch().
struct LsfgBatch {
    uint64_t generation = 0;
    uint64_t origin_ns = 0;
    uint32_t frame_count = 0;     // 1..4 (gen[0..frame_count-2] followed by real at [frame_count-1])
    uint32_t width = 0, height = 0;
    VkFormat view_format = VK_FORMAT_R8G8B8A8_UNORM;
    VkImage images[4] = {};
    VkImageView views[4] = {};
    uint64_t schedule_ns[4] = {};
    bool is_generated[4] = {};
    float target_out_fps = 60.0f;
    uint32_t parity = 0;          // 0 or 1: matches Engine's double-buffered in_[parity] / out_[parity] bank
    bool valid = false;
};

// Configuration & live reload (called on startup and from Quick Menu JNI).
bool lsfg_enabled();
bool lsfg_stats_wanted();
uint32_t lsfg_requested_mult();
uint32_t lsfg_target_fps();
void lsfg_reload_config();
LsfgStats lsfg_get_stats();
void lsfg_telemetry_summary(char* out, size_t cap);

// Swapchain / window lifecycle synchronization (always called under gpu_lock()).
void lsfg_flush_and_pause();
void lsfg_resume();
void lsfg_shutdown();
bool lsfg_take_swapchain_remake();

// Per-frame pipeline hooks in gpu_present() (called under gpu_lock()).
// 0. lsfg_prepare_frame(): ensures engine, images, and pacer resources are ready before bypassing normal present.
// 1. lsfg_begin_frame(): cancels any unsubmitted stale subframes from the previous native frame.
// 2. lsfg_record_compute(): copies cropped src into LSFG input, runs multi-scale optical flow + synthesis,
//    and transitions generated + real images to SHADER_READ_ONLY_OPTIMAL. Returns false if unsupported/disabled.
// 3. lsfg_publish_batch(): after gpu_present submits the compute command buffer, hands the batch to lsfg-pacer.
bool lsfg_prepare_frame(const GpuImage& src, const int32_t* crop);
void lsfg_begin_frame();
bool lsfg_record_compute(VkCommandBuffer cb, GpuImage& src, const int32_t* crop, uint64_t origin_ns, LsfgBatch& out);
void lsfg_publish_batch(const LsfgBatch& batch);

}  // namespace nx::nvn
