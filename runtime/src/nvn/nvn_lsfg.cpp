// Lossless Scaling-style Frame Generation (LSFG) runtime integration and frame pacer thread.
//
// Threading & Vulkan ordering invariants:
//   1. gpu_present() (under gpu_lock()) cancels any remaining unsubmitted frames of the previous batch by bumping
//      g_pacer.generation under g_pacer.mtx, then records the crop copy + LSFG compute shaders + overlay uploads into
//      g_cb and submits g_cb onto vk_queue() (under vk_queue_lock()), then publishes the new batch to lsfg-pacer.
//   2. lsfg-pacer acquires swapchain images WITHOUT holding g_pacer.mtx (so a blocking vkAcquireNextImageKHR never
//      stalls gpu_present()), then locks g_pacer.mtx ONLY for the ~0.15 ms command buffer record + vkQueueSubmit +
//      vkQueuePresentKHR. If a new native frame arrived during acquire, the acquired swapchain image is cached in
//      pending_acquire and reused immediately for the new batch's frame 0 (zero wasted images, zero stale frames).
//   3. Because both g_cb and pacer_cb submit to the same vk_queue() and pacer_cb submission is serialized against
//      generation bumps via g_pacer.mtx, every pacer_cb referencing batch N is guaranteed to be submitted on vk_queue()
//      strictly before batch N+1's g_cb writes to Engine's output images.
//   4. Swapchain destruction/recreation (make_swapchain() / window teardown) calls lsfg_flush_and_pause() first, which
//      pauses lsfg-pacer and waits on all pacer fences before any swapchain/framebuffer object is touched.
#include "nvn_lsfg.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__linux__) || defined(__ANDROID__)
#include <pthread.h>
#endif

#include "nvn_lsfg_core.h"
#include "nvn_lsfg_pacer.h"
#include "platform.h"

namespace nx::nvn {

using namespace nx::vk;

namespace {

struct LsfgConfig {
    bool enabled = false;
    uint32_t mult = 2;  // 2, 3, 4
    lsfg::Quality quality = lsfg::Quality::Balanced;
    uint32_t target_fps = 0;  // 0 = auto
    bool adaptive = true;
    bool show_stats = false;
};

bool env_bool(const char* name, bool def) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return def;
    if (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'y' || e[0] == 'Y') return true;
    if (e[0] == '0' || e[0] == 'f' || e[0] == 'F' || e[0] == 'n' || e[0] == 'N') return false;
    return def;
}

LsfgConfig read_config_from_env() {
    LsfgConfig c{};
    c.enabled = env_bool("NX_LSFG", false);
    if (const char* e = std::getenv("NX_LSFG_MULT"); e && e[0]) {
        c.mult = uint32_t(std::clamp(std::atoi(e), 2, 4));
    }
    if (const char* e = std::getenv("NX_LSFG_QUALITY"); e && e[0]) {
        if (e[0] == '0' || e[0] == 'p' || e[0] == 'P')
            c.quality = lsfg::Quality::Performance;
        else if (e[0] == '2' || e[0] == 'q' || e[0] == 'Q')
            c.quality = lsfg::Quality::Quality;
        else
            c.quality = lsfg::Quality::Balanced;
    }
    if (const char* e = std::getenv("NX_LSFG_TARGET_FPS"); e && e[0]) {
        const int v = std::atoi(e);
        c.target_fps = (v >= 30 && v <= 240) ? uint32_t(v) : 0u;
    }
    c.adaptive = env_bool("NX_LSFG_ADAPTIVE", true);
    c.show_stats = env_bool("NX_LSFG_STATS", false);
    return c;
}

std::mutex g_cfg_mtx;
LsfgConfig g_cfg{};
std::atomic<uint32_t> g_cfg_gen{1};
std::atomic<uint32_t> g_cfg_loaded_gen{0};
std::atomic<bool> g_cfg_enabled{false};
std::atomic<bool> g_cfg_stats{false};
std::atomic<uint32_t> g_cfg_mult{2};
std::atomic<uint32_t> g_cfg_target_fps{0};

LsfgConfig current_config() {
    const uint32_t want = g_cfg_gen.load(std::memory_order_acquire);
    if (g_cfg_loaded_gen.load(std::memory_order_acquire) != want) {
        LsfgConfig c = read_config_from_env();
        std::lock_guard<std::mutex> lk(g_cfg_mtx);
        g_cfg = c;
        g_cfg_enabled.store(c.enabled, std::memory_order_release);
        g_cfg_stats.store(c.show_stats, std::memory_order_release);
        g_cfg_mult.store(c.mult, std::memory_order_release);
        g_cfg_target_fps.store(c.target_fps, std::memory_order_release);
        g_cfg_loaded_gen.store(want, std::memory_order_release);
        return c;
    }
    std::lock_guard<std::mutex> lk(g_cfg_mtx);
    return g_cfg;
}

// Compute engine & adaptive controller (owned exclusively by the replay thread under gpu_lock()).
lsfg::Engine g_engine;
lsfg::AdaptiveController g_ctrl;
bool g_engine_attempted = false;
bool g_engine_unsupported = false;
bool g_logged_caps = false;

// Statistics snapshot (written by replay & pacer threads, read by HUD & telemetry).
std::mutex g_stats_mtx;
LsfgStats g_stats{};
uint64_t g_rate_win_start_ns = 0;
uint32_t g_rate_native_frames = 0;
uint32_t g_rate_gen_presents = 0;
uint32_t g_rate_total_presents = 0;
uint64_t g_total_stale_dropped = 0;
uint64_t g_log_frames = 0;

void update_rate_window_locked(uint64_t now_ns) {
    if (g_rate_win_start_ns == 0) {
        g_rate_win_start_ns = now_ns;
        return;
    }
    const uint64_t elapsed = now_ns - g_rate_win_start_ns;
    if (elapsed < 500'000'000ull) return;  // 0.5 s measurement window
    const double sec = double(elapsed) / 1e9;
    const float orig = float(double(g_rate_native_frames) / sec);
    const float gen = float(double(g_rate_gen_presents) / sec);
    const float out = float(double(g_rate_total_presents) / sec);
    auto smooth = [](float prev, float sample) {
        return prev > 0.5f ? prev + (sample - prev) * 0.45f : sample;
    };
    g_stats.orig_fps = smooth(g_stats.orig_fps, orig);
    g_stats.gen_fps = smooth(g_stats.gen_fps, gen);
    g_stats.out_fps = smooth(g_stats.out_fps, out);
    g_stats.ratio = g_stats.orig_fps > 0.5f ? (g_stats.out_fps / g_stats.orig_fps) : 1.0f;
    g_stats.stale_dropped = g_total_stale_dropped;
    g_rate_win_start_ns = now_ns;
    g_rate_native_frames = 0;
    g_rate_gen_presents = 0;
    g_rate_total_presents = 0;
}

// Private Vulkan presentation resources owned by lsfg-pacer (zero contention with nvn_frames.cpp).
constexpr uint32_t kPacerSlots = 4;
constexpr uint32_t kPacerUboStride = 4096;  // > kOverlayBytes (1152), aligned for any minUniformBufferOffsetAlignment

struct PacerVk {
    bool ready = false;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cbs[kPacerSlots] = {};
    VkFence fences[kPacerSlots] = {};
    VkSemaphore acquired[kPacerSlots] = {};
    VkSemaphore rendered[kPacerSlots] = {};
    VkBuffer ubo_buf = VK_NULL_HANDLE;
    VkDeviceMemory ubo_mem = VK_NULL_HANDLE;
    uint8_t* ubo_ptr = nullptr;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkDescriptorSet set_src[kPacerSlots] = {};
    VkDescriptorSet set_hud[kPacerSlots] = {};
    VkDescriptorSet set_toast[kPacerSlots] = {};
    bool fence_in_flight[kPacerSlots] = {};
    uint32_t next_slot = 0;

    bool ensure_init() {
        if (ready) {
            // Re-create descriptor sets lazily if present_pass built its layout after us.
            VkDescriptorSetLayout lay = present_pass_set_layout();
            if (lay && lay != desc_layout) rebuild_descriptors(lay);
            return true;
        }
        VkDevice d = vk_device();
        if (!d) return false;
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = vk_queue_family();
        if (VkResult r = p_vkCreateCommandPool(d, &pci, nullptr, &pool); r != VK_SUCCESS) {
            log("lsfg: pacer CreateCommandPool failed (%d)", int(r));
            return false;
        }
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = kPacerSlots;
        if (VkResult r = p_vkAllocateCommandBuffers(d, &cai, cbs); r != VK_SUCCESS) {
            log("lsfg: pacer AllocateCommandBuffers failed (%d)", int(r));
            destroy();
            return false;
        }
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        for (uint32_t i = 0; i < kPacerSlots; i++) {
            fence_in_flight[i] = false;
            if (p_vkCreateFence(d, &fci, nullptr, &fences[i]) != VK_SUCCESS ||
                p_vkCreateSemaphore(d, &sci, nullptr, &acquired[i]) != VK_SUCCESS ||
                p_vkCreateSemaphore(d, &sci, nullptr, &rendered[i]) != VK_SUCCESS) {
                log("lsfg: pacer sync object creation failed (slot %u)", i);
                destroy();
                return false;
            }
        }
        // Persistent host-visible coherent UBO ring for touch overlay shapes.
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = uint64_t(kPacerSlots) * kPacerUboStride;
        bi.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        if (VkResult r = p_vkCreateBuffer(d, &bi, nullptr, &ubo_buf); r != VK_SUCCESS) {
            log("lsfg: pacer CreateBuffer(ubo) failed (%d)", int(r));
            destroy();
            return false;
        }
        VkMemoryRequirements req{};
        p_vkGetBufferMemoryRequirements(d, ubo_buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = memory_type(req.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        void* p = nullptr;
        if (p_vkAllocateMemory(d, &ai, nullptr, &ubo_mem) != VK_SUCCESS ||
            p_vkBindBufferMemory(d, ubo_buf, ubo_mem, 0) != VK_SUCCESS ||
            p_vkMapMemory(d, ubo_mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) {
            log("lsfg: pacer UBO memory alloc/map failed");
            destroy();
            return false;
        }
        ubo_ptr = static_cast<uint8_t*>(p);
        if (VkDescriptorSetLayout lay = present_pass_set_layout()) rebuild_descriptors(lay);
        ready = true;
        return true;
    }

    void rebuild_descriptors(VkDescriptorSetLayout lay) {
        VkDevice d = vk_device();
        if (desc_pool) {
            p_vkDestroyDescriptorPool(d, desc_pool, nullptr);
            desc_pool = VK_NULL_HANDLE;
        }
        std::memset(set_src, 0, sizeof set_src);
        std::memset(set_hud, 0, sizeof set_hud);
        std::memset(set_toast, 0, sizeof set_toast);
        desc_layout = VK_NULL_HANDLE;
        if (!lay) return;
        const uint32_t total = kPacerSlots * 3;
        VkDescriptorPoolSize sizes[2] = {
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, total},
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, total},
        };
        VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpi.maxSets = total;
        dpi.poolSizeCount = 2;
        dpi.pPoolSizes = sizes;
        if (p_vkCreateDescriptorPool(d, &dpi, nullptr, &desc_pool) != VK_SUCCESS) return;
        VkDescriptorSetLayout layouts[kPacerSlots * 3];
        VkDescriptorSet sets[kPacerSlots * 3] = {};
        for (uint32_t i = 0; i < total; i++) layouts[i] = lay;
        VkDescriptorSetAllocateInfo sai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        sai.descriptorPool = desc_pool;
        sai.descriptorSetCount = total;
        sai.pSetLayouts = layouts;
        if (p_vkAllocateDescriptorSets(d, &sai, sets) != VK_SUCCESS) {
            p_vkDestroyDescriptorPool(d, desc_pool, nullptr);
            desc_pool = VK_NULL_HANDLE;
            return;
        }
        for (uint32_t i = 0; i < kPacerSlots; i++) {
            set_src[i] = sets[i * 3 + 0];
            set_hud[i] = sets[i * 3 + 1];
            set_toast[i] = sets[i * 3 + 2];
        }
        desc_layout = lay;
    }

    bool wait_slot_fence(uint32_t slot) {
        if (!ready || !fence_in_flight[slot]) return true;
        VkDevice d = vk_device();
        if (!d) return false;
        VkResult r = p_vkWaitForFences(d, 1, &fences[slot], VK_TRUE, 2'000'000'000ull);
        if (r == VK_SUCCESS) {
            fence_in_flight[slot] = false;
            return true;
        }
        log("lsfg: pacer wait_slot_fence(%u) failed/timed out (%d)", slot, int(r));
        return false;
    }

    void wait_all_fences() {
        if (!ready) return;
        for (uint32_t i = 0; i < kPacerSlots; i++) wait_slot_fence(i);
    }

    void destroy() {
        VkDevice d = vk_device();
        if (!d) return;
        if (ready) wait_all_fences();
        if (desc_pool) p_vkDestroyDescriptorPool(d, desc_pool, nullptr);
        if (ubo_ptr && ubo_mem) p_vkUnmapMemory(d, ubo_mem);
        if (ubo_buf) p_vkDestroyBuffer(d, ubo_buf, nullptr);
        if (ubo_mem) p_vkFreeMemory(d, ubo_mem, nullptr);
        for (uint32_t i = 0; i < kPacerSlots; i++) {
            if (fences[i]) p_vkDestroyFence(d, fences[i], nullptr);
            if (acquired[i]) p_vkDestroySemaphore(d, acquired[i], nullptr);
            if (rendered[i]) p_vkDestroySemaphore(d, rendered[i], nullptr);
        }
        if (pool) p_vkDestroyCommandPool(d, pool, nullptr);
        *this = PacerVk{};
    }
};

struct PacerState {
    std::mutex mtx;
    std::condition_variable cv;
    std::thread worker;
    bool running = false;
    bool stop = false;
    bool paused = false;
    bool in_present_step = false;
    std::atomic<bool> swapchain_remake{false};
    std::atomic<bool> failed{false};

    uint64_t generation = 0;
    LsfgBatch batch{};
    LsfgBatch queued_batch{};
    uint32_t next_index = 0;

    // Cached swapchain image if a new native frame arrived while vkAcquireNextImageKHR was running.
    bool has_pending_acquire = false;
    uint32_t pending_sc_index = 0;
    uint32_t pending_slot = 0;

    PacerVk vk{};
};

PacerState g_pacer;

// Fallback blit into a swapchain image when present_pass is unavailable/disabled (e.g. desktop without pass).
void record_fallback_blit(VkCommandBuffer cb, VkImage src_img, uint32_t src_w, uint32_t src_h, VkImage sc_img,
                          VkExtent2D sc_extent) {
    VkImageMemoryBarrier b[2]{};
    b[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b[0].srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b[0].srcQueueFamilyIndex = b[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b[0].image = src_img;
    b[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    b[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b[1].srcAccessMask = 0;
    b[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b[1].srcQueueFamilyIndex = b[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b[1].image = sc_img;
    b[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                           nullptr, 2, b);

    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {int32_t(src_w), int32_t(src_h), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {int32_t(sc_extent.width), int32_t(sc_extent.height), 1};
    p_vkCmdBlitImage(cb, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sc_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                     &blit, VK_FILTER_LINEAR);

    b[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    b[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    b[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b[1].dstAccessMask = 0;
    b[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b[1].newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                           nullptr, 2, b);
}

void pacer_thread_fn() {
#if defined(__linux__) || defined(__ANDROID__)
    pthread_setname_np(pthread_self(), "lsfg-pacer");
#endif
    plat::perf_hint_thread();
    uint32_t consecutive_errors = 0;
    uint32_t present_id = 0;

    while (true) {
        uint64_t expected_gen = 0;
        uint32_t frame_idx = 0;
        uint64_t target_ns = 0;
        float batch_target_fps = 60.0f;
        bool use_hw_fifo = false;
        bool use_desired_time = false;
        {
            std::unique_lock<std::mutex> lk(g_pacer.mtx);
            g_pacer.in_present_step = false;
            // Promote the queued next-parity batch as soon as the active batch finishes its real frame.
            if ((!g_pacer.batch.valid || g_pacer.next_index >= g_pacer.batch.frame_count) &&
                g_pacer.queued_batch.valid) {
                g_pacer.batch = g_pacer.queued_batch;
                g_pacer.queued_batch.valid = false;
                g_pacer.generation++;
                g_pacer.batch.generation = g_pacer.generation;
                g_pacer.next_index = 0;
            }
            g_pacer.cv.notify_all();

            // Wait until we have a valid unpresented frame in the current or queued batch and are not paused.
            g_pacer.cv.wait(lk, [] {
                return g_pacer.stop || (!g_pacer.paused &&
                                        ((g_pacer.batch.valid && g_pacer.next_index < g_pacer.batch.frame_count) ||
                                         g_pacer.queued_batch.valid));
            });
            if (g_pacer.stop) break;
            if ((!g_pacer.batch.valid || g_pacer.next_index >= g_pacer.batch.frame_count) &&
                g_pacer.queued_batch.valid) {
                g_pacer.batch = g_pacer.queued_batch;
                g_pacer.queued_batch.valid = false;
                g_pacer.generation++;
                g_pacer.batch.generation = g_pacer.generation;
                g_pacer.next_index = 0;
                g_pacer.cv.notify_all();
            }
            if (!g_pacer.batch.valid || g_pacer.next_index >= g_pacer.batch.frame_count) continue;

            expected_gen = g_pacer.generation;
            frame_idx = g_pacer.next_index;
            target_ns = g_pacer.batch.schedule_ns[frame_idx];
            batch_target_fps = g_pacer.batch.target_out_fps;

            const bool fifo = (vk_swapchain_present_mode() == VK_PRESENT_MODE_FIFO_KHR);
            const float cur_hz = plat::display_refresh_hz();
            const bool fifo_direct = fifo && (cur_hz > 1.0f && cur_hz <= batch_target_fps + 6.0f);
            const bool hw_timing = fifo && vk_has_display_timing();
            use_hw_fifo = fifo_direct || hw_timing;
            use_desired_time = hw_timing && !fifo_direct && frame_idx > 0;

            // On Android FIFO (direct 60Hz lock or VK_GOOGLE_display_timing), submit straight to SurfaceFlinger's
            // FIFO queue without CPU sleep so hardware VSync paces every generated + real frame with 0% drops!
            if (!use_hw_fifo) {
                uint64_t now = plat::monotonic_ns();
                if (target_ns > now + 600'000ull) {
                    const uint64_t sleep_ns = target_ns - now - 600'000ull;
                    g_pacer.cv.wait_for(lk, std::chrono::nanoseconds(sleep_ns), [&] {
                        return g_pacer.stop || g_pacer.paused || g_pacer.generation != expected_gen;
                    });
                    if (g_pacer.stop) break;
                    if (g_pacer.paused || g_pacer.generation != expected_gen) continue;
                }
            }
            if (g_pacer.paused || g_pacer.generation != expected_gen || !g_pacer.batch.valid ||
                frame_idx >= g_pacer.batch.frame_count)
                continue;
            g_pacer.in_present_step = true;
        }

        // Fine sub-millisecond timing trim only when CPU-pacing (non-FIFO / desktop).
        if (!use_hw_fifo) {
            while (plat::monotonic_ns() < target_ns) {
                std::this_thread::yield();
            }
        }

        if (plat::window_minimized() || g_pacer.swapchain_remake.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(g_pacer.mtx);
            g_pacer.batch.valid = false;
            g_pacer.in_present_step = false;
            g_pacer.cv.notify_all();
            continue;
        }

        VkDevice d = vk_device();
        VkSwapchainKHR sc = vk_swapchain();
        if (!d || !sc || !g_pacer.vk.ready) {
            log("lsfg: pacer unavailable (device=%p, swapchain=%p, vk_ready=%d)", (void*)d, (void*)sc,
                int(g_pacer.vk.ready));
            g_pacer.failed.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> lk(g_pacer.mtx);
            g_pacer.batch.valid = false;
            g_pacer.in_present_step = false;
            g_pacer.cv.notify_all();
            continue;
        }

        // Acquire a swapchain image WITHOUT holding g_pacer.mtx so gpu_present() is never blocked by display backpressure.
        uint32_t sc_index = 0;
        uint32_t slot = 0;
        if (g_pacer.has_pending_acquire) {
            sc_index = g_pacer.pending_sc_index;
            slot = g_pacer.pending_slot;
            g_pacer.has_pending_acquire = false;
        } else {
            slot = g_pacer.vk.next_slot % kPacerSlots;
            g_pacer.vk.next_slot++;
            if (!g_pacer.vk.wait_slot_fence(slot)) {
                consecutive_errors++;
                if (consecutive_errors >= 6) {
                    log("lsfg: pacer fence stalled repeatedly; falling back to native present");
                    g_pacer.failed.store(true, std::memory_order_release);
                }
                continue;
            }
            VkResult ar = p_vkAcquireNextImageKHR(d, sc, 100'000'000ull, g_pacer.vk.acquired[slot], VK_NULL_HANDLE,
                                                  &sc_index);
            if (ar == VK_TIMEOUT || ar == VK_NOT_READY) {
                consecutive_errors++;
                if (consecutive_errors == 1 || consecutive_errors % 10 == 0)
                    log("lsfg: pacer vkAcquireNextImageKHR timeout/not_ready (%d, streak=%u)", int(ar),
                        consecutive_errors);
                if (consecutive_errors >= 12) {
                    log("lsfg: pacer acquire stalled repeatedly; falling back to native present");
                    g_pacer.failed.store(true, std::memory_order_release);
                }
                continue;
            }
            if (ar == VK_ERROR_OUT_OF_DATE_KHR || ar == VK_ERROR_SURFACE_LOST_KHR) {
                log("lsfg: pacer vkAcquireNextImageKHR -> %d, requesting swapchain remake", int(ar));
                g_pacer.swapchain_remake.store(true, std::memory_order_release);
                continue;
            }
            if (ar < 0) {
                consecutive_errors++;
                log("lsfg: pacer vkAcquireNextImageKHR failed (%d, streak=%u)", int(ar), consecutive_errors);
                if (consecutive_errors >= 6) {
                    log("lsfg: pacer acquire errors; falling back to native present");
                    g_pacer.failed.store(true, std::memory_order_release);
                }
                continue;
            }
        }

        // Re-lock g_pacer.mtx ONLY for the fast record + vkQueueSubmit (~0.15 ms); NEVER hold g_pacer.mtx across
        // vkQueuePresentKHR (which can block on Android/Mali FIFO BufferQueues and stall the replay thread!).
        bool submitted = false;
        bool presented = false;
        bool was_generated = false;
        VkResult pr = VK_SUCCESS;
        VkResult sr = VK_SUCCESS;
        {
            std::lock_guard<std::mutex> lk(g_pacer.mtx);
            if (g_pacer.stop || g_pacer.paused || !g_pacer.batch.valid || g_pacer.generation != expected_gen ||
                frame_idx != g_pacer.next_index || frame_idx >= g_pacer.batch.frame_count) {
                // Batch was superseded or paused while acquiring: keep the acquired image for the very next frame!
                if (!g_pacer.stop && !g_pacer.paused) {
                    g_pacer.has_pending_acquire = true;
                    g_pacer.pending_sc_index = sc_index;
                    g_pacer.pending_slot = slot;
                }
                continue;
            }

            const LsfgBatch& b = g_pacer.batch;
            was_generated = b.is_generated[frame_idx];
            g_pacer.next_index++;

            VkCommandBuffer cb = g_pacer.vk.cbs[slot];
            p_vkResetCommandBuffer(cb, 0);
            VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            if (p_vkBeginCommandBuffer(cb, &cbi) == VK_SUCCESS) {
                // Ensure the preceding LSFG compute & overlay upload writes on vk_queue() are visible to sampling.
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
                p_vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                       &mb, 0, nullptr, 0, nullptr);

                GpuImage img{};
                img.image = b.images[frame_idx];
                img.view = b.views[frame_idx];
                img.format = b.view_format;
                img.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
                img.width = b.width;
                img.height = b.height;
                img.levels = 1;
                img.layers = 1;
                img.view_type = VK_IMAGE_VIEW_TYPE_2D;
                img.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

                const uint32_t ubo_off = slot * kPacerUboStride;
                bool drawn = g_pacer.vk.desc_layout != VK_NULL_HANDLE &&
                             present_pass_record_external(cb, img, nullptr, sc_index, g_pacer.vk.ubo_buf,
                                                          g_pacer.vk.ubo_ptr + ubo_off, ubo_off,
                                                          g_pacer.vk.set_src[slot], g_pacer.vk.set_hud[slot],
                                                          g_pacer.vk.set_toast[slot]);
                if (!drawn) {
                    const auto& sc_imgs = vk_swapchain_images();
                    if (sc_index < sc_imgs.size()) {
                        record_fallback_blit(cb, img.image, img.width, img.height, sc_imgs[sc_index],
                                             vk_swapchain_extent());
                    }
                }
                p_vkEndCommandBuffer(cb);

                VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                  VK_PIPELINE_STAGE_TRANSFER_BIT;
                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.waitSemaphoreCount = 1;
                si.pWaitSemaphores = &g_pacer.vk.acquired[slot];
                si.pWaitDstStageMask = &wait_stage;
                si.commandBufferCount = 1;
                si.pCommandBuffers = &cb;
                si.signalSemaphoreCount = 1;
                si.pSignalSemaphores = &g_pacer.vk.rendered[slot];

                p_vkResetFences(d, 1, &g_pacer.vk.fences[slot]);
                {
                    std::lock_guard<std::mutex> qlk(vk_queue_lock());
                    sr = p_vkQueueSubmit(vk_queue(), 1, &si, g_pacer.vk.fences[slot]);
                    if (sr == VK_ERROR_DEVICE_LOST) gpu_hung("lsfg vkQueueSubmit");
                    if (sr == VK_SUCCESS) {
                        g_pacer.vk.fence_in_flight[slot] = true;
                        submitted = true;
                    }
                }
            }
        }

        // Present OUTSIDE g_pacer.mtx (and with a separate short queue lock) so gpu_present() is never blocked.
        if (submitted) {
            VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &g_pacer.vk.rendered[slot];
            pi.swapchainCount = 1;
            pi.pSwapchains = &sc;
            pi.pImageIndices = &sc_index;
            VkPresentTimeGOOGLE when{++present_id, use_desired_time ? target_ns : 0ull};
            VkPresentTimesInfoGOOGLE times{VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE};
            if (use_desired_time) {
                times.swapchainCount = 1;
                times.pTimes = &when;
                pi.pNext = &times;
            }
            std::lock_guard<std::mutex> qlk(vk_queue_lock());
            pr = p_vkQueuePresentKHR(vk_queue(), &pi);
            presented = (pr >= 0);
        }

        if (sr != VK_SUCCESS) {
            consecutive_errors++;
            log("lsfg: pacer vkQueueSubmit failed (%d, streak=%u)", int(sr), consecutive_errors);
            if (consecutive_errors >= 6) g_pacer.failed.store(true, std::memory_order_release);
        } else if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_ERROR_SURFACE_LOST_KHR) {
            log("lsfg: pacer vkQueuePresentKHR -> %d, requesting swapchain remake", int(pr));
            g_pacer.swapchain_remake.store(true, std::memory_order_release);
        } else if (pr < 0) {
            consecutive_errors++;
            log("lsfg: pacer vkQueuePresentKHR failed (%d, streak=%u)", int(pr), consecutive_errors);
            if (consecutive_errors >= 6) g_pacer.failed.store(true, std::memory_order_release);
        }
        if (presented) {
            consecutive_errors = 0;
            const uint64_t now = plat::monotonic_ns();
            std::lock_guard<std::mutex> slk(g_stats_mtx);
            g_rate_total_presents++;
            if (was_generated) g_rate_gen_presents++;
            update_rate_window_locked(now);
        }
    }
}

void ensure_pacer_started() {
    std::lock_guard<std::mutex> lk(g_pacer.mtx);
    if (g_pacer.running) return;
    g_pacer.stop = false;
    g_pacer.paused = false;
    g_pacer.running = true;
    g_pacer.worker = std::thread(pacer_thread_fn);
}

bool ensure_engine_init() {
    if (g_engine.ready()) return true;
    if (g_engine_attempted) return false;
    g_engine_attempted = true;
    auto gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(vk_gipa());
    lsfg::Dispatch vk{};
    if (!vk.load(gipa, vk_instance(), vk_device()) ||
        !g_engine.init(vk, vk_instance(), vk_physical(), vk_device(), pipeline_cache(), vk_queue_timestamp_bits())) {
        g_engine_unsupported = true;
        log("lsfg: GPU init failed (%s); frame generation disabled",
            g_engine.last_error()[0] ? g_engine.last_error() : "dispatch load failed");
        std::lock_guard<std::mutex> slk(g_stats_mtx);
        g_stats.unsupported = true;
        return false;
    }
    if (!g_logged_caps) {
        const auto& caps = g_engine.caps();
        log("lsfg: initialized on %s (storage_rgba8=%d, storage_rgba16f=%d, linear_rgba16f=%d, timestamps=%d, view_usage=%d, fmt_list=%d)",
            caps.device_name, int(caps.storage_rgba8), int(caps.storage_rgba16f), int(caps.linear_rgba16f),
            int(caps.timestamps), int(caps.view_usage), int(caps.format_list));
        g_logged_caps = true;
    }
    return true;
}

VkFormat g_last_view_fmt = VK_FORMAT_UNDEFINED;
bool g_last_swap_rb = false;
uint64_t g_alloc_fail_logs = 0;

void resolve_src_format_and_crop(const GpuImage& src, const int32_t* crop, int32_t& cx, int32_t& cy, int32_t& cw,
                                 int32_t& ch, bool& direct_copy, bool& swap_rb, VkFormat& view_fmt) {
    cx = 0;
    cy = 0;
    cw = int32_t(src.width);
    ch = int32_t(src.height);
    if (crop && crop[2] > 0 && crop[3] > 0 && crop[0] >= 0 && crop[1] >= 0 &&
        crop[0] + crop[2] <= int32_t(src.width) && crop[1] + crop[3] <= int32_t(src.height)) {
        cx = crop[0];
        cy = crop[1];
        cw = crop[2];
        ch = crop[3];
    }
    direct_copy = false;
    swap_rb = false;
    view_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    switch (src.format) {
        case VK_FORMAT_R8G8B8A8_UNORM:
            direct_copy = true;
            view_fmt = VK_FORMAT_R8G8B8A8_UNORM;
            break;
        case VK_FORMAT_R8G8B8A8_SRGB:
            direct_copy = true;
            view_fmt = VK_FORMAT_R8G8B8A8_SRGB;
            break;
        case VK_FORMAT_B8G8R8A8_UNORM:
            direct_copy = true;
            swap_rb = true;
            view_fmt = VK_FORMAT_B8G8R8A8_UNORM;
            break;
        case VK_FORMAT_B8G8R8A8_SRGB:
            direct_copy = true;
            swap_rb = true;
            view_fmt = VK_FORMAT_B8G8R8A8_SRGB;
            break;
        default:
            direct_copy = false;
            view_fmt = VK_FORMAT_R8G8B8A8_UNORM;
            break;
    }
}

}  // namespace

bool lsfg_enabled() {
    current_config();
    return g_cfg_enabled.load(std::memory_order_acquire) && !g_engine_unsupported &&
           !g_pacer.failed.load(std::memory_order_acquire);
}

bool lsfg_stats_wanted() {
    current_config();
    return g_cfg_stats.load(std::memory_order_acquire);
}

uint32_t lsfg_requested_mult() {
    current_config();
    return g_cfg_mult.load(std::memory_order_acquire);
}

uint32_t lsfg_target_fps() {
    current_config();
    return g_cfg_target_fps.load(std::memory_order_acquire);
}

void lsfg_reload_config() {
    g_cfg_gen.fetch_add(1, std::memory_order_release);
    const LsfgConfig c = current_config();
    if (c.enabled) {
        g_pacer.failed.store(false, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> slk(g_stats_mtx);
        g_stats.enabled = c.enabled && !g_engine_unsupported && !g_pacer.failed.load(std::memory_order_acquire);
        g_stats.show_stats = c.show_stats;
        g_stats.adaptive = c.adaptive;
        g_stats.requested_mult = c.mult;
        g_stats.target_fps = c.target_fps;
        g_stats.quality = int(c.quality);
        if (!c.enabled) {
            g_stats.active = false;
            g_stats.active_mult = 1;
            g_stats.gen_fps = 0.0f;
            g_stats.ratio = 1.0f;
            g_stats.gpu_ms = 0.0f;
            g_stats.latency_ms = 0.0f;
        }
    }
    plat::update_window_frame_rate();
}

LsfgStats lsfg_get_stats() {
    current_config();
    std::lock_guard<std::mutex> lk(g_stats_mtx);
    LsfgStats s = g_stats;
    s.display_hz = plat::display_refresh_hz();
    return s;
}

void lsfg_telemetry_summary(char* out, size_t cap) {
    if (!out || cap == 0) return;
    out[0] = '\0';
    const LsfgStats s = lsfg_get_stats();
    if (!s.enabled) return;
    if (s.active && s.orig_fps > 1.0f) {
        std::snprintf(out, cap, "FG %.0f->%.0f (%ux %.1fms)", s.orig_fps, s.out_fps, s.active_mult, s.gpu_ms);
    } else if (s.unsupported) {
        std::snprintf(out, cap, "FG UNSUPPORTED");
    } else {
        std::snprintf(out, cap, "FG %ux", s.requested_mult);
    }
}

void lsfg_flush_and_pause() {
    std::unique_lock<std::mutex> lk(g_pacer.mtx);
    g_pacer.paused = true;
    g_pacer.generation++;
    g_pacer.batch.valid = false;
    g_pacer.queued_batch.valid = false;
    g_pacer.has_pending_acquire = false;
    g_pacer.cv.notify_all();
    if (g_pacer.running) {
        g_pacer.cv.wait(lk, [] { return !g_pacer.in_present_step; });
    }
    lk.unlock();
    g_pacer.vk.wait_all_fences();
    // If LSFG was turned off by the user, free all compute images (0 VRAM overhead when Off).
    if (!lsfg_enabled() && g_engine.configured()) {
        if (vk_device()) {
            std::lock_guard<std::mutex> qlk(vk_queue_lock());
            p_vkDeviceWaitIdle(vk_device());
        }
        g_engine.release_images();
        g_last_view_fmt = VK_FORMAT_UNDEFINED;
        g_last_swap_rb = false;
        g_ctrl.reset();
        std::lock_guard<std::mutex> slk(g_stats_mtx);
        g_stats.vram_bytes = 0;
        g_stats.active = false;
    } else if (g_engine.configured()) {
        g_engine.reset_history();
    }
}

void lsfg_resume() {
    std::lock_guard<std::mutex> lk(g_pacer.mtx);
    g_pacer.paused = false;
    g_pacer.has_pending_acquire = false;
    g_pacer.swapchain_remake.store(false, std::memory_order_release);
    g_pacer.cv.notify_all();
}

void lsfg_shutdown() {
    {
        std::unique_lock<std::mutex> lk(g_pacer.mtx);
        g_pacer.stop = true;
        g_pacer.paused = true;
        g_pacer.generation++;
        g_pacer.batch.valid = false;
        g_pacer.queued_batch.valid = false;
        g_pacer.cv.notify_all();
    }
    if (g_pacer.worker.joinable()) g_pacer.worker.join();
    g_pacer.running = false;
    g_pacer.vk.destroy();
    g_engine.destroy();
    g_last_view_fmt = VK_FORMAT_UNDEFINED;
    g_last_swap_rb = false;
}

bool lsfg_take_swapchain_remake() {
    return g_pacer.swapchain_remake.exchange(false, std::memory_order_acq_rel);
}

bool lsfg_prepare_frame(const GpuImage& src, const int32_t* crop) {
    const LsfgConfig cfg = current_config();
    if (!cfg.enabled || g_engine_unsupported || g_pacer.failed.load(std::memory_order_acquire)) return false;
    if (!ensure_engine_init()) return false;

    int32_t cx = 0, cy = 0, cw = 0, ch = 0;
    bool direct_copy = false, swap_rb = false;
    VkFormat view_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    resolve_src_format_and_crop(src, crop, cx, cy, cw, ch, direct_copy, swap_rb, view_fmt);
    if (cw < 16 || ch < 16) return false;

    const uint32_t max_outputs = std::clamp<uint32_t>(cfg.mult - 1u, 1u, lsfg::Engine::kMaxOutputs);
    const bool need_reconfig = !g_engine.configured() || g_engine.width() != uint32_t(cw) ||
                               g_engine.height() != uint32_t(ch) || g_engine.outputs() != max_outputs ||
                               g_engine.quality() != cfg.quality || g_last_view_fmt != view_fmt ||
                               g_last_swap_rb != swap_rb;
    if (need_reconfig) {
        // Drain any in-flight pacer step before recreating LSFG compute/output images.
        {
            std::unique_lock<std::mutex> lk(g_pacer.mtx);
            g_pacer.generation++;
            g_pacer.batch.valid = false;
            g_pacer.queued_batch.valid = false;
            g_pacer.cv.notify_all();
            if (g_pacer.running) {
                g_pacer.cv.wait(lk, [] { return !g_pacer.in_present_step; });
            }
        }
        g_pacer.vk.wait_all_fences();
        if (g_engine.configured()) {
            std::lock_guard<std::mutex> qlk(vk_queue_lock());
            p_vkDeviceWaitIdle(vk_device());
        }
        if (!g_engine.configure(uint32_t(cw), uint32_t(ch), max_outputs, cfg.quality, view_fmt, swap_rb)) {
            if (++g_alloc_fail_logs <= 5 || g_alloc_fail_logs % 120 == 0) {
                log("lsfg: failed to allocate %dx%d (%u outputs, %s, src_fmt=%d): %s", cw, ch, max_outputs,
                    lsfg::quality_name(cfg.quality), int(src.format),
                    g_engine.last_error()[0] ? g_engine.last_error() : "unknown");
            }
            return false;
        }
        g_last_view_fmt = view_fmt;
        g_last_swap_rb = swap_rb;
        log("lsfg: configured %dx%d, up to %ux (%s, src_fmt=%d, alt_view=%d), VRAM %.2f MB", cw, ch, cfg.mult,
            lsfg::quality_name(cfg.quality), int(src.format), int(g_engine.output(0).alt_view != VK_NULL_HANDLE),
            double(g_engine.vram_bytes()) / (1024.0 * 1024.0));
    }

    // Initialize or refresh pacer Vulkan resources under lock before starting/waking lsfg-pacer.
    {
        std::unique_lock<std::mutex> lk(g_pacer.mtx);
        if (!g_pacer.vk.ready) {
            if (!g_pacer.vk.ensure_init()) {
                g_pacer.failed.store(true, std::memory_order_release);
                return false;
            }
        } else if (VkDescriptorSetLayout lay = present_pass_set_layout(); lay && lay != g_pacer.vk.desc_layout) {
            g_pacer.generation++;
            g_pacer.batch.valid = false;
            g_pacer.queued_batch.valid = false;
            if (g_pacer.running) {
                g_pacer.cv.wait(lk, [] { return !g_pacer.in_present_step; });
            }
            g_pacer.vk.wait_all_fences();
            g_pacer.vk.rebuild_descriptors(lay);
        }
    }
    ensure_pacer_started();
    return true;
}

void lsfg_begin_frame() {
    uint32_t prev_scheduled = 0;
    uint32_t prev_dropped = 0;
    const uint32_t target_parity = g_engine.next_parity();
    {
        std::unique_lock<std::mutex> lk(g_pacer.mtx);
        // Because Engine double-buffers both in_[2] and out_[2][k], Frame N+1 (parity 1) can record without
        // cancelling Frame N (parity 0) while lsfg-pacer finishes presenting Frame N's real frame on FIFO!
        // We only wait/cancel if lsfg-pacer is still using the SAME parity bank we are about to overwrite.
        if (g_pacer.running && g_pacer.batch.valid && g_pacer.next_index < g_pacer.batch.frame_count &&
            g_pacer.batch.parity == target_parity) {
            g_pacer.cv.wait_for(lk, std::chrono::milliseconds(35), [&] {
                return g_pacer.stop || g_pacer.paused || !g_pacer.batch.valid ||
                       g_pacer.next_index >= g_pacer.batch.frame_count || g_pacer.batch.parity != target_parity;
            });
            if (g_pacer.batch.valid && g_pacer.batch.parity == target_parity) {
                prev_scheduled += g_pacer.batch.frame_count;
                if (g_pacer.next_index < g_pacer.batch.frame_count) {
                    prev_dropped += g_pacer.batch.frame_count - g_pacer.next_index;
                }
                g_pacer.generation++;
                g_pacer.batch.valid = false;
                g_pacer.next_index = 0;
                g_pacer.cv.notify_all();
            }
        } else if (g_pacer.batch.valid && g_pacer.next_index >= g_pacer.batch.frame_count) {
            // Active batch already finished cleanly with 0 drops.
            prev_scheduled += g_pacer.batch.frame_count;
            g_pacer.batch.valid = false;
        }
        // If an unstarted queued_batch would collide with target_parity (or is stale), drop only that queued batch.
        if (g_pacer.queued_batch.valid && g_pacer.queued_batch.parity == target_parity) {
            prev_scheduled += g_pacer.queued_batch.frame_count;
            prev_dropped += g_pacer.queued_batch.frame_count;
            g_pacer.queued_batch.valid = false;
        }
    }
    if (prev_scheduled > 0) {
        g_ctrl.note_batch_outcome(prev_scheduled, prev_dropped);
        if (prev_dropped > 0) {
            std::lock_guard<std::mutex> slk(g_stats_mtx);
            g_total_stale_dropped += prev_dropped;
        }
    }
}

bool lsfg_record_compute(VkCommandBuffer cb, GpuImage& src, const int32_t* crop, uint64_t origin_ns, LsfgBatch& out) {
    out = LsfgBatch{};
    const LsfgConfig cfg = current_config();
    if (!cfg.enabled || g_engine_unsupported || g_pacer.failed.load(std::memory_order_acquire) ||
        !g_engine.configured())
        return false;

    int32_t cx = 0, cy = 0, cw = 0, ch = 0;
    bool direct_copy = false, swap_rb = false;
    VkFormat view_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    resolve_src_format_and_crop(src, crop, cx, cy, cw, ch, direct_copy, swap_rb, view_fmt);
    if (cw < 16 || ch < 16 || g_engine.width() != uint32_t(cw) || g_engine.height() != uint32_t(ch)) return false;

    // Plan multiplier, temporal alpha ratios, and evenly distributed sub-frame schedule.
    const uint64_t now_ns = plat::monotonic_ns();
    const double gpu_ms = g_engine.gpu_ms();
    lsfg::PacerConfig pcfg{};
    pcfg.enabled = true;
    pcfg.requested_mult = cfg.mult;
    pcfg.target_fps = cfg.target_fps;
    pcfg.adaptive = cfg.adaptive;
    pcfg.display_max_hz = double(plat::display_max_refresh_hz());
    const lsfg::BatchPlan plan = g_ctrl.plan_frame(now_ns, gpu_ms, pcfg);

    // Copy/blit the cropped window texture into LSFG's alternating device-local input image.
    transition(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    lsfg::Image& dst_in = g_engine.begin_input(cb);
    if (direct_copy) {
        VkImageCopy region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.srcOffset = {cx, cy, 0};
        region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.dstOffset = {0, 0, 0};
        region.extent = {uint32_t(cw), uint32_t(ch), 1};
        p_vkCmdCopyImage(cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_in.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    } else {
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[0] = {cx, cy, 0};
        blit.srcOffsets[1] = {cx + cw, cy + ch, 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {cw, ch, 1};
        p_vkCmdBlitImage(cb, src.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_in.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
    }

    // Run the 6-stage GPU compute pipeline (pyramid -> multi-scale optical flow -> median filter -> scene cut -> synth).
    const uint32_t produced = g_engine.record(cb, plan.alphas, plan.gen_count);
    g_engine.prepare_for_present(cb, produced);

    // Populate the batch descriptor (generated intermediates first in temporal order, then the real frame).
    out.origin_ns = origin_ns;
    out.width = uint32_t(cw);
    out.height = uint32_t(ch);
    out.view_format = view_fmt;
    out.frame_count = produced + 1u;
    out.parity = g_engine.last_parity();
    for (uint32_t k = 0; k < produced; k++) {
        lsfg::Image& gi = g_engine.output(k);
        out.images[k] = gi.image;
        out.views[k] = gi.alt_view ? gi.alt_view : gi.view;
        out.schedule_ns[k] = plan.schedule_ns[k];
        out.is_generated[k] = true;
    }
    lsfg::Image& ri = g_engine.last_input();
    out.images[produced] = ri.image;
    out.views[produced] = ri.alt_view ? ri.alt_view : ri.view;
    out.schedule_ns[produced] = produced > 0 ? plan.schedule_ns[produced] : now_ns;
    out.is_generated[produced] = false;
    out.target_out_fps = float(plan.orig_fps * double(plan.active_mult));
    out.valid = true;

    // Update statistics snapshot (native frame count is tracked strictly separately from generated presents).
    {
        std::lock_guard<std::mutex> slk(g_stats_mtx);
        g_rate_native_frames++;
        update_rate_window_locked(now_ns);
        g_stats.enabled = true;
        g_stats.active = (produced > 0);
        g_stats.show_stats = cfg.show_stats;
        g_stats.adaptive = cfg.adaptive;
        g_stats.unstable_clamped = plan.clamped_by_stability;
        g_stats.display_clamped = plan.clamped_by_display;
        g_stats.unsupported = false;
        g_stats.requested_mult = cfg.mult;
        g_stats.active_mult = produced + 1u;
        g_stats.target_fps = cfg.target_fps;
        g_stats.quality = int(cfg.quality);
        g_stats.gpu_ms = gpu_ms >= 0.0 ? float(gpu_ms) : 0.0f;
        g_stats.latency_ms = float(plan.estimated_latency_ms);
        g_stats.vram_bytes = g_engine.vram_bytes();
        g_log_frames++;
        if (g_log_frames == 30 || g_log_frames % 120 == 0) {
            log("lsfg: orig %.1f fps, gen %.1f fps, out %.1f fps (%.2fx, active %ux/%ux), gpu %.2f ms, lat %.1f ms, "
                "vram %.1f MB, dropped %llu%s",
                g_stats.orig_fps, g_stats.gen_fps, g_stats.out_fps, g_stats.ratio, g_stats.active_mult,
                g_stats.requested_mult, g_stats.gpu_ms, g_stats.latency_ms,
                double(g_stats.vram_bytes) / (1024.0 * 1024.0), (unsigned long long)g_stats.stale_dropped,
                g_stats.unstable_clamped ? " [stability-clamped]"
                                         : (g_stats.display_clamped ? " [display-clamped]" : ""));
        }
    }
    return true;
}

void lsfg_publish_batch(const LsfgBatch& batch) {
    if (!batch.valid) return;
    std::lock_guard<std::mutex> lk(g_pacer.mtx);
    if (g_pacer.paused || g_pacer.stop) return;
    if (!g_pacer.batch.valid || g_pacer.next_index >= g_pacer.batch.frame_count) {
        g_pacer.batch = batch;
        g_pacer.generation++;
        g_pacer.batch.generation = g_pacer.generation;
        g_pacer.next_index = 0;
    } else {
        // Active batch (opposite parity) is still finishing its real frame: queue cleanly behind it!
        g_pacer.queued_batch = batch;
    }
    g_pacer.cv.notify_one();
}

}  // namespace nx::nvn
