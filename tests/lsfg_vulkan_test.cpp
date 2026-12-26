// Headless Vulkan test and benchmark suite for the LSFG compute engine and adaptive frame pacer.
// Executes the exact compiled SPIR-V compute shaders (runtime/src/nvn/nvn_lsfg_core.cpp) on a real Vulkan
// compute device (e.g. Mesa Lavapipe or hardware GPU) and verifies all Phase 8 motion, UI, scene-cut, and
// frame-pacing scenarios quantitatively.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "nvn_lsfg_core.h"
#include "nvn_lsfg_pacer.h"

namespace {

struct SceneStateCpu {
    float mean_cost;
    float mean_zero;
    float luma_prev;
    float luma_curr;
    float global_flow_x;
    float global_flow_y;
    float scene_cut;
    float coverage;
};

struct VkCtx {
    void* lib = nullptr;
    PFN_vkGetInstanceProcAddr gipa = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    uint32_t ts_bits = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem{};

    PFN_vkCreateInstance CreateInstance = nullptr;
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices = nullptr;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties = nullptr;
    PFN_vkCreateDevice CreateDevice = nullptr;
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkGetDeviceQueue GetDeviceQueue = nullptr;
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkResetCommandBuffer ResetCommandBuffer = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkResetFences ResetFences = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkAllocateMemory AllocateMemory = nullptr;
    PFN_vkFreeMemory FreeMemory = nullptr;
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage = nullptr;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer = nullptr;
    PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;

    bool init() {
        lib = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!lib) lib = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            std::fprintf(stderr, "lsfg_test: libvulkan.so not found\n");
            return false;
        }
        gipa = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(lib, "vkGetInstanceProcAddr"));
        if (!gipa) return false;
        CreateInstance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
        if (!CreateInstance) return false;

        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "lsfg_vulkan_test";
        app.apiVersion = VK_API_VERSION_1_2;
        VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ici.pApplicationInfo = &app;
        if (CreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return false;

#define LOAD(n) n = reinterpret_cast<PFN_vk##n>(gipa(instance, "vk" #n)); if (!n) return false;
        LOAD(DestroyInstance) LOAD(EnumeratePhysicalDevices) LOAD(GetPhysicalDeviceProperties)
        LOAD(GetPhysicalDeviceMemoryProperties) LOAD(GetPhysicalDeviceQueueFamilyProperties)
        LOAD(CreateDevice) LOAD(DestroyDevice) LOAD(GetDeviceQueue)
        LOAD(CreateCommandPool) LOAD(DestroyCommandPool) LOAD(AllocateCommandBuffers)
        LOAD(ResetCommandBuffer) LOAD(BeginCommandBuffer) LOAD(EndCommandBuffer)
        LOAD(CreateFence) LOAD(DestroyFence) LOAD(ResetFences) LOAD(WaitForFences)
        LOAD(QueueSubmit) LOAD(DeviceWaitIdle) LOAD(CreateBuffer) LOAD(DestroyBuffer)
        LOAD(GetBufferMemoryRequirements) LOAD(AllocateMemory) LOAD(FreeMemory)
        LOAD(BindBufferMemory) LOAD(MapMemory) LOAD(UnmapMemory)
        LOAD(CmdCopyBufferToImage) LOAD(CmdCopyImageToBuffer) LOAD(CmdCopyBuffer)
        LOAD(CmdPipelineBarrier)
#undef LOAD

        uint32_t n = 0;
        EnumeratePhysicalDevices(instance, &n, nullptr);
        if (!n) return false;
        std::vector<VkPhysicalDevice> devs(n);
        EnumeratePhysicalDevices(instance, &n, devs.data());
        physical = devs[0];
        GetPhysicalDeviceMemoryProperties(physical, &mem);

        uint32_t qn = 0;
        GetPhysicalDeviceQueueFamilyProperties(physical, &qn, nullptr);
        std::vector<VkQueueFamilyProperties> qf(qn);
        GetPhysicalDeviceQueueFamilyProperties(physical, &qn, qf.data());
        family = UINT32_MAX;
        for (uint32_t i = 0; i < qn; i++) {
            if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                family = i;
                ts_bits = qf[i].timestampValidBits;
                break;
            }
        }
        if (family == UINT32_MAX) return false;

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        if (CreateDevice(physical, &dci, nullptr, &device) != VK_SUCCESS) return false;
        GetDeviceQueue(device, family, 0, &queue);

        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = family;
        if (CreateCommandPool(device, &pci, nullptr, &pool) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = pool;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (AllocateCommandBuffers(device, &cai, &cb) != VK_SUCCESS) return false;
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (CreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) return false;
        return true;
    }

    uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want) const {
        for (uint32_t i = 0; i < mem.memoryTypeCount; i++)
            if (((bits >> i) & 1) && (mem.memoryTypes[i].propertyFlags & want) == want) return i;
        return 0;
    }

    bool submit_and_wait() {
        EndCommandBuffer(cb);
        ResetFences(device, 1, &fence);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        if (QueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
        return WaitForFences(device, 1, &fence, VK_TRUE, 10'000'000'000ull) == VK_SUCCESS;
    }

    void begin_cb() {
        ResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        BeginCommandBuffer(cb, &bi);
    }

    void destroy() {
        if (device) {
            DeviceWaitIdle(device);
            if (fence) DestroyFence(device, fence, nullptr);
            if (pool) DestroyCommandPool(device, pool, nullptr);
            DestroyDevice(device, nullptr);
        }
        if (instance) DestroyInstance(instance, nullptr);
        if (lib) dlclose(lib);
    }
};

struct StagingBuf {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t* ptr = nullptr;
    uint64_t size = 0;

    bool create(VkCtx& vk, uint64_t bytes) {
        size = bytes;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vk.CreateBuffer(vk.device, &bi, nullptr, &buf) != VK_SUCCESS) return false;
        VkMemoryRequirements req{};
        vk.GetBufferMemoryRequirements(vk.device, buf, &req);
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = vk.find_mem(req.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        void* p = nullptr;
        if (vk.AllocateMemory(vk.device, &ai, nullptr, &mem) != VK_SUCCESS ||
            vk.BindBufferMemory(vk.device, buf, mem, 0) != VK_SUCCESS ||
            vk.MapMemory(vk.device, mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS)
            return false;
        ptr = static_cast<uint8_t*>(p);
        return true;
    }

    void destroy(VkCtx& vk) {
        if (ptr && mem) vk.UnmapMemory(vk.device, mem);
        if (buf) vk.DestroyBuffer(vk.device, buf, nullptr);
        if (mem) vk.FreeMemory(vk.device, mem, nullptr);
        *this = StagingBuf{};
    }
};

// Procedural rich synthetic scene (cityscape grid + soft hills + distinct landmarks) evaluated at fractional
// camera offset (ox, oy) so we have exact analytical ground-truth intermediate frames for any alpha!
void render_textured_scene(std::vector<uint8_t>& out, uint32_t w, uint32_t h, float ox, float oy, bool dark_alt = false) {
    out.resize(size_t(w) * h * 4);
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            const float wx = float(x) + ox;
            const float wy = float(y) + oy;
            float r, g, b;
            if (!dark_alt) {
                // Textured multi-frequency anime/Shibuya style scene (non-periodic landmarks + cel blocks).
                const float s1 = 0.5f + 0.5f * std::sin(wx * 0.045f + std::cos(wy * 0.032f) * 1.4f);
                const float s2 = 0.5f + 0.5f * std::cos(wy * 0.055f - wx * 0.021f);
                const int bx = int(std::floor(wx / 48.0f));
                const int by = int(std::floor(wy / 48.0f));
                const float cell = ((bx * 37 + by * 17) & 7) / 7.0f;
                const float fx = std::fmod(std::fmod(wx, 48.0f) + 48.0f, 48.0f);
                const float fy = std::fmod(std::fmod(wy, 48.0f) + 48.0f, 48.0f);
                const bool edge = (fx < 3.0f || fy < 3.0f);
                r = 0.20f + 0.45f * s1 + 0.25f * cell;
                g = 0.18f + 0.42f * s2 + 0.20f * (1.0f - cell);
                b = 0.25f + 0.38f * (s1 * s2) + 0.22f * cell;
                if (edge) { r *= 0.45f; g *= 0.45f; b *= 0.50f; }
                // Bright landmark circle moving with world space.
                const float dx = wx - float(w) * 0.45f;
                const float dy = wy - float(h) * 0.45f;
                if (dx * dx + dy * dy < 1600.0f) { r = 0.92f; g = 0.22f; b = 0.20f; }
            } else {
                // Hard cut alternative dark Velvet Room / Mementos scene.
                const float s = 0.5f + 0.5f * std::sin(wx * 0.09f - wy * 0.07f);
                r = 0.04f + 0.06f * s;
                g = 0.05f + 0.08f * s;
                b = 0.16f + 0.22f * (1.0f - s);
            }
            const size_t idx = (size_t(y) * w + x) * 4;
            out[idx + 0] = uint8_t(std::clamp(r * 255.0f, 0.0f, 255.0f));
            out[idx + 1] = uint8_t(std::clamp(g * 255.0f, 0.0f, 255.0f));
            out[idx + 2] = uint8_t(std::clamp(b * 255.0f, 0.0f, 255.0f));
            out[idx + 3] = 255;
        }
    }
}

// Overlay a high-contrast static Persona 5 style battle HUD (top-left bar + bottom-right HP/SP plate).
void draw_static_p5_hud(std::vector<uint8_t>& img, uint32_t w, uint32_t h) {
    auto fill_rect = [&](uint32_t x0, uint32_t y0, uint32_t rw, uint32_t rh, uint8_t r, uint8_t g, uint8_t b) {
        for (uint32_t y = y0; y < std::min(h, y0 + rh); y++) {
            for (uint32_t x = x0; x < std::min(w, x0 + rw); x++) {
                size_t idx = (size_t(y) * w + x) * 4;
                img[idx + 0] = r; img[idx + 1] = g; img[idx + 2] = b; img[idx + 3] = 255;
            }
        }
    };
    // Top-left P5R calendar/command plate
    fill_rect(16, 16, 140, 44, 15, 15, 18);
    fill_rect(16, 16, 6, 44, 232, 24, 34);
    fill_rect(30, 26, 110, 8, 248, 248, 244);
    fill_rect(30, 42, 82, 8, 232, 24, 34);
    // Bottom-right party HP/SP HUD
    fill_rect(w - 170, h - 64, 154, 48, 12, 12, 15);
    fill_rect(w - 162, h - 54, 138, 10, 56, 224, 118);
    fill_rect(w - 162, h - 36, 112, 10, 236, 72, 210);
}

// Draw moving foreground crowd silhouettes on top of the background.
void draw_crowd_objects(std::vector<uint8_t>& img, uint32_t w, uint32_t h, float t) {
    struct Actor { float x0, y0, vx, vy, rw, rh; uint8_t r, g, b; };
    const Actor actors[] = {
        {80.0f, 120.0f, 14.0f, 0.0f, 34.0f, 70.0f, 230, 50, 55},
        {240.0f, 100.0f, -12.0f, 2.0f, 38.0f, 76.0f, 245, 210, 60},
        {380.0f, 140.0f, 10.0f, -3.0f, 32.0f, 64.0f, 70, 195, 245},
    };
    for (const auto& a : actors) {
        const int x0 = int(std::lround(a.x0 + a.vx * t));
        const int y0 = int(std::lround(a.y0 + a.vy * t));
        const int x1 = x0 + int(a.rw);
        const int y1 = y0 + int(a.rh);
        for (int y = std::max(0, y0); y < std::min<int>(int(h), y1); y++) {
            for (int x = std::max(0, x0); x < std::min<int>(int(w), x1); x++) {
                const bool border = (x - x0 < 3 || x1 - x <= 3 || y - y0 < 3 || y1 - y <= 3);
                size_t idx = (size_t(y) * w + x) * 4;
                img[idx + 0] = border ? 18 : a.r;
                img[idx + 1] = border ? 18 : a.g;
                img[idx + 2] = border ? 22 : a.b;
                img[idx + 3] = 255;
            }
        }
    }
}

double compute_psnr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, uint32_t w, uint32_t h,
                    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    double mse = 0.0;
    uint64_t count = 0;
    for (uint32_t y = y0; y < y1; y++) {
        for (uint32_t x = x0; x < x1; x++) {
            const size_t idx = (size_t(y) * w + x) * 4;
            for (int c = 0; c < 3; c++) {
                const double d = double(a[idx + c]) - double(b[idx + c]);
                mse += d * d;
                count++;
            }
        }
    }
    if (count == 0) return 99.0;
    mse /= double(count);
    if (mse < 1e-9) return 99.0;
    return 10.0 * std::log10((255.0 * 255.0) / mse);
}

std::vector<uint8_t> linear_blend(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, float alpha) {
    std::vector<uint8_t> out(a.size());
    for (size_t i = 0; i < a.size(); i++) {
        out[i] = uint8_t(std::clamp(std::lround((1.0f - alpha) * a[i] + alpha * b[i]), 0l, 255l));
    }
    return out;
}

bool run_pair(VkCtx& vk, nx::lsfg::Engine& eng, StagingBuf& stg_in, StagingBuf& stg_out, StagingBuf& stg_scene,
              uint32_t w, uint32_t h, const std::vector<uint8_t>& f0, const std::vector<uint8_t>& f1,
              const std::vector<float>& alphas, std::vector<std::vector<uint8_t>>& outs, SceneStateCpu& scene_out,
              double& wall_ms_out) {
    const uint64_t img_bytes = uint64_t(w) * h * 4;
    auto upload_and_record = [&](const std::vector<uint8_t>& frame, const float* al, uint32_t cnt, bool read_outputs) {
        std::memcpy(stg_in.ptr, frame.data(), img_bytes);
        vk.begin_cb();
        nx::lsfg::Image& dst_in = eng.begin_input(vk.cb);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {w, h, 1};
        vk.CmdCopyBufferToImage(vk.cb, stg_in.buf, dst_in.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        const uint32_t produced = eng.record(vk.cb, al, cnt);
        if (read_outputs && produced > 0) {
            // Read back scene SSBO and generated outputs.
            VkBufferCopy bc{0, 0, sizeof(SceneStateCpu)};
            vk.CmdCopyBuffer(vk.cb, eng.scene_buffer(), stg_scene.buf, 1, &bc);
            for (uint32_t k = 0; k < produced; k++) {
                nx::lsfg::Image& oi = eng.output(k);
                VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                b.oldLayout = oi.layout;
                b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = oi.image;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vk.CmdPipelineBarrier(vk.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                      nullptr, 0, nullptr, 1, &b);
                oi.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

                VkBufferImageCopy obic{};
                obic.bufferOffset = uint64_t(k) * img_bytes;
                obic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                obic.imageExtent = {w, h, 1};
                vk.CmdCopyImageToBuffer(vk.cb, oi.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg_out.buf, 1, &obic);
            }
        }
        return vk.submit_and_wait();
    };

    eng.reset_history();
    if (!upload_and_record(f0, nullptr, 0, false)) return false;

    const auto t0 = std::chrono::steady_clock::now();
    if (!upload_and_record(f1, alphas.data(), uint32_t(alphas.size()), true)) return false;
    const auto t1 = std::chrono::steady_clock::now();
    wall_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::memcpy(&scene_out, stg_scene.ptr, sizeof(SceneStateCpu));
    outs.resize(alphas.size());
    for (size_t k = 0; k < alphas.size(); k++) {
        outs[k].resize(img_bytes);
        std::memcpy(outs[k].data(), stg_out.ptr + k * img_bytes, img_bytes);
    }
    return true;
}

bool test_pacer_and_adaptive() {
    using namespace nx::lsfg;
    bool ok = true;
    auto check = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL [pacer]: %s\n", msg);
            ok = false;
        }
    };

    // 1. 30 FPS -> 60 FPS (2x), 30 -> 90 (3x), 30 -> 120 (4x), 60 -> 120 (2x)
    struct ModeCase { double native_fps; uint32_t mult; double disp_hz; uint32_t expect_mult; const char* name; };
    const ModeCase cases[] = {
        {30.0, 2, 60.0, 2, "30->60 (2x)"},
        {30.0, 3, 90.0, 3, "30->90 (3x)"},
        {30.0, 4, 120.0, 4, "30->120 (4x)"},
        {60.0, 2, 120.0, 2, "60->120 (2x)"},
        {30.0, 4, 60.0, 2, "30fps 4x clamped on 60Hz display"},
    };
    for (const auto& tc : cases) {
        AdaptiveController ctrl;
        PacerConfig cfg{};
        cfg.enabled = true;
        cfg.requested_mult = tc.mult;
        cfg.target_fps = 0;
        cfg.adaptive = true;
        cfg.display_max_hz = tc.disp_hz;
        const uint64_t dt = uint64_t(1e9 / tc.native_fps);
        BatchPlan p{};
        uint64_t t = 1'000'000'000ull;
        for (int i = 0; i < 20; i++) {
            p = ctrl.plan_frame(t, 2.0, cfg);
            t += dt;
        }
        check(p.active_mult == tc.expect_mult, tc.name);
        check(p.gen_count == tc.expect_mult - 1u, tc.name);
        for (uint32_t k = 0; k < p.gen_count; k++) {
            const float expect_a = float(k + 1u) / float(tc.expect_mult);
            check(std::abs(p.alphas[k] - expect_a) < 1e-4f, "temporal alpha mismatch");
        }
        for (uint32_t i = 1; i < p.active_mult; i++) {
            check(p.schedule_ns[i] > p.schedule_ns[i - 1], "monotonic sub-frame schedule");
        }
        std::printf("  [PASS] Pacer %-34s active=%ux orig=%.1f out=%.1f est_lat=%.1f ms%s\n",
                    tc.name, p.active_mult, p.orig_fps, p.orig_fps * p.active_mult, p.estimated_latency_ms,
                    p.clamped_by_display ? " [display-clamped]" : "");
    }

    // 2. Adaptive stability step-down under sustained GPU overload & clean recovery
    {
        AdaptiveController ctrl;
        PacerConfig cfg{};
        cfg.enabled = true;
        cfg.requested_mult = 4;
        cfg.adaptive = true;
        cfg.display_max_hz = 120.0;
        uint64_t t = 1'000'000'000ull;
        const uint64_t dt = 33'333'333ull;
        BatchPlan p{};
        // Run 40 frames with high GPU cost (18 ms > 42% of 33.3 ms) -> must step down automatically!
        for (int i = 0; i < 40; i++) {
            p = ctrl.plan_frame(t, 18.0, cfg);
            t += dt;
        }
        check(p.active_mult < 4 && p.clamped_by_stability, "stability step-down under GPU overload");
        const uint32_t stepped = p.active_mult;
        // Run 220 clean frames (~7.3 s) with low GPU cost (2.5 ms) -> must recover back up!
        for (int i = 0; i < 220; i++) {
            p = ctrl.plan_frame(t, 2.5, cfg);
            t += dt;
        }
        check(p.active_mult > stepped, "stability recovery after GPU headroom returns");
        std::printf("  [PASS] Adaptive stability guard: 4x -> %ux under 18ms overload -> recovered to %ux\n",
                    stepped, p.active_mult);
    }

    // 3. Variable frame interval handling
    {
        AdaptiveController ctrl;
        PacerConfig cfg{};
        cfg.enabled = true;
        cfg.requested_mult = 3;
        cfg.adaptive = true;
        cfg.display_max_hz = 120.0;
        uint64_t t = 1'000'000'000ull;
        const uint64_t dts[] = {28'000'000ull, 41'000'000ull, 31'000'000ull, 36'000'000ull, 33'000'000ull};
        for (int i = 0; i < 25; i++) {
            BatchPlan p = ctrl.plan_frame(t, 2.0, cfg);
            check(p.schedule_ns[0] == t, "gen[0] starts immediately");
            check(p.schedule_ns[1] > p.schedule_ns[0] && p.schedule_ns[2] > p.schedule_ns[1], "variable interval order");
            t += dts[i % 5];
        }
        std::printf("  [PASS] Variable frame interval pacing preserved strict monotonic ordering\n");
    }

    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--benchmark") == 0) do_bench = true;
    }

    std::printf("=== LSFG Frame Generation Validation & Benchmark Suite ===\n");
    if (!test_pacer_and_adaptive()) return 1;

    VkCtx vk{};
    if (!vk.init()) {
        std::fprintf(stderr, "FAIL: Could not initialize Vulkan compute device\n");
        return 1;
    }

    nx::lsfg::Dispatch disp{};
    if (!disp.load(vk.gipa, vk.instance, vk.device)) {
        std::fprintf(stderr, "FAIL: Could not load LSFG Vulkan dispatch table\n");
        vk.destroy();
        return 1;
    }

    nx::lsfg::Engine eng;
    if (!eng.init(disp, vk.instance, vk.physical, vk.device, VK_NULL_HANDLE, vk.ts_bits)) {
        std::fprintf(stderr, "FAIL: LSFG Engine::init() failed on device (%s)\n", eng.last_error());
        vk.destroy();
        return 1;
    }
    std::printf("Vulkan Device: %s (storage_rgba8=%d, storage_rgba16f=%d, linear_rgba16f=%d, timestamps=%d, view_usage=%d, fmt_list=%d)\n",
                eng.caps().device_name, int(eng.caps().storage_rgba8), int(eng.caps().storage_rgba16f),
                int(eng.caps().linear_rgba16f), int(eng.caps().timestamps), int(eng.caps().view_usage),
                int(eng.caps().format_list));

    const uint32_t W = 640, H = 360;
    if (!eng.configure(W, H, 3, nx::lsfg::Quality::Balanced, VK_FORMAT_R8G8B8A8_UNORM, false)) {
        std::fprintf(stderr, "FAIL: Engine::configure(%ux%u) failed\n", W, H);
        eng.destroy();
        vk.destroy();
        return 1;
    }

    StagingBuf stg_in, stg_out, stg_scene;
    if (!stg_in.create(vk, uint64_t(W) * H * 4) ||
        !stg_out.create(vk, uint64_t(W) * H * 4 * 3) ||
        !stg_scene.create(vk, 64)) {
        std::fprintf(stderr, "FAIL: Staging buffer allocation failed\n");
        eng.destroy();
        vk.destroy();
        return 1;
    }

    bool all_ok = true;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::fprintf(stderr, "FAIL [gpu]: %s\n", msg);
            all_ok = false;
        }
    };

    std::vector<uint8_t> f0, f1, gt;
    std::vector<std::vector<uint8_t>> outs;
    SceneStateCpu scene{};
    double wall_ms = 0.0;
    // Exclude 24px viewport border when measuring interior motion PSNR (border disocclusion enters from outside).
    const uint32_t bx = 24, by = 24;

    // Scenario 1: Static scene
    {
        render_textured_scene(f0, W, H, 0.0f, 0.0f);
        f1 = f0;
        expect(run_pair(vk, eng, stg_in, stg_out, stg_scene, W, H, f0, f1, {0.5f}, outs, scene, wall_ms), "static run");
        const double psnr = compute_psnr(outs[0], f0, W, H, 0, 0, W, H);
        std::printf("  [TEST] Static scene:          PSNR=%.2f dB, scene_cut=%.0f, wall=%.2f ms\n",
                    psnr, scene.scene_cut, wall_ms);
        expect(psnr > 50.0, "static scene PSNR > 50 dB");
        expect(scene.scene_cut < 0.5f, "static scene must not trigger scene_cut");
    }

    // Scenario 2: Camera Panning (2x, 3x, 4x) & Fast Camera Sweep
    {
        const float dx = 14.0f, dy = -4.0f;
        render_textured_scene(f0, W, H, 0.0f, 0.0f);
        render_textured_scene(f1, W, H, dx, dy);

        // 2x (alpha = 0.5)
        expect(run_pair(vk, eng, stg_in, stg_out, stg_scene, W, H, f0, f1, {0.5f}, outs, scene, wall_ms), "pan 2x");
        render_textured_scene(gt, W, H, dx * 0.5f, dy * 0.5f);
        const double p_fg = compute_psnr(outs[0], gt, W, H, bx, by, W - bx, H - by);
        const double p_dup = compute_psnr(f0, gt, W, H, bx, by, W - bx, H - by);
        const double p_lin = compute_psnr(linear_blend(f0, f1, 0.5f), gt, W, H, bx, by, W - bx, H - by);
        std::printf("  [TEST] Camera pan 2x (a=0.5): LSFG=%.2f dB vs Blend=%.2f dB vs Dup=%.2f dB (+%.2f dB gain) [cut=%.0f cost=%.3f flow=(%.2f,%.2f)]\n",
                    p_fg, p_lin, p_dup, p_fg - std::max(p_lin, p_dup), scene.scene_cut, scene.mean_cost,
                    scene.global_flow_x, scene.global_flow_y);
        expect(p_fg > p_lin + 8.0 && p_fg > p_dup + 10.0, "2x optical flow must strongly outperform blend & dup");

        // 3x (alpha = 1/3, 2/3)
        expect(run_pair(vk, eng, stg_in, stg_out, stg_scene, W, H, f0, f1, {1.0f / 3.0f, 2.0f / 3.0f}, outs, scene, wall_ms), "pan 3x");
        for (int k = 0; k < 2; k++) {
            const float a = float(k + 1) / 3.0f;
            render_textured_scene(gt, W, H, dx * a, dy * a);
            const double fg = compute_psnr(outs[k], gt, W, H, bx, by, W - bx, H - by);
            const double ln = compute_psnr(linear_blend(f0, f1, a), gt, W, H, bx, by, W - bx, H - by);
            std::printf("  [TEST] Camera pan 3x (a=%.2f): LSFG=%.2f dB vs Blend=%.2f dB (+%.2f dB gain)\n",
                        a, fg, ln, fg - ln);
            expect(fg > ln + 6.0, "3x optical flow must strongly outperform linear blend");
        }

        // 4x (alpha = 1/4, 2/4, 3/4)
        expect(run_pair(vk, eng, stg_in, stg_out, stg_scene, W, H, f0, f1, {0.25f, 0.5f, 0.75f}, outs, scene, wall_ms), "pan 4x");
        for (int k = 0; k < 3; k++) {
            const float a = float(k + 1) / 4.0f;
            render_textured_scene(gt, W, H, dx * a, dy * a);
            const double fg = compute_psnr(outs[k], gt, W, H, bx, by, W - bx, H - by);
            const double ln = compute_psnr(linear_blend(f0, f1, a), gt, W, H, bx, by, W - bx, H - by);
            std::printf("  [TEST] Camera pan 4x (a=%.2f): LSFG=%.2f dB vs Blend=%.2f dB (+%.2f dB gain)\n",
                        a, fg, ln, fg - ln);
            expect(fg > ln + 5.0, "4x optical flow must strongly outperform linear blend");
        }

        // Fast camera sweep (+28, +10 px)
        const float fdx = 28.0f, fdy = 10.0f;
        render_textured_scene(f0, W, H, 0.0f, 0.0f);
        render_textured_scene(f1, W, H, fdx, fdy);
        render_textured_scene(gt, W, H, fdx * 0.5f, fdy * 0.5f);
        expect(run_pair(vk, eng, stg_in, stg_out, stg_scene, W, H, f0, f1, {0.5f}, outs, scene, wall_ms), "fast pan");
        const double fp_fg = compute_psnr(outs[0], gt, W, H, 40, 24, W - 40, H - 24);
        const double fp_ln = compute_psnr(linear_blend(f0, f1, 0.5f), gt, W, H, 40, 24, W - 40, H - 24);
        std::printf("  [TEST] Fast camera (28,10px): LSFG=%.2f dB vs Blend=%.2f dB (+%.2f dB gain)\n",
                    fp_fg, fp_ln, fp_fg - fp_ln);
        expect(fp_fg > fp_ln + 6.0, "fast camera motion must outperform linear blend");
    }

    // Scenario 3: Battle scene (moving 3D background + crisp static P5R HUD overlay)
    {
        render_textured_scene(f0, W, H, 0.0f, 0.0f);
        render_textured_scene(f1, W, H, 16.0f, 0.0f);
        render_textured_scene(gt, W, H, 8.0f, 0.0f);
        draw_static_p5_hud(f0, W, H);
        draw_static_p5_hud(f1, W, H);
        draw_static_p5_hud(gt, W, H);
        expect(run_pair(vk, eng, stg_in, stg_out, stg_scene, W, H, f0, f1, {0.5f}, outs, scene, wall_ms), "battle HUD");
        const double hud_psnr = compute_psnr(outs[0], gt, W, H, 16, 16, 156, 60);
        const double bg_psnr = compute_psnr(outs[0], gt, W, H, 180, 70, W - 180, H - 70);
        const double bg_lin = compute_psnr(linear_blend(f0, f1, 0.5f), gt, W, H, 180, 70, W - 180, H - 70);
        std::printf("  [TEST] Battle + static HUD:   HUD PSNR=%.2f dB (crisp), 3D BG=%.2f dB vs Blend=%.2f dB\n",
                    hud_psnr, bg_psnr, bg_lin);
        expect(hud_psnr > 42.0, "static HUD must remain crisp without motion warping");
        expect(bg_psnr > bg_lin + 8.0, "3D background behind HUD must interpolate cleanly");
    }

    // Scenario 4: Crowded area (multi-object independent motions + disocclusions)
    {
        render_textured_scene(f0, W, H, 0.0f, 0.0f);
        render_textured_scene(f1, W, H, -8.0f, 0.0f);
        render_textured_scene(gt, W, H, -4.0f, 0.0f);
        draw_crowd_objects(f0, W, H, 0.0f);
        draw_crowd_objects(f1, W, H, 1.0f);
        draw_crowd_objects(gt, W, H, 0.5f);
        expect(run_pair(vk, eng, stg_in, stg_out, stg_scene, W, H, f0, f1, {0.5f}, outs, scene, wall_ms), "crowd");
        const double cr_fg = compute_psnr(outs[0], gt, W, H, bx, by, W - bx, H - by);
        const double cr_ln = compute_psnr(linear_blend(f0, f1, 0.5f), gt, W, H, bx, by, W - bx, H - by);
        const double cr_dp = compute_psnr(f0, gt, W, H, bx, by, W - bx, H - by);
        std::printf("  [TEST] Crowded multi-object:  LSFG=%.2f dB vs Blend=%.2f dB vs Dup=%.2f dB\n",
                    cr_fg, cr_ln, cr_dp);
        expect(cr_fg > cr_ln + 3.0 && cr_fg > cr_dp + 4.0, "crowded multi-motion scene must beat blend & dup");
    }

    // Scenario 5: Hard scene transition / cut
    {
        render_textured_scene(f0, W, H, 0.0f, 0.0f, false);
        render_textured_scene(f1, W, H, 0.0f, 0.0f, true);
        expect(run_pair(vk, eng, stg_in, stg_out, stg_scene, W, H, f0, f1, {0.5f}, outs, scene, wall_ms), "scene cut");
        const double hold_psnr = compute_psnr(outs[0], f0, W, H, 0, 0, W, H);
        std::printf("  [TEST] Hard scene transition: scene_cut=%.0f, mean_cost=%.3f, hold_PSNR=%.2f dB\n",
                    scene.scene_cut, scene.mean_cost, hold_psnr);
        expect(scene.scene_cut > 0.5f, "hard scene transition must set scene_cut=1 on GPU");
        expect(hold_psnr > 50.0, "hard scene transition must cleanly hold prev frame without ghosting");
    }

    // Scenario 6: sRGB & BGRA window-target formats (EXTENDED_USAGE_BIT + sampled alt_view compatibility)
    {
        const struct FmtCase { VkFormat fmt; bool swap_rb; const char* name; } fmts[] = {
            {VK_FORMAT_R8G8B8A8_SRGB, false, "R8G8B8A8_SRGB"},
            {VK_FORMAT_B8G8R8A8_UNORM, true, "B8G8R8A8_UNORM"},
        };
        for (const auto& fc : fmts) {
            const bool cfg_ok = eng.configure(W, H, 2, nx::lsfg::Quality::Balanced, fc.fmt, fc.swap_rb);
            expect(cfg_ok, fc.name);
            if (!cfg_ok) continue;
            render_textured_scene(f0, W, H, 0.0f, 0.0f);
            render_textured_scene(f1, W, H, 12.0f, -2.0f);
            render_textured_scene(gt, W, H, 6.0f, -1.0f);
            expect(run_pair(vk, eng, stg_in, stg_out, stg_scene, W, H, f0, f1, {0.5f}, outs, scene, wall_ms), fc.name);
            const double psnr = compute_psnr(outs[0], gt, W, H, bx, by, W - bx, H - by);
            const double lin = compute_psnr(linear_blend(f0, f1, 0.5f), gt, W, H, bx, by, W - bx, H - by);
            std::printf("  [TEST] Format %-14s alt_view=%d, LSFG=%.2f dB vs Blend=%.2f dB\n",
                        fc.name, int(eng.output(0).alt_view != VK_NULL_HANDLE), psnr, lin);
            expect(psnr > lin + 8.0, "sRGB/BGRA format interpolation quality");
            if (eng.caps().view_usage) {
                expect(eng.output(0).alt_view != VK_NULL_HANDLE, "alt_view created with EXTENDED_USAGE_BIT");
            }
        }
    }

    // Benchmark sweep across resolutions & quality tiers
    if (do_bench && all_ok) {
        std::printf("\n=== Quality & Resolution Benchmark (Device: %s) ===\n", eng.caps().device_name);
        std::printf("%-10s %-11s %-4s %-9s %-10s %-10s %-10s\n",
                    "Res", "Quality", "Mode", "VRAM(MB)", "GPU(ms)", "Wall(ms)", "PSNR(dB)");
        struct BenchCfg { uint32_t w, h; nx::lsfg::Quality q; uint32_t mult; };
        const BenchCfg bcfgs[] = {
            {640, 360, nx::lsfg::Quality::Performance, 2},
            {640, 360, nx::lsfg::Quality::Balanced, 2},
            {640, 360, nx::lsfg::Quality::Quality, 2},
            {960, 540, nx::lsfg::Quality::Performance, 2},
            {960, 540, nx::lsfg::Quality::Balanced, 2},
            {960, 540, nx::lsfg::Quality::Quality, 2},
            {1280, 720, nx::lsfg::Quality::Performance, 2},
            {1280, 720, nx::lsfg::Quality::Balanced, 2},
            {1280, 720, nx::lsfg::Quality::Balanced, 3},
            {1280, 720, nx::lsfg::Quality::Balanced, 4},
            {1280, 720, nx::lsfg::Quality::Quality, 2},
        };
        for (const auto& bc : bcfgs) {
            stg_in.destroy(vk);
            stg_out.destroy(vk);
            if (!eng.configure(bc.w, bc.h, bc.mult - 1, bc.q, VK_FORMAT_R8G8B8A8_UNORM, false)) continue;
            if (!stg_in.create(vk, uint64_t(bc.w) * bc.h * 4) ||
                !stg_out.create(vk, uint64_t(bc.w) * bc.h * 4 * (bc.mult - 1)))
                continue;
            render_textured_scene(f0, bc.w, bc.h, 0.0f, 0.0f);
            render_textured_scene(f1, bc.w, bc.h, 14.0f, -4.0f);
            std::vector<float> al;
            for (uint32_t k = 1; k < bc.mult; k++) al.push_back(float(k) / float(bc.mult));
            double wms = 0.0;
            run_pair(vk, eng, stg_in, stg_out, stg_scene, bc.w, bc.h, f0, f1, al, outs, scene, wms);
            render_textured_scene(gt, bc.w, bc.h, 14.0f * al[0], -4.0f * al[0]);
            const double psnr = compute_psnr(outs[0], gt, bc.w, bc.h, 24, 24, bc.w - 24, bc.h - 24);
            const double gms = eng.gpu_ms();
            char res_s[24];
            std::snprintf(res_s, sizeof res_s, "%ux%u", bc.w, bc.h);
            std::printf("%-10s %-11s %ux   %-9.2f %-10.2f %-10.2f %-10.2f\n",
                        res_s, nx::lsfg::quality_name(bc.q), bc.mult,
                        double(eng.vram_bytes()) / (1024.0 * 1024.0), gms >= 0.0 ? gms : wms, wms, psnr);
        }
    }

    stg_in.destroy(vk);
    stg_out.destroy(vk);
    stg_scene.destroy(vk);
    eng.destroy();
    vk.destroy();

    if (!all_ok) {
        std::fprintf(stderr, "LSFG Vulkan test FAILED\n");
        return 1;
    }
    std::printf("ALL LSFG VULKAN & PACING TESTS PASSED!\n");
    return 0;
}
