// LSFG-style frame generation: the Vulkan compute engine (nvn_lsfg_core.h). No NVN, no runtime globals: the
// runtime (nvn_lsfg.cpp) and the headless test (tests/lsfg_vulkan_test.cpp) both drive it.
#include "nvn_lsfg_core.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace nx::lsfg {

namespace {
#include "nvn_lsfg_spirv.inc"

// Tuning shared by every quality level (see the shaders for what each means).
constexpr float kMotionPenalty = 0.008f;  // flow: spatial smoothness prior for cel-shaded anime scenes
constexpr float kCutResidual = 0.10f;     // scene: mean compensated residual of a cut
constexpr float kCutLumaJump = 0.18f;     // scene: mean luma jump of a flash / fade
constexpr float kOcclusionTau = 0.05f;    // synthesis: disagreement where disocclusion handling starts

struct Push {
    int32_t out_size[2];
    float inv_out[2];
    float alpha, p0;
    int32_t mode, quality;
    float p1, p2;
    int32_t flags, pad0;
};
static_assert(sizeof(Push) == 48, "push block layout (lsfg_common.glsl)");
}  // namespace

const char* quality_name(Quality q) {
    switch (q) {
        case Quality::Performance: return "performance";
        case Quality::Quality: return "quality";
        default: return "balanced";
    }
}

bool Dispatch::load(PFN_vkGetInstanceProcAddr gipa, VkInstance instance, VkDevice device) {
    if (!gipa || !instance) return false;
    PFN_vkGetDeviceProcAddr gdpa = nullptr;
    if (device) gdpa = reinterpret_cast<PFN_vkGetDeviceProcAddr>(gipa(instance, "vkGetDeviceProcAddr"));
    bool ok = true;
#define NX_LSFG_LOAD(n)                                                                                   \
    do {                                                                                                  \
        PFN_vkVoidFunction fn = nullptr;                                                                  \
        if (gdpa && device && std::strncmp(#n, "GetPhysicalDevice", 17) != 0) fn = gdpa(device, "vk" #n); \
        if (!fn) fn = gipa(instance, "vk" #n);                                                            \
        n = reinterpret_cast<PFN_vk##n>(fn);                                                              \
        ok = ok && n != nullptr;                                                                          \
    } while (0);
    NX_LSFG_VK_FUNCS(NX_LSFG_LOAD)
#undef NX_LSFG_LOAD
    return ok;
}

uint32_t Engine::memory_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) const {
    for (uint32_t k = 0; k < mem_.memoryTypeCount; k++)
        if ((bits >> k) & 1 && (mem_.memoryTypes[k].propertyFlags & want) == want &&
            !(mem_.memoryTypes[k].propertyFlags & avoid))
            return k;
    for (uint32_t k = 0; k < mem_.memoryTypeCount; k++)
        if ((bits >> k) & 1 && (mem_.memoryTypes[k].propertyFlags & want) == want) return k;
    for (uint32_t k = 0; k < mem_.memoryTypeCount; k++)
        if ((bits >> k) & 1) return k;
    return UINT32_MAX;
}

bool Engine::init(const Dispatch& vk, VkInstance, VkPhysicalDevice physical, VkDevice device, VkPipelineCache cache,
                  uint32_t timestamp_valid_bits) {
    if (pipelines_ok_) return true;
    err_[0] = '\0';
    vk_ = vk;
    device_ = device;
    physical_ = physical;
    vk_.GetPhysicalDeviceMemoryProperties(physical, &mem_);
    VkPhysicalDeviceProperties props{};
    vk_.GetPhysicalDeviceProperties(physical, &props);
    std::memcpy(caps_.device_name, props.deviceName, sizeof caps_.device_name);
    // Capability detection, no vendor assumptions: storage on RGBA8 and RGBA16F is core-mandatory, but a driver that
    // does not report it gets no frame generation instead of undefined behaviour.
    VkFormatProperties fp{};
    vk_.GetPhysicalDeviceFormatProperties(physical, VK_FORMAT_R8G8B8A8_UNORM, &fp);
    caps_.storage_rgba8 = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) &&
                          (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);
    vk_.GetPhysicalDeviceFormatProperties(physical, VK_FORMAT_R16G16B16A16_SFLOAT, &fp);
    caps_.storage_rgba16f = fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    caps_.linear_rgba16f = fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    caps_.timestamps = timestamp_valid_bits != 0 && props.limits.timestampPeriod > 0.0f;
    caps_.timestamp_period_ns = props.limits.timestampPeriod;
    caps_.view_usage = props.apiVersion >= VK_API_VERSION_1_1;
    caps_.format_list = props.apiVersion >= VK_API_VERSION_1_2;
    if (!caps_.storage_rgba8 || !caps_.storage_rgba16f || !caps_.linear_rgba16f) {
        std::snprintf(err_, sizeof err_, "caps rgba8=%d rgba16f=%d lin16f=%d",
                      int(caps_.storage_rgba8), int(caps_.storage_rgba16f), int(caps_.linear_rgba16f));
        return false;
    }
    pipelines_ok_ = make_pipelines(cache);
    if (!pipelines_ok_) destroy();
    return pipelines_ok_;
}

bool Engine::make_pipelines(VkPipelineCache cache) {
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.maxLod = 0.0f;
    if (VkResult r = vk_.CreateSampler(device_, &si, nullptr, &sampler_); r != VK_SUCCESS) {
        std::snprintf(err_, sizeof err_, "CreateSampler=%d", int(r));
        return false;
    }
    VkDescriptorSetLayoutBinding b[6]{};
    for (uint32_t k = 0; k < 4; k++)
        b[k] = {k, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &sampler_};
    b[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b[5] = {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 6, li.pBindings = b;
    if (VkResult r = vk_.CreateDescriptorSetLayout(device_, &li, nullptr, &set_layout_); r != VK_SUCCESS) {
        std::snprintf(err_, sizeof err_, "CreateDescriptorSetLayout=%d", int(r));
        return false;
    }
    VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.setLayoutCount = 1, pli.pSetLayouts = &set_layout_, pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pc;
    if (VkResult r = vk_.CreatePipelineLayout(device_, &pli, nullptr, &layout_); r != VK_SUCCESS) {
        std::snprintf(err_, sizeof err_, "CreatePipelineLayout=%d", int(r));
        return false;
    }
    auto build = [&](const char* name, const uint32_t* code, size_t bytes, VkPipeline* out) {
        VkShaderModuleCreateInfo mi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        mi.codeSize = bytes, mi.pCode = code;
        VkShaderModule m = VK_NULL_HANDLE;
        if (VkResult r = vk_.CreateShaderModule(device_, &mi, nullptr, &m); r != VK_SUCCESS) {
            std::snprintf(err_, sizeof err_, "CreateShaderModule(%s)=%d", name, int(r));
            return false;
        }
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT, ci.stage.module = m, ci.stage.pName = "main";
        ci.layout = layout_;
        VkResult r = vk_.CreateComputePipelines(device_, cache, 1, &ci, nullptr, out);
        if (r != VK_SUCCESS && cache != VK_NULL_HANDLE)
            r = vk_.CreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, out);
        vk_.DestroyShaderModule(device_, m, nullptr);
        if (r != VK_SUCCESS) std::snprintf(err_, sizeof err_, "CreateComputePipelines(%s)=%d", name, int(r));
        return r == VK_SUCCESS;
    };
    if (!build("luma", kLsfgLuma, sizeof kLsfgLuma, &luma_) ||
        !build("down", kLsfgDown, sizeof kLsfgDown, &down_) ||
        !build("flow", kLsfgFlow, sizeof kLsfgFlow, &flow_) ||
        !build("filter", kLsfgFilter, sizeof kLsfgFilter, &filter_) ||
        !build("scene", kLsfgScene, sizeof kLsfgScene, &scene_) ||
        !build("synth", kLsfgSynth, sizeof kLsfgSynth, &synth_))
        return false;
    if (caps_.timestamps) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP, qi.queryCount = 2 * kQuerySlots;
        if (vk_.CreateQueryPool(device_, &qi, nullptr, &queries_) != VK_SUCCESS) caps_.timestamps = false;
    }
    // The scene-state buffer (32 bytes, device-local): written and read only by the GPU in production;
    // TRANSFER_SRC_BIT lets standalone tests read it back to verify scene-cut and global-flow accuracy.
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = 64;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (VkResult r = vk_.CreateBuffer(device_, &bi, nullptr, &scene_buf_); r != VK_SUCCESS) {
        std::snprintf(err_, sizeof err_, "CreateBuffer(scene)=%d", int(r));
        return false;
    }
    VkMemoryRequirements req{};
    vk_.GetBufferMemoryRequirements(device_, scene_buf_, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX || vk_.AllocateMemory(device_, &ai, nullptr, &scene_mem_) != VK_SUCCESS) {
        std::snprintf(err_, sizeof err_, "AllocateMemory(scene) failed");
        return false;
    }
    return vk_.BindBufferMemory(device_, scene_buf_, scene_mem_, 0) == VK_SUCCESS;
}

void Engine::destroy() {
    release_images();
    if (!device_) return;
    auto pipe = [&](VkPipeline& p) {
        if (p) vk_.DestroyPipeline(device_, p, nullptr);
        p = VK_NULL_HANDLE;
    };
    pipe(luma_), pipe(down_), pipe(flow_), pipe(filter_), pipe(scene_), pipe(synth_);
    if (layout_) vk_.DestroyPipelineLayout(device_, layout_, nullptr);
    if (set_layout_) vk_.DestroyDescriptorSetLayout(device_, set_layout_, nullptr);
    if (sampler_) vk_.DestroySampler(device_, sampler_, nullptr);
    if (queries_) vk_.DestroyQueryPool(device_, queries_, nullptr);
    if (scene_buf_) vk_.DestroyBuffer(device_, scene_buf_, nullptr);
    if (scene_mem_) vk_.FreeMemory(device_, scene_mem_, nullptr);
    layout_ = VK_NULL_HANDLE, set_layout_ = VK_NULL_HANDLE, sampler_ = VK_NULL_HANDLE, queries_ = VK_NULL_HANDLE;
    scene_buf_ = VK_NULL_HANDLE, scene_mem_ = VK_NULL_HANDLE;
    pipelines_ok_ = false;
}

bool Engine::make_image(Image& img, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                        VkFormat alt_format) {
    bool alt = caps_.view_usage && alt_format != VK_FORMAT_UNDEFINED && alt_format != fmt;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    // Vulkan 1.1 requires VK_IMAGE_CREATE_EXTENDED_USAGE_BIT whenever a STORAGE_BIT image has a sampled-only
    // sRGB/BGRA view whose format does not support STORAGE_IMAGE_BIT (strictly enforced by ARM Mali drivers).
    VkFormat fmt_list[2] = {fmt, alt_format};
    VkImageFormatListCreateInfo flci{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    flci.viewFormatCount = 2;
    flci.pViewFormats = fmt_list;
    if (alt) {
        ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        if (caps_.format_list) ci.pNext = &flci;
    }
    ci.imageType = VK_IMAGE_TYPE_2D, ci.format = fmt, ci.extent = {w, h, 1};
    ci.mipLevels = 1, ci.arrayLayers = 1, ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL, ci.usage = usage, ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult r = vk_.CreateImage(device_, &ci, nullptr, &img.image);
    if (r != VK_SUCCESS && alt) {
        // Fallback if driver rejects mutable/extended-usage flags on this format.
        alt = false;
        ci.flags = 0;
        ci.pNext = nullptr;
        r = vk_.CreateImage(device_, &ci, nullptr, &img.image);
    }
    if (r != VK_SUCCESS) {
        std::snprintf(err_, sizeof err_, "CreateImage(%ux%u,fmt=%d)=%d", w, h, int(fmt), int(r));
        return false;
    }
    VkMemoryRequirements req{};
    vk_.GetImageMemoryRequirements(device_, img.image, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (ai.memoryTypeIndex == UINT32_MAX || vk_.AllocateMemory(device_, &ai, nullptr, &img.memory) != VK_SUCCESS ||
        vk_.BindImageMemory(device_, img.image, img.memory, 0) != VK_SUCCESS) {
        std::snprintf(err_, sizeof err_, "Alloc/BindImage(%ux%u) failed", w, h);
        return false;
    }
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image, vi.viewType = VK_IMAGE_VIEW_TYPE_2D, vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (VkResult vr = vk_.CreateImageView(device_, &vi, nullptr, &img.view); vr != VK_SUCCESS) {
        std::snprintf(err_, sizeof err_, "CreateImageView(fmt=%d)=%d", int(fmt), int(vr));
        return false;
    }
    if (alt) {  // sampled only: an sRGB or BGRA format has no storage support, the view must not claim it
        VkImageViewUsageCreateInfo uci{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        uci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        vi.pNext = &uci, vi.format = alt_format;
        // Never fail image creation if an optional alt_view is rejected by a driver; fall back cleanly to img.view.
        if (vk_.CreateImageView(device_, &vi, nullptr, &img.alt_view) != VK_SUCCESS) img.alt_view = VK_NULL_HANDLE;
    }
    img.format = fmt, img.width = w, img.height = h, img.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    img.bytes = req.size;
    vram_bytes_ += req.size;
    return true;
}

void Engine::free_image(Image& img) {
    if (img.alt_view) vk_.DestroyImageView(device_, img.alt_view, nullptr);
    if (img.view) vk_.DestroyImageView(device_, img.view, nullptr);
    if (img.image) vk_.DestroyImage(device_, img.image, nullptr);
    if (img.memory) vk_.FreeMemory(device_, img.memory, nullptr);
    img = Image{};
}

void Engine::release_images() {
    if (!device_) return;
    for (auto& i : in_) free_image(i);
    for (auto& p : pyr_)
        for (auto& i : p) free_image(i);
    for (auto& i : flow_lvl_) free_image(i);
    free_image(flow_tmp_);
    for (auto& i : flow_f_) free_image(i);
    for (auto& bank : out_)
        for (auto& i : bank) free_image(i);
    if (pool_) vk_.DestroyDescriptorPool(device_, pool_, nullptr);
    pool_ = VK_NULL_HANDLE;
    std::memset(sets_, 0, sizeof sets_);
    width_ = height_ = outputs_ = 0;
    vram_bytes_ = 0;
    have_prev_ = false;
    have_flow_ = false;
    cur_ = 0;
}

bool Engine::configure(uint32_t width, uint32_t height, uint32_t outputs, Quality quality, VkFormat view_format,
                       bool swap_rb) {
    if (!pipelines_ok_ || !width || !height) return false;
    outputs = std::clamp<uint32_t>(outputs, 1, kMaxOutputs);
    if (!caps_.view_usage) view_format = VK_FORMAT_R8G8B8A8_UNORM;
    if (width == width_ && height == height_ && outputs == outputs_ && quality == quality_ &&
        view_format == view_format_ && swap_rb == swap_rb_)
        return true;
    release_images();
    quality_ = quality, view_format_ = view_format, swap_rb_ = swap_rb;
    // 5-level YCbCr pyramid budget tuned for ARM Mali-G57 MC2 (Helio G100), Adreno, and Xclipse:
    //   Performance: <= 256px wide (256x144 -> 128x72 -> 64x36 -> 32x18 -> 16x9, exact /2 at every level!)
    //   Balanced:    <= 320px wide (320x180 -> 160x90 -> 80x45 -> 40x23 -> 20x12) — sweet spot (~2.5-3 ms on Mali-G57 MC2)
    //   Quality:     <= 384px wide (384x216 -> 192x108 -> 96x54 -> 48x27 -> 24x14) — crisp fine-scale flow
    const uint32_t max_lw = quality == Quality::Quality ? 384u : (quality == Quality::Balanced ? 320u : 256u);
    uint32_t w0 = std::max(16u, (width + 1u) / 2u);
    uint32_t h0 = std::max(16u, (height + 1u) / 2u);
    if (w0 > max_lw) {
        h0 = std::max(16u, uint32_t((uint64_t(h0) * max_lw + w0 / 2u) / w0));
        w0 = max_lw;
    }
    lw_[0] = w0, lh_[0] = h0;
    for (uint32_t l = 1; l < kLevels; l++)
        lw_[l] = std::max(6u, (lw_[l - 1] + 1u) / 2u), lh_[l] = std::max(6u, (lh_[l - 1] + 1u) / 2u);
    const VkImageUsageFlags work = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    bool ok = true;
    for (auto& i : in_)
        ok = ok && make_image(i, width, height, VK_FORMAT_R8G8B8A8_UNORM,
                              VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                              view_format);
    for (auto& p : pyr_)
        for (uint32_t l = 0; l < kLevels; l++)
            ok = ok && make_image(p[l], lw_[l], lh_[l], VK_FORMAT_R8G8B8A8_UNORM, work, VK_FORMAT_UNDEFINED);
    for (uint32_t l = 0; l < kLevels; l++)
        ok = ok && make_image(flow_lvl_[l], lw_[l], lh_[l], VK_FORMAT_R16G16B16A16_SFLOAT, work, VK_FORMAT_UNDEFINED);
    ok = ok && make_image(flow_tmp_, lw_[0], lh_[0], VK_FORMAT_R16G16B16A16_SFLOAT, work, VK_FORMAT_UNDEFINED);
    for (auto& i : flow_f_)
        ok = ok && make_image(i, lw_[0], lh_[0], VK_FORMAT_R16G16B16A16_SFLOAT, work, VK_FORMAT_UNDEFINED);
    for (uint32_t p = 0; p < 2; p++)
        for (uint32_t k = 0; k < outputs; k++)
            ok = ok && make_image(out_[p][k], width, height, VK_FORMAT_R8G8B8A8_UNORM,
                                  work | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, view_format);
    width_ = width, height_ = height, outputs_ = outputs;
    ok = ok && make_sets();
    if (!ok) {
        release_images();
        return false;
    }
    return true;
}

bool Engine::make_sets() {
    VkDescriptorPoolSize sizes[3] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 384},
                                     {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 96},
                                     {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 96}};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets = 96, dpi.poolSizeCount = 3, dpi.pPoolSizes = sizes;
    if (VkResult r = vk_.CreateDescriptorPool(device_, &dpi, nullptr, &pool_); r != VK_SUCCESS) {
        std::snprintf(err_, sizeof err_, "CreateDescriptorPool=%d", int(r));
        return false;
    }
    auto alloc = [&](VkDescriptorSet& s) {
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        ai.descriptorPool = pool_, ai.descriptorSetCount = 1, ai.pSetLayouts = &set_layout_;
        VkResult r = vk_.AllocateDescriptorSets(device_, &ai, &s);
        if (r != VK_SUCCESS) std::snprintf(err_, sizeof err_, "AllocateDescriptorSets=%d", int(r));
        return r == VK_SUCCESS;
    };
    // Write every binding (0..5) on every set so mobile drivers (Mali) never encounter unwritten descriptors.
    struct W {
        VkDescriptorSet set;
        const Image* sampled[4];
        const Image* storage;
        bool scene;
    };
    auto write = [&](const W& w) {
        VkDescriptorImageInfo ii[5]{};
        VkDescriptorBufferInfo bi{scene_buf_, 0, VK_WHOLE_SIZE};
        VkWriteDescriptorSet ws[6]{};
        const Image* fallback_sampled = w.sampled[0] ? w.sampled[0] : &in_[0];
        for (uint32_t k = 0; k < 4; k++) {
            const Image* src = w.sampled[k] ? w.sampled[k] : fallback_sampled;
            const bool is_in = (src == &in_[0] || src == &in_[1]);
            ii[k] = {sampler_, src->view,
                     is_in ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL};
            ws[k] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            ws[k].dstSet = w.set, ws[k].dstBinding = k, ws[k].descriptorCount = 1;
            ws[k].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ws[k].pImageInfo = &ii[k];
        }
        const Image* sto = w.storage ? w.storage : &flow_tmp_;
        ii[4] = {VK_NULL_HANDLE, sto->view, VK_IMAGE_LAYOUT_GENERAL};
        ws[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        ws[4].dstSet = w.set, ws[4].dstBinding = 4, ws[4].descriptorCount = 1;
        ws[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, ws[4].pImageInfo = &ii[4];

        ws[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        ws[5].dstSet = w.set, ws[5].dstBinding = 5, ws[5].descriptorCount = 1;
        ws[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, ws[5].pBufferInfo = &bi;
        vk_.UpdateDescriptorSets(device_, 6, ws, 0, nullptr);
    };
    for (uint32_t p = 0; p < 2; p++) {
        const uint32_t q = p ^ 1;  // the previous frame's parity
        Sets& s = sets_[p];
        if (!alloc(s.luma)) return false;
        write({s.luma, {&in_[p], nullptr, nullptr, nullptr}, &pyr_[p][0], false});
        for (uint32_t l = 1; l < kLevels; l++) {
            if (!alloc(s.down[l])) return false;
            write({s.down[l], {&pyr_[p][l - 1], nullptr, nullptr, nullptr}, &pyr_[p][l], false});
        }
        for (uint32_t l = 0; l < kLevels; l++) {
            if (!alloc(s.flow[l])) return false;
            const Image* coarse = l + 1 < kLevels ? &flow_lvl_[l + 1] : &flow_f_[q];
            write({s.flow[l], {&pyr_[q][l], &pyr_[p][l], coarse, &flow_f_[q]}, &flow_lvl_[l], false});
        }
        if (!alloc(s.filter_h) || !alloc(s.filter_v) || !alloc(s.scene)) return false;
        write({s.filter_h, {&flow_lvl_[0], &pyr_[p][0], nullptr, nullptr}, &flow_tmp_, false});
        write({s.filter_v, {&flow_tmp_, &pyr_[p][0], nullptr, nullptr}, &flow_f_[p], false});
        write({s.scene, {&flow_lvl_[2], &pyr_[q][2], &pyr_[p][2], nullptr}, nullptr, true});
        for (uint32_t k = 0; k < outputs_; k++) {
            if (!alloc(s.synth[k])) return false;
            write({s.synth[k], {&in_[q], &in_[p], &flow_f_[p], nullptr}, &out_[p][k], true});
        }
    }
    return true;
}

void Engine::to_layout(VkCommandBuffer cb, Image& img, VkImageLayout layout) {
    if (img.layout == layout) return;
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    b.oldLayout = img.layout, b.newLayout = layout;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img.image;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk_.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                           0, nullptr, 1, &b);
    img.layout = layout;
}

void Engine::barrier_compute(VkCommandBuffer cb) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vk_.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                           0, nullptr, 0, nullptr);
}

void Engine::dispatch(VkCommandBuffer cb, VkPipeline pipe, VkDescriptorSet set, uint32_t w, uint32_t h, float alpha,
                      float p0, int mode, float p1, float p2) {
    Push p{};
    p.out_size[0] = int32_t(w), p.out_size[1] = int32_t(h);
    p.inv_out[0] = 1.0f / float(w), p.inv_out[1] = 1.0f / float(h);
    p.alpha = alpha, p.p0 = p0, p.mode = mode, p.quality = int32_t(quality_), p.p1 = p1, p.p2 = p2;
    p.flags = swap_rb_ ? 1 : 0;
    vk_.CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vk_.CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout_, 0, 1, &set, 0, nullptr);
    vk_.CmdPushConstants(cb, layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof p, &p);
    if (pipe == scene_)
        vk_.CmdDispatch(cb, 1, 1, 1);
    else
        vk_.CmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
}

Image& Engine::begin_input(VkCommandBuffer cb) {
    to_layout(cb, in_[cur_], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    return in_[cur_];
}

uint32_t Engine::record(VkCommandBuffer cb, const float* alphas, uint32_t count) {
    if (!configured()) return 0;
    count = std::min(count, outputs_);
    const uint32_t p = cur_, q = cur_ ^ 1;
    const uint32_t slot = uint32_t(frames_ % kQuerySlots);
    bool timed = false;
    if (caps_.timestamps) {
        gpu_ms();  // collects what came back, frees the slots
        if (!query_frame_[slot]) {
            vk_.CmdResetQueryPool(cb, queries_, 2 * slot, 2);
            vk_.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries_, 2 * slot);
            timed = true;
        }
    }
    to_layout(cb, in_[p], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    for (uint32_t l = 0; l < kLevels; l++) to_layout(cb, pyr_[p][l], VK_IMAGE_LAYOUT_GENERAL);
    const bool generate = have_prev_ && count > 0 && in_[q].layout != VK_IMAGE_LAYOUT_UNDEFINED;
    if (generate) {
        to_layout(cb, in_[q], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        for (uint32_t l = 0; l < kLevels; l++) to_layout(cb, flow_lvl_[l], VK_IMAGE_LAYOUT_GENERAL);
        to_layout(cb, flow_tmp_, VK_IMAGE_LAYOUT_GENERAL);
        to_layout(cb, flow_f_[p], VK_IMAGE_LAYOUT_GENERAL);
        to_layout(cb, flow_f_[q], VK_IMAGE_LAYOUT_GENERAL);
        for (uint32_t k = 0; k < count; k++) to_layout(cb, out_[p][k], VK_IMAGE_LAYOUT_GENERAL);
    }
    const Sets& s = sets_[p];
    const int luma_mode = (width_ >= lw_[0] * 3u) ? 4 : 2;
    dispatch(cb, luma_, s.luma, lw_[0], lh_[0], 0.0f, 0.0f, luma_mode);
    for (uint32_t l = 1; l < kLevels; l++) {
        barrier_compute(cb);
        dispatch(cb, down_, s.down[l], lw_[l], lh_[l], 0.0f, 0.0f, 0);
    }
    if (generate) {
        const float coarse_r = 2.0f;  // L4 is 1/64 res: +-2 covers +-128 full-res px cleanly without periodic aliasing
        const float temp_scale = have_flow_ ? (float(lw_[kLevels - 1]) / float(lw_[0])) : 0.0f;
        for (int l = int(kLevels) - 1; l >= 0; l--) {
            barrier_compute(cb);
            const bool coarsest = (l == int(kLevels) - 1);
            dispatch(cb, flow_, s.flow[l], lw_[l], lh_[l], 0.0f, coarse_r, coarsest ? 1 : 0, kMotionPenalty,
                     coarsest ? temp_scale : 0.0f);
        }
        barrier_compute(cb);
        dispatch(cb, filter_, s.filter_h, lw_[0], lh_[0], 0.0f, 0.0f, 0);
        dispatch(cb, scene_, s.scene, lw_[2], lh_[2], 0.0f, kCutResidual, 0, kCutLumaJump);
        barrier_compute(cb);
        dispatch(cb, filter_, s.filter_v, lw_[0], lh_[0], 0.0f, 0.0f, 1);
        barrier_compute(cb);
        for (uint32_t k = 0; k < count; k++)
            dispatch(cb, synth_, s.synth[k], width_, height_, std::clamp(alphas[k], 0.0f, 1.0f), kOcclusionTau, 0);
        have_flow_ = true;
    }
    // The outputs (and the inputs, which the caller's present pass may sample) are complete for whatever follows.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    vk_.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                           nullptr, 0, nullptr);
    frames_++;
    if (timed) {
        vk_.CmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries_, 2 * slot + 1);
        query_frame_[slot] = frames_;
    }
    have_prev_ = true;
    cur_ ^= 1;
    return generate ? count : 0;
}

void Engine::prepare_for_present(VkCommandBuffer cb, uint32_t count) {
    if (!configured()) return;
    count = std::min(count, outputs_);
    const uint32_t prev = cur_ ^ 1;
    to_layout(cb, in_[prev], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    for (uint32_t k = 0; k < count; k++) to_layout(cb, out_[prev][k], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
}

double Engine::gpu_ms() {
    if (!caps_.timestamps) return -1.0;
    // Oldest first, without waiting: a slot whose results are not back yet is left for later.
    for (uint32_t k = 0; k < kQuerySlots; k++) {
        if (!query_frame_[k]) continue;
        uint64_t t[2] = {};
        VkResult r = vk_.GetQueryPoolResults(device_, queries_, 2 * k, 2, sizeof t, t, sizeof t[0],
                                             VK_QUERY_RESULT_64_BIT);
        if (r != VK_SUCCESS) continue;
        query_frame_[k] = 0;
        if (t[1] <= t[0]) continue;
        const double ms = double(t[1] - t[0]) * double(caps_.timestamp_period_ns) / 1e6;
        if (ms > 500.0) continue;
        gpu_ms_ = gpu_ms_ < 0.0 ? ms : gpu_ms_ + (ms - gpu_ms_) * 0.125;
    }
    return gpu_ms_;
}

}  // namespace nx::lsfg
