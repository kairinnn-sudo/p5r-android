// LSFG-style frame generation: the GPU engine (Vulkan compute), independent of NVN and of the runtime's function
// table so a headless test can drive the very same pipelines (tests/lsfg_vulkan_test.cpp).
//
// Per real frame: the window crop is copied into one of two input images; a 4-level luma pyramid is built for it; a
// coarse-to-fine symmetric block-matching flow is estimated against the previous frame's pyramid, regularised by a
// weighted vector median; a one-workgroup pass derives the scene state (cut detection, global motion) into a
// device-local buffer; then each requested intermediate frame (time alpha in (0, 1)) is synthesised by
// motion-compensated bidirectional warping with hypothesis selection and disocclusion handling. Nothing is read back to
// the CPU; GPU time is measured with timestamps when the queue supports them.
// docs/LSFG_FRAME_GENERATION.md describes the stages and their costs.
#pragma once

#include <cstdint>
#include <vulkan/vulkan.h>

namespace nx::lsfg {

// The Vulkan entry points the engine uses, loaded through vkGetInstanceProcAddr (device commands included: the
// loader's trampolines dispatch them; the runtime passes the same proc-addr function its own device uses).
#define NX_LSFG_VK_FUNCS(X)                                                                                         \
    X(GetPhysicalDeviceProperties) X(GetPhysicalDeviceMemoryProperties) X(GetPhysicalDeviceFormatProperties)       \
    X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(AllocateMemory) X(FreeMemory) X(BindImageMemory) \
    X(CreateImageView) X(DestroyImageView) X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements)          \
    X(BindBufferMemory) X(CreateSampler) X(DestroySampler) X(CreateDescriptorSetLayout)                            \
    X(DestroyDescriptorSetLayout) X(CreatePipelineLayout) X(DestroyPipelineLayout) X(CreateDescriptorPool)         \
    X(DestroyDescriptorPool) X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateShaderModule)               \
    X(DestroyShaderModule) X(CreateComputePipelines) X(DestroyPipeline) X(CreateQueryPool) X(DestroyQueryPool)     \
    X(GetQueryPoolResults) X(CmdPipelineBarrier) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdPushConstants)  \
    X(CmdDispatch) X(CmdResetQueryPool) X(CmdWriteTimestamp) X(CmdFillBuffer)

struct Dispatch {
#define NX_LSFG_DECL(n) PFN_vk##n n = nullptr;
    NX_LSFG_VK_FUNCS(NX_LSFG_DECL)
#undef NX_LSFG_DECL
    bool load(PFN_vkGetInstanceProcAddr gipa, VkInstance instance, VkDevice device = VK_NULL_HANDLE);
};

enum class Quality : int { Performance = 0, Balanced = 1, Quality = 2 };
const char* quality_name(Quality q);

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;      // the engine's own view (storage + sampled)
    VkImageView alt_view = VK_NULL_HANDLE;  // outputs: a sampled-only view in the source's format (sRGB / BGRA)
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0, height = 0;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint64_t bytes = 0;
};

struct Caps {
    bool storage_rgba8 = false, storage_rgba16f = false, linear_rgba16f = false;
    bool timestamps = false;
    float timestamp_period_ns = 1.0f;
    bool view_usage = false;  // VkImageViewUsageCreateInfo (Vulkan 1.1): sRGB / BGRA views of storage images
    bool format_list = false; // Vulkan 1.2 core VkImageFormatListCreateInfo
    char device_name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE] = {};
};

class Engine {
public:
    static constexpr uint32_t kLevels = 5;
    static constexpr uint32_t kMaxOutputs = 3;  // 4x: three intermediate frames

    // `timestamp_valid_bits`: of the queue family the command buffers go to (0: no GPU timing).
    bool init(const Dispatch& vk, VkInstance instance, VkPhysicalDevice physical, VkDevice device,
              VkPipelineCache cache, uint32_t timestamp_valid_bits);
    void destroy();  // the device must be idle as far as the engine's work goes
    bool ready() const { return pipelines_ok_; }
    const Caps& caps() const { return caps_; }

    // Sizes the images for a `width` x `height` crop, `outputs` intermediate frames and `quality`; `view_format`: the
    // format the outputs are sampled as (the source's, when it is an 8-bit 4-channel format; else RGBA8 UNORM). Images
    // are kept when nothing changed; otherwise the history is dropped (the next frame starts a new pair).
    bool configure(uint32_t width, uint32_t height, uint32_t outputs, Quality quality, VkFormat view_format,
                   bool swap_rb);
    void release_images();  // 0 bytes held afterwards (frame generation turned off)
    bool configured() const { return width_ != 0; }
    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    uint32_t outputs() const { return outputs_; }
    Quality quality() const { return quality_; }
    uint64_t vram_bytes() const { return vram_bytes_; }

    // The input image of the frame to come, transitioned to TRANSFER_DST_OPTIMAL: the caller records a copy or blit
    // of the window crop into it (all of it), then calls record().
    Image& begin_input(VkCommandBuffer cb);
    // Builds the pyramid of the new frame and, when a previous frame exists, the flow and `count` intermediate frames
    // at times alphas[0..count). Returns the number of intermediate frames written (0 for the first frame of a pair).
    uint32_t record(VkCommandBuffer cb, const float* alphas, uint32_t count);
    void reset_history() { have_prev_ = false; have_flow_ = false; }
    bool has_history() const { return have_prev_; }

    // Output k of the most recently recorded frame (double-buffered by parity so frame N+1 compute never races
    // with frame N presentation). prepare_for_present() transitions the active real frame and outputs to
    // SHADER_READ_ONLY_OPTIMAL so the present pass can sample them with optimal cache/compression.
    Image& output(uint32_t k) { return out_[cur_ ^ 1][k]; }
    Image& last_input() { return in_[cur_ ^ 1]; }
    uint32_t next_parity() const { return cur_; }
    uint32_t last_parity() const { return cur_ ^ 1; }
    void set_output_layout(uint32_t k, VkImageLayout layout) { out_[cur_ ^ 1][k].layout = layout; }
    void prepare_for_present(VkCommandBuffer cb, uint32_t count);
    VkBuffer scene_buffer() const { return scene_buf_; }

    // The GPU time of the last frame whose timestamps came back (ms, smoothed), or -1 before any.
    double gpu_ms();
    uint64_t frames() const { return frames_; }
    const char* last_error() const { return err_; }

private:
    bool make_pipelines(VkPipelineCache cache);
    bool make_image(Image& img, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, VkFormat alt_format);
    void free_image(Image& img);
    bool make_sets();
    void barrier_compute(VkCommandBuffer cb);
    void to_layout(VkCommandBuffer cb, Image& img, VkImageLayout layout);
    void dispatch(VkCommandBuffer cb, VkPipeline pipe, VkDescriptorSet set, uint32_t w, uint32_t h, float alpha,
                  float p0, int mode, float p1 = 0.0f, float p2 = 0.0f);
    uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid = 0) const;

    Dispatch vk_{};
    VkDevice device_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mem_{};
    Caps caps_{};
    bool pipelines_ok_ = false;
    char err_[128] = {};

    VkSampler sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout layout_ = VK_NULL_HANDLE;
    VkPipeline luma_ = VK_NULL_HANDLE, down_ = VK_NULL_HANDLE, flow_ = VK_NULL_HANDLE, filter_ = VK_NULL_HANDLE,
               scene_ = VK_NULL_HANDLE, synth_ = VK_NULL_HANDLE;
    VkQueryPool queries_ = VK_NULL_HANDLE;
    static constexpr uint32_t kQuerySlots = 4;
    uint64_t query_frame_[kQuerySlots] = {};  // the frame recorded into each slot (0: none pending)
    double gpu_ms_ = -1.0;

    // Images: two inputs, two pyramids, double-buffered filtered flow (for temporal prior), and two output banks.
    Image in_[2], pyr_[2][kLevels], flow_lvl_[kLevels], flow_tmp_, flow_f_[2], out_[2][kMaxOutputs];
    VkBuffer scene_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory scene_mem_ = VK_NULL_HANDLE;
    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    struct Sets {
        VkDescriptorSet luma, down[kLevels], flow[kLevels], filter_h, filter_v, scene, synth[kMaxOutputs];
    } sets_[2]{};  // by the current frame's parity

    uint32_t width_ = 0, height_ = 0, outputs_ = 0, lw_[kLevels] = {}, lh_[kLevels] = {};
    Quality quality_ = Quality::Balanced;
    VkFormat view_format_ = VK_FORMAT_R8G8B8A8_UNORM;
    bool swap_rb_ = false;
    uint32_t cur_ = 0;  // the parity of the frame being recorded
    bool have_prev_ = false;
    bool have_flow_ = false;
    uint64_t frames_ = 0, vram_bytes_ = 0;
};

}  // namespace nx::lsfg
