// LSFG frame generation (runtime/src/nvn/nvn_lsfg_core.cpp): what every stage shares. One descriptor set layout for
// all stages (bindings 0-3 sampled images, 4 a storage image, 5 the scene-state buffer) and one push-constant block.
// Every image stays in VK_IMAGE_LAYOUT_GENERAL while the engine works on it; sampled reads go through one linear,
// clamp-to-edge sampler, so a single bilinear tap at the centre of a 2x2 block is that block's exact average.

layout(push_constant) uniform PC {
    ivec2 out_size;  // the image this dispatch writes (texels)
    vec2 inv_out;    // 1 / out_size
    float alpha;     // synthesis: the intermediate frame's time between the previous (0) and current (1) frame
    float p0;        // stage specific (see each shader)
    int mode;        // stage specific
    int quality;     // 0 performance, 1 balanced, 2 quality
    float p1;        // stage specific
    float p2;        // stage specific
    int flags;       // bit 0: the source's red and blue are swapped (BGRA bits in an RGBA view)
    int pad0;
} pc;

// Rec. 601 luma of whatever the source holds (gamma-encoded for 8-bit swapchain-class formats: perceptual).
float luma_of(vec3 c) {
    return (pc.flags & 1) != 0 ? dot(c, vec3(0.114, 0.587, 0.299)) : dot(c, vec3(0.299, 0.587, 0.114));
}

// The scene-state buffer the scene pass writes and the synthesis pass reads (no CPU round trip).
#define LSFG_SCENE_BLOCK                                                                                          \
    layout(std430, set = 0, binding = 5) buffer Scene {                                                          \
        float mean_cost;      /* mean motion-compensated residual (coarse level), 0..1 */                         \
        float mean_zero;      /* mean residual with zero motion */                                               \
        float luma_prev;      /* mean luma of the previous frame */                                              \
        float luma_curr;      /* mean luma of the current frame */                                               \
        vec2 global_flow;     /* confidence-weighted mean motion (coarse-level texels) */                         \
        float scene_cut;      /* 1: the frames show different scenes (cut, flash, fade to black) */              \
        float coverage;       /* share of coarse texels with reliable motion */                                  \
    } scene;
