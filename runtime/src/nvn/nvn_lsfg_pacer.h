// LSFG adaptive multiplier and sub-frame pacing controller. Pure C++ (no Vulkan or NVN dependencies) so both
// nvn_lsfg.cpp and tests/lsfg_vulkan_test.cpp run the exact same scheduling and stability logic.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace nx::lsfg {

struct PacerConfig {
    bool enabled = false;
    uint32_t requested_mult = 2;  // 2, 3, or 4
    uint32_t target_fps = 0;      // 0 = auto (requested_mult * native FPS, bounded by display max Hz)
    bool adaptive = true;
    double display_max_hz = 60.0;
};

struct BatchPlan {
    uint32_t active_mult = 1;       // 1 = pass-through, 2..4 = frame generation active
    uint32_t gen_count = 0;         // active_mult - 1 (0..3)
    float alphas[3] = {};           // temporal positions in (0, 1): 1/M, 2/M, ..., (M-1)/M
    uint64_t schedule_ns[4] = {};   // target presentation timestamps: [0..gen_count-1] generated, [gen_count] real
    double native_period_ms = 33.333;
    double orig_fps = 30.0;
    double estimated_latency_ms = 0.0;
    bool clamped_by_display = false;
    bool clamped_by_stability = false;
    bool clamped_by_target = false;
};

class AdaptiveController {
public:
    void reset() {
        last_frame_ns_ = 0;
        period_ns_ = 33'333'333.0;
        stability_cap_ = 4;
        overload_streak_ = 0;
        overload_start_ns_ = 0;
        clean_start_ns_ = 0;
        cooldown_until_ns_ = 0;
        win_scheduled_ = 0;
        win_dropped_ = 0;
    }

    void note_batch_outcome(uint32_t scheduled, uint32_t dropped) {
        win_scheduled_ += scheduled;
        win_dropped_ += dropped;
        if (win_scheduled_ > 60) {
            win_scheduled_ = (win_scheduled_ + 1) / 2;
            win_dropped_ = (win_dropped_ + 1) / 2;
        }
    }

    uint32_t stability_cap() const { return stability_cap_; }
    double smoothed_period_ms() const { return period_ns_ / 1e6; }

    BatchPlan plan_frame(uint64_t now_ns, double gpu_ms, const PacerConfig& cfg) {
        BatchPlan plan{};
        if (last_frame_ns_ != 0 && now_ns > last_frame_ns_) {
            const uint64_t dt = now_ns - last_frame_ns_;
            // Ignore loading pauses (> 250 ms) or tiny duplicate bursts (< 4 ms) when tracking frame cadence.
            if (dt >= 4'000'000ull && dt <= 250'000'000ull) {
                const double alpha = (std::abs(double(dt) - period_ns_) > period_ns_ * 0.35) ? 0.30 : 0.15;
                period_ns_ += (double(dt) - period_ns_) * alpha;
            }
        }
        last_frame_ns_ = now_ns;
        period_ns_ = std::clamp(period_ns_, 7'500'000.0, 100'000'000.0);

        const double period_ms = period_ns_ / 1e6;
        const double orig_fps = 1000.0 / period_ms;
        plan.native_period_ms = period_ms;
        plan.orig_fps = orig_fps;

        if (!cfg.enabled) {
            plan.active_mult = 1;
            plan.gen_count = 0;
            plan.schedule_ns[0] = now_ns;
            return plan;
        }

        const uint32_t desired = std::clamp(cfg.requested_mult, 2u, 4u);
        uint32_t mult = desired;

        // Evaluate GPU compute headroom and stale-subframe drop ratio for stability protection.
        const double drop_ratio = win_scheduled_ >= 8 ? double(win_dropped_) / double(win_scheduled_) : 0.0;
        const double gpu_budget_ratio = (gpu_ms > 0.0) ? (gpu_ms / period_ms) : 0.0;
        const bool overloaded =
            (cfg.adaptive && (gpu_budget_ratio > 0.42 || gpu_ms > 15.0 || drop_ratio > 0.25)) ||
            (!cfg.adaptive && (gpu_budget_ratio > 0.78 || gpu_ms > 24.0 || drop_ratio > 0.55));
        const bool clean = (gpu_budget_ratio < 0.24 && gpu_ms < 10.0 && drop_ratio < 0.06);

        if (overloaded) {
            clean_start_ns_ = 0;
            if (overload_streak_ == 0) overload_start_ns_ = now_ns;
            overload_streak_++;
            const bool sustained = (overload_streak_ >= 12) || (now_ns >= overload_start_ns_ + 500'000'000ull);
            if (sustained && now_ns >= cooldown_until_ns_ && stability_cap_ > 1) {
                stability_cap_--;
                overload_streak_ = 0;
                overload_start_ns_ = 0;
                win_scheduled_ = win_dropped_ = 0;
                cooldown_until_ns_ = now_ns + 4'000'000'000ull;
            }
        } else {
            overload_streak_ = 0;
            overload_start_ns_ = 0;
            if (clean && stability_cap_ < 4 && now_ns >= cooldown_until_ns_) {
                if (clean_start_ns_ == 0) clean_start_ns_ = now_ns;
                if (now_ns >= clean_start_ns_ + 4'000'000'000ull) {
                    stability_cap_++;
                    clean_start_ns_ = 0;
                    cooldown_until_ns_ = now_ns + 2'000'000'000ull;
                }
            } else {
                clean_start_ns_ = 0;
            }
        }

        // Target FPS cap (applies whenever user picks a finite Target FPS such as 60, 90, or 120).
        if (cfg.target_fps > 0) {
            const uint32_t target_cap =
                std::clamp<uint32_t>(uint32_t(std::floor(double(cfg.target_fps) / std::max(orig_fps, 10.0) + 0.35)), 1u, 4u);
            if (target_cap < mult) {
                mult = target_cap;
                plan.clamped_by_target = true;
            }
        }

        // Display refresh cap when adaptive mode is enabled (avoid wasting GPU generating > display max Hz).
        if (cfg.adaptive && cfg.display_max_hz > 1.0) {
            const uint32_t disp_cap =
                std::clamp<uint32_t>(uint32_t(std::floor(cfg.display_max_hz / std::max(orig_fps, 10.0) + 0.35)), 1u, 4u);
            if (disp_cap < mult) {
                mult = disp_cap;
                plan.clamped_by_display = true;
            }
        }

        // Stability cap (automatic step-down if higher multipliers are unstable on the current GPU/scene).
        if (stability_cap_ < mult) {
            mult = stability_cap_;
            plan.clamped_by_stability = true;
        }

        plan.active_mult = std::clamp(mult, 1u, 4u);
        plan.gen_count = plan.active_mult - 1u;
        for (uint32_t k = 0; k < plan.gen_count; k++) {
            plan.alphas[k] = float(k + 1u) / float(plan.active_mult);
        }

        // Distribute generated frames and the real frame evenly across the smoothed native interval.
        // Generated frame 0 is presented immediately after compute completes; the real frame lands slightly
        // before the next native frame arrives so it does not collide with frame N+1.
        const double sub_ns = period_ns_ / double(plan.active_mult);
        for (uint32_t i = 0; i < plan.active_mult; i++) {
            uint64_t offset = uint64_t(double(i) * sub_ns);
            if (i == plan.active_mult - 1u && plan.active_mult > 1u) {
                const uint64_t max_off = uint64_t(period_ns_ * 0.92);
                if (offset > max_off) offset = max_off;
            }
            plan.schedule_ns[i] = now_ns + offset;
        }

        if (plan.active_mult > 1u) {
            const double hold_ms = (double(plan.active_mult - 1u) / double(plan.active_mult)) * period_ms;
            plan.estimated_latency_ms = hold_ms + std::max(0.0, gpu_ms);
        } else {
            plan.estimated_latency_ms = 0.0;
        }
        return plan;
    }

private:
    uint64_t last_frame_ns_ = 0;
    double period_ns_ = 33'333'333.0;
    uint32_t stability_cap_ = 4;
    uint32_t overload_streak_ = 0;
    uint64_t overload_start_ns_ = 0;
    uint64_t clean_start_ns_ = 0;
    uint64_t cooldown_until_ns_ = 0;
    uint32_t win_scheduled_ = 0;
    uint32_t win_dropped_ = 0;
};

}  // namespace nx::lsfg
