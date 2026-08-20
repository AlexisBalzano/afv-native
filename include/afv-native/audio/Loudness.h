/* audio/Loudness.h
 *
 * This file is part of AFV-Native.
 *
 * Loudness normalization (ITU-R BS.1770-4 / EBU R128).
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *    may be used to endorse or promote products derived from this software
 *    without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES ARE DISCLAIMED.
 */
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace afv_native { namespace audio {

// --------------------------------------------------------------------------
// Small shared helpers.
// --------------------------------------------------------------------------

inline double dbToLinear(double db) { return std::pow(10.0, db / 20.0); }

inline double linearToDb(double lin) {
    return lin > 1e-12 ? 20.0 * std::log10(lin) : -240.0;
}

// BS.1770 loudness of a mean-square value, for a single channel of weight 1.0.
// afv-native is mono end to end, so the multi-channel weighting table never
// comes into play.
inline double lufsFromMeanSquare(double meanSquare) {
    return meanSquare > 1e-24 ? -0.691 + 10.0 * std::log10(meanSquare) : -200.0;
}

// --------------------------------------------------------------------------
// ITU-R BS.1770-4 K-weighting.
//
// Stage 1 is a ~+4 dB high shelf standing in for the acoustic effect of a head,
// stage 2 is the RLB high-pass that throws away rumble. The published
// coefficient table only covers 48 kHz, so both biquads are derived from the
// analogue prototype at run time: the demo WAVs are 44.1 kHz while afv-native
// decodes Opus at 48 kHz, and both have to measure correctly.
// --------------------------------------------------------------------------
class KWeightingFilter {
public:
    explicit KWeightingFilter(double sampleRate);

    void  reset();
    float process(float x);

private:
    struct Biquad {
        double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
        double z1 = 0.0, z2 = 0.0;

        double process(double x) {            // transposed direct form II
            const double y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            return y;
        }
        void reset() { z1 = z2 = 0.0; }
    };

    Biquad shelf_;
    Biquad hpf_;
};

// --------------------------------------------------------------------------
// Gated loudness meter (BS.1770-4 / EBU R128).
//
// Everything is built on 10 ms sub-blocks: a 400 ms gating block is 40 of them
// and the 75 %-overlap hop is 10 of them. Those same sub-blocks also give a
// usable estimate long before the first 400 ms block closes, which is what lets
// the normalizer commit a gain after only 145 ms of lookahead.
//
// Both results are cached and only recomputed when a block closes, so the
// per-sample cost is two biquads and an accumulate.
// --------------------------------------------------------------------------
class LoudnessMeter {
public:
    static constexpr double kAbsoluteGateLufs = -70.0;
    static constexpr double kRelativeGateLu   = -10.0;
    static constexpr double kNoSignalLufs     = -200.0;

    explicit LoudnessMeter(double sampleRate, double historySeconds = 30.0);

    void reset();
    void process(const float* samples, std::size_t count);
    void processSample(float x);

    bool   hasIntegrated() const { return !blocks_.empty(); }

    // Gated integrated loudness. This is the number that makes two different
    // transmissions match: pauses and mic breaths are gated out, so it tracks
    // how loud the speech itself was rather than how much silence surrounded it.
    double integratedLufs() const { return integratedCache_; }

    // Absolute-gated mean of every sub-block seen so far. Coarser, but valid
    // from 10 ms in, so the normalizer has something to act on during lookahead.
    double primingLufs() const { return primingCache_; }

    double bestEstimateLufs() const {
        return hasIntegrated() && integratedCache_ > kNoSignalLufs ? integratedCache_
                                                                   : primingCache_;
    }

    // How many 10 ms sub-blocks carried real signal. Used to decide whether the
    // priming estimate is trustworthy enough to commit a gain to.
    std::size_t voicedSubBlocks() const { return primingCount_; }

private:
    void closeSubBlock();
    void closeGatingBlock();

    KWeightingFilter filter_;

    std::size_t subBlockSamples_;
    std::size_t subBlockPos_   = 0;
    double      subBlockSumSq_ = 0.0;

    std::vector<double> recent_;          // last 40 sub-block sums (the 400 ms window)
    std::size_t recentPos_       = 0;
    std::size_t recentCount_     = 0;
    std::size_t sinceLastBlock_  = 0;

    std::deque<double> blocks_;           // mean square of each 400 ms gating block
    std::size_t maxBlocks_;

    double      primingSumSq_ = 0.0;
    std::size_t primingCount_ = 0;

    double integratedCache_ = kNoSignalLufs;
    double primingCache_    = kNoSignalLufs;
};

// --------------------------------------------------------------------------
// 4x-oversampled true-peak detector (BS.1770-4 Annex 2).
//
// Shortened to 12 taps per phase rather than the reference 48; for a -1.5 dBTP
// ceiling with several dB of headroom that is comfortably accurate, and it is
// cheap enough to run per sample inside the limiter.
//
// The reported peak lags its input by kLatency samples.
// --------------------------------------------------------------------------
class TruePeakDetector {
public:
    static constexpr std::size_t kTaps      = 12;
    static constexpr std::size_t kPhases    = 4;
    static constexpr std::size_t kCenterTap = 5;  // phase 0 is a delta here, so the
                                                  // original sample peaks survive exactly
    static constexpr std::size_t kLatency   = kTaps - 1 - kCenterTap;

    TruePeakDetector();

    void   reset();
    double process(float x);   // magnitude of the largest interpolated peak

private:
    static const double* coefficients();          // kPhases * kTaps, built once

    float       history_[kTaps] = {};
    std::size_t pos_ = 0;
};

// Offline true-peak of a whole buffer, in dBTP. Used for reporting.
double measureTruePeakDb(const float* samples, std::size_t count);

// Offline gated integrated loudness of a whole buffer, in LUFS.
double measureIntegratedLufs(const float* samples, std::size_t count, double sampleRate);

}} // namespace afv_native::audio
