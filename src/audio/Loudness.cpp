/* audio/Loudness.cpp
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
#include "afv-native/audio/Loudness.h"

#include <algorithm>
#include <cmath>

namespace afv_native { namespace audio {

namespace {
constexpr double kPi = 3.14159265358979323846;

constexpr std::size_t kSubBlocksPerGatingBlock = 40;  // 400 ms / 10 ms
constexpr std::size_t kSubBlocksPerHop         = 10;  // 100 ms hop = 75 % overlap
} // namespace

// ---------------------------------------------------------------------------
// KWeightingFilter
// ---------------------------------------------------------------------------

KWeightingFilter::KWeightingFilter(double sampleRate) {
    // Stage 1: high shelf. Constants are the analogue prototype from BS.1770-4;
    // bilinear-transforming them per rate reproduces the published 48 kHz table
    // exactly and stays correct at 44.1 kHz.
    {
        const double f0 = 1681.974450955533;
        const double G  = 3.999843853973347;
        const double Q  = 0.7071752369554196;

        const double K  = std::tan(kPi * f0 / sampleRate);
        const double Vh = std::pow(10.0, G / 20.0);
        const double Vb = std::pow(Vh, 0.4996667741545416);
        const double a0 = 1.0 + K / Q + K * K;

        shelf_.b0 = (Vh + Vb * K / Q + K * K) / a0;
        shelf_.b1 = 2.0 * (K * K - Vh) / a0;
        shelf_.b2 = (Vh - Vb * K / Q + K * K) / a0;
        shelf_.a1 = 2.0 * (K * K - 1.0) / a0;
        shelf_.a2 = (1.0 - K / Q + K * K) / a0;
    }

    // Stage 2: RLB high-pass.
    {
        const double f0 = 38.13547087602444;
        const double Q  = 0.5003270373238773;
        const double K  = std::tan(kPi * f0 / sampleRate);
        const double a0 = 1.0 + K / Q + K * K;

        hpf_.b0 =  1.0;
        hpf_.b1 = -2.0;
        hpf_.b2 =  1.0;
        hpf_.a1 = 2.0 * (K * K - 1.0) / a0;
        hpf_.a2 = (1.0 - K / Q + K * K) / a0;
    }
}

void KWeightingFilter::reset() {
    shelf_.reset();
    hpf_.reset();
}

float KWeightingFilter::process(float x) {
    return static_cast<float>(hpf_.process(shelf_.process(static_cast<double>(x))));
}

// ---------------------------------------------------------------------------
// LoudnessMeter
// ---------------------------------------------------------------------------

LoudnessMeter::LoudnessMeter(double sampleRate, double historySeconds)
    : filter_(sampleRate),
      subBlockSamples_(static_cast<std::size_t>(std::lround(sampleRate * 0.010))),
      recent_(kSubBlocksPerGatingBlock, 0.0),
      maxBlocks_(std::max<std::size_t>(kSubBlocksPerGatingBlock,
                                       static_cast<std::size_t>(historySeconds * 10.0))) {
    if (subBlockSamples_ == 0) subBlockSamples_ = 1;
}

void LoudnessMeter::reset() {
    filter_.reset();
    subBlockPos_    = 0;
    subBlockSumSq_  = 0.0;
    std::fill(recent_.begin(), recent_.end(), 0.0);
    recentPos_      = 0;
    recentCount_    = 0;
    sinceLastBlock_ = 0;
    blocks_.clear();
    primingSumSq_   = 0.0;
    primingCount_   = 0;
    integratedCache_ = kNoSignalLufs;
    primingCache_    = kNoSignalLufs;
}

void LoudnessMeter::processSample(float x) {
    const double k = filter_.process(x);
    subBlockSumSq_ += k * k;
    if (++subBlockPos_ >= subBlockSamples_) closeSubBlock();
}

void LoudnessMeter::process(const float* samples, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) processSample(samples[i]);
}

void LoudnessMeter::closeSubBlock() {
    const double sum = subBlockSumSq_;

    recent_[recentPos_] = sum;
    recentPos_ = (recentPos_ + 1) % kSubBlocksPerGatingBlock;
    if (recentCount_ < kSubBlocksPerGatingBlock) ++recentCount_;
    ++sinceLastBlock_;

    // Priming path: absolute gate only, so leading silence before someone
    // actually speaks does not drag the estimate down.
    const double meanSq = sum / static_cast<double>(subBlockSamples_);
    if (lufsFromMeanSquare(meanSq) > kAbsoluteGateLufs) {
        primingSumSq_ += sum;
        ++primingCount_;
        primingCache_ = lufsFromMeanSquare(
            primingSumSq_ / static_cast<double>(primingCount_ * subBlockSamples_));
    }

    if (recentCount_ >= kSubBlocksPerGatingBlock && sinceLastBlock_ >= kSubBlocksPerHop) {
        closeGatingBlock();
        sinceLastBlock_ = 0;
    }

    subBlockSumSq_ = 0.0;
    subBlockPos_   = 0;
}

void LoudnessMeter::closeGatingBlock() {
    double total = 0.0;
    for (double s : recent_) total += s;

    blocks_.push_back(total /
                      static_cast<double>(kSubBlocksPerGatingBlock * subBlockSamples_));
    // Bounded history keeps a permanently-open stream from growing without
    // limit. At 30 s it is far longer than any ATC transmission, so in practice
    // this is still "integrated over the whole transmission".
    while (blocks_.size() > maxBlocks_) blocks_.pop_front();

    // Absolute gate.
    double sumAbs = 0.0;
    std::size_t nAbs = 0;
    for (double ms : blocks_) {
        if (lufsFromMeanSquare(ms) > kAbsoluteGateLufs) { sumAbs += ms; ++nAbs; }
    }
    if (nAbs == 0) { integratedCache_ = kNoSignalLufs; return; }

    // Relative gate, 10 LU below the absolute-gated mean.
    const double relativeGate =
        lufsFromMeanSquare(sumAbs / static_cast<double>(nAbs)) + kRelativeGateLu;

    double sumRel = 0.0;
    std::size_t nRel = 0;
    for (double ms : blocks_) {
        const double l = lufsFromMeanSquare(ms);
        if (l > kAbsoluteGateLufs && l > relativeGate) { sumRel += ms; ++nRel; }
    }

    integratedCache_ = nRel > 0 ? lufsFromMeanSquare(sumRel / static_cast<double>(nRel))
                                : kNoSignalLufs;
}

// ---------------------------------------------------------------------------
// TruePeakDetector
// ---------------------------------------------------------------------------

const double* TruePeakDetector::coefficients() {
    static const std::vector<double> kCoeffs = [] {
        std::vector<double> c(kPhases * kTaps);
        // Phase p reconstructs the signal at fractional offset p/4 between two
        // samples. Phase 0 lands exactly on tap kLatency, so it is a plain
        // delta and passes the original samples through untouched.
        for (std::size_t p = 0; p < kPhases; ++p) {
            double sum = 0.0;
            for (std::size_t k = 0; k < kTaps; ++k) {
                const double t = static_cast<double>(k) - static_cast<double>(kCenterTap)
                               + static_cast<double>(p) / static_cast<double>(kPhases);
                const double sinc = (std::fabs(t) < 1e-9)
                                        ? 1.0
                                        : std::sin(kPi * t) / (kPi * t);
                const double win = 0.5 - 0.5 * std::cos(2.0 * kPi *
                                   (static_cast<double>(k) + 0.5) / static_cast<double>(kTaps));
                c[p * kTaps + k] = sinc * win;
                sum += c[p * kTaps + k];
            }
            // Unity DC gain, so the interpolator neither adds nor removes level.
            if (std::fabs(sum) > 1e-12) {
                for (std::size_t k = 0; k < kTaps; ++k) c[p * kTaps + k] /= sum;
            }
        }
        return c;
    }();
    return kCoeffs.data();
}

TruePeakDetector::TruePeakDetector() { reset(); }

void TruePeakDetector::reset() {
    for (std::size_t i = 0; i < kTaps; ++i) history_[i] = 0.0f;
    pos_ = 0;
}

double TruePeakDetector::process(float x) {
    history_[pos_] = x;
    pos_ = (pos_ + 1) % kTaps;

    const double* c = coefficients();
    double peak = 0.0;
    for (std::size_t p = 0; p < kPhases; ++p) {
        double acc = 0.0;
        for (std::size_t k = 0; k < kTaps; ++k) {
            // history_[pos_] is the oldest sample, so walking forward from it
            // matches tap 0 to the oldest tap.
            acc += c[p * kTaps + k] * history_[(pos_ + k) % kTaps];
        }
        peak = std::max(peak, std::fabs(acc));
    }
    return peak;
}

// ---------------------------------------------------------------------------
// Offline helpers
// ---------------------------------------------------------------------------

double measureTruePeakDb(const float* samples, std::size_t count) {
    TruePeakDetector tp;
    double peak = 0.0;
    for (std::size_t i = 0; i < count; ++i) peak = std::max(peak, tp.process(samples[i]));
    // Flush the detector's own latency so the last few samples are included.
    for (std::size_t i = 0; i < TruePeakDetector::kTaps; ++i) {
        peak = std::max(peak, tp.process(0.0f));
    }
    return linearToDb(peak);
}

double measureIntegratedLufs(const float* samples, std::size_t count, double sampleRate) {
    LoudnessMeter meter(sampleRate, 1e9);   // no history cap for an offline pass
    meter.process(samples, count);
    return meter.bestEstimateLufs();
}

}} // namespace afv_native::audio
