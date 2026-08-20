/* audio/LoudnessNormalizer.cpp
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
#include "afv-native/audio/LoudnessNormalizer.h"

#include <algorithm>
#include <cmath>

namespace afv_native { namespace audio {

namespace {

std::size_t msToSamples(double ms, double sampleRate) {
    const long n = std::lround(ms * 0.001 * sampleRate);
    return n > 0 ? static_cast<std::size_t>(n) : std::size_t{1};
}

double onePoleCoeff(double timeSamples) {
    return timeSamples > 0.5 ? 1.0 - std::exp(-1.0 / timeSamples) : 1.0;
}

} // namespace

LoudnessNormalizer::LoudnessNormalizer(double sampleRate, const NormalizerConfig& cfg)
    : sampleRate_(sampleRate),
      cfg_(cfg),
      meter_(sampleRate, cfg.historySeconds),
      limiterWindow_(msToSamples(cfg.limiterLookaheadMs, sampleRate)) {

    const double loudnessLookaheadMs =
        std::max(10.0, cfg_.totalLatencyMs - cfg_.limiterLookaheadMs);

    delaySamples_ = msToSamples(loudnessLookaheadMs, sampleRate);
    delay_.assign(delaySamples_, 0.0f);

    limiterLatency_ = msToSamples(cfg_.limiterLookaheadMs, sampleRate);
    limiterDelay_.assign(limiterLatency_, 0.0f);

    limiterCeilingLin_ = dbToLinear(cfg_.truePeakCeilingDb);
    // Attack is spread across the lookahead: the peak is still limiterLatency_
    // samples from the output when the reduction starts, so it arrives fully
    // applied without a step discontinuity.
    limiterAttack_  = onePoleCoeff(static_cast<double>(limiterLatency_) / 3.0);
    limiterRelease_ = onePoleCoeff(cfg_.limiterReleaseMs * 0.001 * sampleRate);

    startTransmission(false);
}

void LoudnessNormalizer::startTransmission(bool keepPreviousGain) {
    meter_.reset();

    std::fill(delay_.begin(), delay_.end(), 0.0f);
    delayPos_ = 0;
    pushed_   = 0;

    truePeak_.reset();
    limiterWindow_.reset();
    std::fill(limiterDelay_.begin(), limiterDelay_.end(), 0.0f);
    limiterPos_  = 0;
    limiterGrDb_ = 0.0;

    samplesPrimed_ = 0;
    primed_        = false;
    if (!keepPreviousGain || !haveMemory_) {
        gainDb_     = 0.0;
        haveMemory_ = false;
    }
}

double LoudnessNormalizer::targetGainDb() const {
    const double lufs = meter_.bestEstimateLufs();
    if (lufs <= LoudnessMeter::kNoSignalLufs) return gainDb_;   // nothing to go on; hold
    return std::clamp(cfg_.targetLufs - lufs, cfg_.minGainDb, cfg_.maxGainDb);
}

double LoudnessNormalizer::slewLimitDb() const {
    const double settle = cfg_.slewSettleSeconds;
    const double rate =
        (settle <= 0.0)
            ? cfg_.gainSlewDbPerSec
            : [&] {
                  const double t = static_cast<double>(samplesPrimed_) / sampleRate_;
                  if (t >= settle) return cfg_.gainSlewDbPerSec;
                  const double k = t / settle;
                  return cfg_.initialGainSlewDbPerSec +
                         k * (cfg_.gainSlewDbPerSec - cfg_.initialGainSlewDbPerSec);
              }();
    return rate / sampleRate_;
}

float LoudnessNormalizer::limit(float x) {
    const double peak = truePeak_.process(x);
    const double required =
        peak > limiterCeilingLin_ ? linearToDb(limiterCeilingLin_ / peak) : 0.0;

    limiterWindow_.push(required);
    const double target = limiterWindow_.min();

    limiterGrDb_ += (target - limiterGrDb_) *
                    (target < limiterGrDb_ ? limiterAttack_ : limiterRelease_);

    const float delayed = limiterDelay_[limiterPos_];
    limiterDelay_[limiterPos_] = x;
    limiterPos_ = (limiterPos_ + 1) % limiterDelay_.size();

    return static_cast<float>(delayed * dbToLinear(limiterGrDb_));
}

void LoudnessNormalizer::process(const float* in, float* out, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        const float x = in[i];

        // The meter runs ahead of the output by exactly the delay line's length.
        meter_.processSample(x);

        const float delayed = delay_[delayPos_];
        delay_[delayPos_] = x;
        delayPos_ = (delayPos_ + 1) % delay_.size();
        ++pushed_;

        if (pushed_ > delaySamples_) {
            if (!primed_) {
                // First real sample about to leave. Commit a gain now if the
                // lookahead actually contained speech; otherwise stay on the
                // remembered gain and let the slew take over.
                if (meter_.voicedSubBlocks() >= cfg_.minVoicedSubBlocksToCommit ||
                    !haveMemory_) {
                    gainDb_ = targetGainDb();
                }
                primed_     = true;
                haveMemory_ = true;
            } else {
                const double limit  = slewLimitDb();
                const double target = targetGainDb();
                gainDb_ += std::clamp(target - gainDb_, -limit, limit);
                ++samplesPrimed_;
            }
        }

        out[i] = limit(static_cast<float>(delayed * dbToLinear(gainDb_)));
    }
}

void LoudnessNormalizer::flush(float* out, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        // Silence in, but deliberately not fed to the meter: trailing zeros are
        // an artefact of draining, not part of the transmission.
        const float delayed = delay_[delayPos_];
        delay_[delayPos_] = 0.0f;
        delayPos_ = (delayPos_ + 1) % delay_.size();

        out[i] = limit(static_cast<float>(delayed * dbToLinear(gainDb_)));
    }
}

}} // namespace afv_native::audio
