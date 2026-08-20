/* audio/LoudnessNormalizer.h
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

#include <cstddef>
#include <deque>
#include <vector>

#include "afv-native/audio/Loudness.h"

namespace afv_native { namespace audio {

// ---------------------------------------------------------------------------
// Tuning. Every value is a plain number so it can be moved into afv-native's
// own config without dragging this header along.
// ---------------------------------------------------------------------------
struct NormalizerConfig {
    // Programme loudness every transmission is steered towards.
    double targetLufs = -20.0;

    // Output ceiling enforced by the limiter, in dBTP.
    double truePeakCeilingDb = -1.5;

    // Bounds on the correction. +60 dB is what the -54 dBFS demo file needs;
    // for live use pull maxGainDb down to ~30 so a quiet station with a noisy
    // mic does not get its noise floor hauled up to speech level.
    double maxGainDb =  60.0;
    double minGainDb = -30.0;

    // How fast the gain may move once audio is flowing. Just after priming the
    // estimate rests on ~145 ms and is still improving quickly, so the gain is
    // allowed to chase it; by slewSettleSeconds the gated integration has real
    // data behind it and the rate drops to something inaudibly gentle.
    double initialGainSlewDbPerSec = 24.0;
    double gainSlewDbPerSec        =  3.0;
    double slewSettleSeconds       =  0.6;

    // Hard latency budget, split between loudness lookahead and the limiter.
    double totalLatencyMs     = 150.0;
    double limiterLookaheadMs =   5.0;
    double limiterReleaseMs   = 100.0;

    // How far back the gated integration remembers. Longer than any real
    // transmission, short enough to bound memory on a stream left open.
    double historySeconds = 30.0;

    // Minimum number of voiced 10 ms sub-blocks inside the lookahead before the
    // priming estimate is trusted. Below this the transmission opened on
    // silence or a breath, so a remembered gain is the better starting point.
    std::size_t minVoicedSubBlocksToCommit = 5;
};

// ---------------------------------------------------------------------------
// Streaming loudness normalizer.
//
// Mono, sample-rate agnostic, no allocation after construction. Feed it the
// decoded frames of one incoming stream and it returns the same frames delayed
// by latencySamples(), scaled so the transmission lands on targetLufs, with a
// true-peak limiter guarding the output.
//
// The lookahead is what makes the first syllable correct: the meter runs on the
// undelayed input, so by the time sample 0 reaches the output the measurement
// has already seen 145 ms of the transmission.
//
// Intended use in afv-native: one instance per incoming station stream, kept
// alive across that station's transmissions. startTransmission(true) then reuses
// the gain that station converged on last time, so even the priming window
// starts from a sensible place.
//
// One caveat inherited from the standard: BS.1770's -70 LUFS gate is absolute,
// so two copies of the same audio at very different levels only normalise to
// exactly the same result while both stay clear of it. Measured on the demo
// files, output is bit-identical in level from -12 dB up, and drifts 0.36 dB
// for a source sitting at -63 LUFS -- about a third of the ~1 dB that is
// audible. Opus-decoded AFV audio never lands anywhere near that gate.
// ---------------------------------------------------------------------------
class LoudnessNormalizer {
public:
    explicit LoudnessNormalizer(double sampleRate,
                                const NormalizerConfig& cfg = NormalizerConfig{});

    // Call when the mic is keyed. keepPreviousGain carries this instance's
    // converged gain into the new transmission as the starting point.
    void startTransmission(bool keepPreviousGain = true);

    // in and out may alias. out is in delayed by latencySamples().
    void process(const float* in, float* out, std::size_t count);

    // Push silence through to drain the delay line at end of transmission.
    // Feeding latencySamples() samples recovers the whole tail.
    void flush(float* out, std::size_t count);

    std::size_t latencySamples() const { return delaySamples_ + limiterLatency_; }
    double      latencyMs()      const { return latencySamples() * 1000.0 / sampleRate_; }

    double currentGainDb()   const { return gainDb_; }
    double measuredLufs()    const { return meter_.bestEstimateLufs(); }
    double gainReductionDb() const { return limiterGrDb_; }
    bool   isPrimed()        const { return primed_; }

    const NormalizerConfig& config() const { return cfg_; }

private:
    double targetGainDb() const;
    double slewLimitDb() const;
    float  limit(float x);

    // Sliding-window minimum over the limiter lookahead, so the required gain
    // reduction for the loudest peak still ahead of us is available in O(1).
    class SlidingMin {
    public:
        explicit SlidingMin(std::size_t window) : window_(window) {}
        void reset() { dq_.clear(); idx_ = 0; }
        void push(double v) {
            while (!dq_.empty() && dq_.back().value >= v) dq_.pop_back();
            dq_.push_back({v, idx_});
            while (dq_.front().index + window_ <= idx_) dq_.pop_front();
            ++idx_;
        }
        double min() const { return dq_.empty() ? 0.0 : dq_.front().value; }
    private:
        struct Entry { double value; unsigned long long index; };
        std::deque<Entry>  dq_;
        unsigned long long idx_ = 0;
        std::size_t        window_;
    };

    double           sampleRate_;
    NormalizerConfig cfg_;
    LoudnessMeter    meter_;

    std::vector<float> delay_;          // loudness lookahead
    std::size_t        delaySamples_;
    std::size_t        delayPos_    = 0;
    unsigned long long pushed_      = 0;

    TruePeakDetector   truePeak_;
    SlidingMin         limiterWindow_;
    std::vector<float> limiterDelay_;
    std::size_t        limiterLatency_;
    std::size_t        limiterPos_  = 0;
    double             limiterCeilingLin_;
    double             limiterGrDb_ = 0.0;
    double             limiterAttack_;
    double             limiterRelease_;

    double             gainDb_        = 0.0;
    unsigned long long samplesPrimed_ = 0;   // samples since the gain was committed
    bool               primed_        = false;
    bool               haveMemory_    = false;
};

}} // namespace afv_native::audio
