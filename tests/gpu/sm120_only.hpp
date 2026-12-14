// For GPU test cases that run the binary's sm_120a code (FP8, FP4 and MX instructions, the TMA product kernels of
// fp8_gemm.cu): on another GPU (the A100's sm_80) those kernels trap, so such a case is skipped there
// (test::skip_test_case). The rule: gpu::device_has_sm120_instructions (src/gpu/device.hpp).
#pragma once

#include "gpu/device.hpp"
#include "tests/harness/test_harness.hpp"

#include <format>

namespace test {

// Whether GPU 0 runs the sm_120a code.
inline bool gpu_has_sm120_instructions() { return spc::gpu::device_index_has_sm120_instructions(0); }

// Skips the current test case unless GPU 0 runs the sm_120a code; what: what the case needs, for the note.
inline void skip_without_sm120_instructions(const char *what) {
    if (gpu_has_sm120_instructions()) return;
    skip_test_case(std::format("{} needs the sm_120a code (compute capability 12.0); this GPU runs the bf16 path only",
                               what));
}

}  // namespace test
