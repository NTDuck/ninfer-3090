// The cuBLAS prefill width gate (ninfer/ops/linear.h: kCublasPrefillMinTokens = 129) clamps each
// speculative backend's draft window by lane count at startup, so a decode or verify round never
// reaches it: MTP verifies (K+1) x C columns, the masked backends K x C. This test pins the
// resulting boundaries through validate_target_options, reached from the Engine constructor:
// MTP K=8 is legal at C=8 but refused at C=16; K=3 is the widest at C=32, 4 is refused; DFlash2
// K=7 is legal at C=16, K=4 at C=32, 5 refused; C=64 starts, 65 is refused.
//
// NINFER_TEST_ARTIFACT names the Qwen3.8-27B or Qwen3.6-35B-A3B artifact; the DFlash2 cases are
// skipped when the artifact's draft does not carry the DFlash2 geometry.
#include "guarded_main.h"
#include "ninfer/engine.h"

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

ninfer::EngineOptions engine_options(const char* artifact, std::uint32_t lanes,
                                     ninfer::SpeculativeBackend backend, std::uint32_t drafts) {
    ninfer::EngineOptions options;
    options.artifact_path                  = artifact;
    options.max_context                    = 1024;
    // The curve's upper bound (C x one context's pages): the smallest pool these lanes admit.
    options.kv_capacity                    = ninfer::KvCapacityPolicy::explicit_capacity(
        1024 * lanes);
    options.prefill_chunk                  = 1024;
    options.max_concurrency                = lanes;
    options.max_pending_requests           = 1;
    options.kv_cache                       = ninfer::KvCacheStorage::RotatedLloyd4KeyInt4Value;
    if (backend == ninfer::SpeculativeBackend::DFlash2) { options.gdn_state_fp16 = true; }
    options.speculative.backend            = backend;
    options.speculative.draft_tokens       = drafts;
    options.speculative.proposal_head      = ninfer::ProposalHead::Full;
    options.use_cuda_graph                 = false;
    options.context_cache.device_state_slots  = 0;
    options.context_cache.host_capacity_bytes = 0;
    return options;
}

struct Outcome {
    bool started    = false;
    std::string why;
};

Outcome attempt(const char* artifact, std::uint32_t lanes, ninfer::SpeculativeBackend backend,
                std::uint32_t drafts) {
    try {
        (void)ninfer::Engine(engine_options(artifact, lanes, backend, drafts));
        return {true, {}};
    } catch (const std::exception& error) {
        return {false, error.what()};
    }
}

int run_test() {
    const char* artifact = std::getenv("NINFER_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "skip: NINFER_TEST_ARTIFACT is not set\n";
        return 77;
    }
    const auto mtp     = ninfer::SpeculativeBackend::Mtp;
    const auto dflash2 = ninfer::SpeculativeBackend::DFlash2;
    int failures       = 0;
    const auto expect  = [&](bool condition, const char* message) {
        if (!condition) {
            std::cerr << message << '\n';
            ++failures;
        }
    };

    // A draft-less artifact (no MTP head, no draft component) cannot exercise the per-backend
    // window clamps: probe each backend with a permissive case and skip its section when the
    // artifact cannot carry it, so a smaller conversion does not fail the lane-count contract.
    const auto unsupported = [](const Outcome& outcome) {
        if (outcome.started) { return false; }
        const std::string_view message = outcome.why;
        return message.find("not supported by this target") != std::string_view::npos ||
               message.find("disabled speculative decoding requires") != std::string_view::npos ||
               message.find("missing component") != std::string_view::npos;
    };

    const Outcome mtp_probe = attempt(artifact, 1, mtp, 1);
    std::cerr << "mtp_probe: started=" << mtp_probe.started << " why='" << mtp_probe.why
              << "'\n";
    if (unsupported(mtp_probe)) {
        std::cout << "skip: the artifact has no MTP proposal head\n";
    } else {
        expect(mtp_probe.started, "MTP K=1 at 1 lane was refused");
        expect(attempt(artifact, 8, mtp, 8).started, "MTP K=8 at 8 lanes was refused");
        const Outcome mtp_narrowed = attempt(artifact, 16, mtp, 8);
        expect(!mtp_narrowed.started &&
                   std::string_view(mtp_narrowed.why).find(
                       "MTP draft window must be in [1,7] at 16") != std::string_view::npos,
               mtp_narrowed.started ? "MTP K=8 at 16 lanes was not refused"
                                    : "MTP K=8 at 16 lanes was refused with the wrong window");
        const Outcome mtp_32_wide = attempt(artifact, 32, mtp, 4);
        expect(!mtp_32_wide.started &&
                   std::string_view(mtp_32_wide.why).find(
                       "MTP draft window must be in [1,3] at 32") != std::string_view::npos,
               mtp_32_wide.started ? "MTP K=4 at 32 lanes was not refused"
                                   : "MTP K=4 at 32 lanes was refused with the wrong window");
        const Outcome lanes_32 = attempt(artifact, 32, mtp, 3);
        expect(lanes_32.started, "MTP K=3 at 32 lanes was refused; max_concurrency=32 did not start");
    }
    // The lane-count contract needs an artifact this Engine can bind at all; a conversion whose
    // geometry the runtime does not support cannot exercise it on this machine.
    const Outcome lanes_1 = attempt(artifact, 1, ninfer::SpeculativeBackend::None, 0);
    std::cerr << "lanes_1: started=" << lanes_1.started << " why='" << lanes_1.why << "'\n";
    if (!lanes_1.started &&
        lanes_1.why.find("unsupported logical projection geometry") != std::string_view::npos) {
        std::cout << "skip: the artifact's geometry is not supported by this runtime\n";
    } else {
        const Outcome lanes_64 = attempt(artifact, 64, ninfer::SpeculativeBackend::None, 0);
        std::cerr << "lanes_64: started=" << lanes_64.started << " why='" << lanes_64.why
                  << "'\n";
        expect(lanes_64.started, "max_concurrency=64 did not start");
    }
    const Outcome lanes_65 = attempt(artifact, 65, ninfer::SpeculativeBackend::None, 0);
    expect(!lanes_65.started &&
               std::string_view(lanes_65.why).find("max_concurrency must be in [1,64]") !=
                   std::string_view::npos,
           lanes_65.started ? "max_concurrency=65 was not refused"
                            : "max_concurrency=65 was refused with the wrong range");

    const Outcome dflash_probe = attempt(artifact, 1, dflash2, 7);
    std::cerr << "dflash_probe: started=" << dflash_probe.started << " why='" << dflash_probe.why
              << "'\n";
    const bool dflash2_supported =
        dflash_probe.started ||
        (std::string_view(dflash_probe.why).find("not supported by this target") ==
             std::string_view::npos &&
         std::string_view(dflash_probe.why).find("missing component") == std::string_view::npos);
    if (!dflash2_supported) {
        std::cout << "skip: the artifact's draft has no DFlash2 geometry\n";
    } else {
        expect(dflash_probe.started, "DFlash2 K=7 at 1 lane was refused");
        expect(attempt(artifact, 16, dflash2, 7).started, "DFlash2 K=7 at 16 lanes was refused");
        expect(attempt(artifact, 32, dflash2, 4).started, "DFlash2 K=4 at 32 lanes was refused");
        const Outcome dflash_32 = attempt(artifact, 32, dflash2, 5);
        expect(!dflash_32.started &&
                   std::string_view(dflash_32.why).find("masked draft window must be in [1,4] at 32") !=
                       std::string_view::npos,
               dflash_32.started ? "DFlash2 K=5 at 32 lanes was not refused"
                                 : "DFlash2 K=5 at 32 lanes was refused with the wrong window");
    }
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}

} // namespace

NINFER_GUARDED_TEST_MAIN(run_test)
