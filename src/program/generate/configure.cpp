#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "aether/log.hpp"
#include "aether/model/adapter.hpp"
#include "aether/models/builtin.hpp"
#include "aether/program/gpu_select.hpp"
#include "aether/program/options.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace aether::program::generate {

namespace cli = aether::program::cli;

int run(int argc, char** argv) {
    aether::models::register_builtin_models();
    std::unique_ptr<aether::program::CommonOptions> options;
    const aether::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    aether::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<aether::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- where every loader reads from: the sections of the .aether file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        aether::log::error("aether generate", "--model FILE.aether is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
