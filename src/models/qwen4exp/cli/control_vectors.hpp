// Load the control-vector files selected by the CLI.
#pragma once

#include "aether/models/qwen4exp/shared_names.hpp"
#include <string>

namespace aether::core {
struct ModelGeometry;
}

namespace aether::models::qwen4exp {
struct Options;
}

namespace aether::models::qwen4exp::cli {

bool load_control_vectors(const Options& o, const aether::core::ModelGeometry& g, std::string& summary,
                          std::string& error);

}  // namespace aether::models::qwen4exp::cli
