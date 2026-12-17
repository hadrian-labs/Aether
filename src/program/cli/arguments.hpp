#pragma once

#include <optional>
#include <string>

namespace aether::program { struct CommonOptions; }
namespace aether::model { class ModelAdapter; }

namespace aether::program::cli {

// An exit code for help or an invalid argument; otherwise startup can continue.
std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter);

}  // namespace aether::program::cli
