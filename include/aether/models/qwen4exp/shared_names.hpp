// include/aether/models/qwen4exp/shared_names.hpp - this model's namespaces see the shared server's and tools' names.
#pragma once

namespace aether::program {
namespace cli {}
namespace serve {}
namespace tokenizer {}
}  // namespace aether::program

namespace aether::models::qwen4exp {
using namespace aether::program;
namespace cli { using namespace aether::program::cli; }
namespace serve { using namespace aether::program::serve; }
namespace tokenizer { using namespace aether::program::tokenizer; }
}  // namespace aether::models::qwen4exp
