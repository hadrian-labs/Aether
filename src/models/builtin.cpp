#include "aether/models/builtin.hpp"

#include "aether/model/adapter.hpp"

#include <memory>

// One AETHER_BUILT_MODEL(<arch>) line per model in AETHER_MODELS, written by cmake/models.cmake. Each model's adapter
// factory is aether::models::<arch>::make_adapter(), declared here so the model's headers stay out of this file.
namespace aether::models {
#define AETHER_BUILT_MODEL(arch) \
    namespace arch { std::unique_ptr<model::ModelAdapter> make_adapter(); }
#include "builtin_models.inc"
#undef AETHER_BUILT_MODEL

void register_builtin_models() {
    register_model_table();
#define AETHER_BUILT_MODEL(arch) \
    if (model::find_adapter(#arch) == nullptr) model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef AETHER_BUILT_MODEL
}

}  // namespace aether::models
