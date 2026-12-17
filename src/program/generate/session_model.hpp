#pragma once

#include "aether/model/adapter.hpp"
#include "aether/program/options.hpp"

namespace aether::program::generate {

/// A model served through its sessions, to its exit code.
int run_session_model(aether::program::CommonOptions& o, const aether::model::ModelAdapter& adapter);

}  // namespace aether::program::generate
