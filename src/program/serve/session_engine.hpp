// src/program/serve/session_engine.hpp - serving a model that offers only a ModelSession.
#pragma once

#include "request.hpp"
#include "aether/model/adapter.hpp"

namespace aether::program::serve {

/// Serves until QUIT or stdin closes; returns the process exit code.
int run_session(CommonOptions& o, aether::core::ModelFile& file, const aether::model::ModelAdapter& adapter,
                aether::model::Started& started);

}  // namespace aether::program::serve
