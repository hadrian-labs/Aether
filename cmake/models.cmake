# The models a build contains. Adding a model is one word in AETHER_BUILTIN_MODELS plus its own library under
# src/models/<arch> (named model_<arch>, in the namespace aether::models::<arch>, with make_adapter()), gated by
# `if(AETHER_MODEL_<ARCH>)`. A model left out is not compiled, not linked and not registered.

# Every model that ships: the architecture ids, as `general.architecture` names them.
set(AETHER_BUILTIN_MODELS qwen4exp deepseek41 qwen35 qwen35moe hy4flash inkling2 ernie55 gemma4 glm5next)

# AETHER_MODELS: defaults to "qwen4exp;deepseek41" when unset.
set(AETHER_MODELS "" CACHE STRING
    "Models to build: all, or a semicolon list from: ${AETHER_BUILTIN_MODELS} (default: qwen4exp;deepseek41)")
string(REPLACE ";" ", " _aether_valid "${AETHER_BUILTIN_MODELS}")
if(NOT AETHER_MODELS)
  set(AETHER_MODELS "qwen4exp;deepseek41")
endif()
# The resolved list, as a normal variable over the cache entry for the rest of the configure.
if(AETHER_MODELS STREQUAL "all")
  set(AETHER_MODELS ${AETHER_BUILTIN_MODELS})
endif()

list(REMOVE_DUPLICATES AETHER_MODELS)
foreach(_m IN LISTS AETHER_MODELS)
  if(NOT _m IN_LIST AETHER_BUILTIN_MODELS)
    message(FATAL_ERROR "AETHER_MODELS names '${_m}', which is not a supported model. Valid: all, ${_aether_valid}")
  endif()
endforeach()

foreach(_m IN LISTS AETHER_BUILTIN_MODELS)
  string(TOUPPER ${_m} _up)
  if(_m IN_LIST AETHER_MODELS)
    set(AETHER_MODEL_${_up} ON)
  else()
    set(AETHER_MODEL_${_up} OFF)
  endif()
endforeach()
message(STATUS "aether: models ${AETHER_MODELS}")

# The registration list the composition root (src/models/builtin.cpp) expands, one entry per built model.
set(_aether_registrations "")
foreach(_m IN LISTS AETHER_MODELS)
  string(APPEND _aether_registrations "AETHER_BUILT_MODEL(${_m})\n")
endforeach()
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/builtin_models.inc CONTENT "${_aether_registrations}" @ONLY)

# The registry names the models in its error for a pack whose model this build left out.
string(REPLACE ";" "," _aether_known "${AETHER_BUILTIN_MODELS}")
string(REPLACE ";" "," _aether_built "${AETHER_MODELS}")
