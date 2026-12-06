# Post-link guard: prove quantized_ops_lib's kernels survived the final .so/.dylib link.
#
# Mirrors assert_optimized_ops_registered.cmake: quantized_ops_lib's static-initializer TU shares
# the generated filename RegisterCodegenUnboxedKernelsEverything.cpp with optimized/portable ops,
# so we assert presence via the quantized kernel functions themselves (quantize_per_tensor_out,
# dequantize_per_tensor_out, quantized_embedding_xbit_out, etc.) in the linked shared library.
#
# Invoked via: cmake -DSO=<lib> -DNM=<nm> -P assert_quantized_ops_registered.cmake

if(NOT SO OR NOT EXISTS "${SO}")
  message(FATAL_ERROR "assert_quantized_ops_registered: SO not found: '${SO}'")
endif()
if(NOT NM)
  set(NM "nm")
endif()

execute_process(
  COMMAND "${NM}" "-C" "${SO}"
  OUTPUT_VARIABLE _syms
  RESULT_VARIABLE _rc
  ERROR_VARIABLE _err)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "assert_quantized_ops_registered: '${NM} -C ${SO}' failed (rc=${_rc}): ${_err}")
endif()

string(REGEX MATCHALL
  "[^\n]* [Tt] [^\n]*::(quantize_per_tensor|dequantize_per_tensor|quantize_per_channel|dequantize_per_channel|quantize_per_token|dequantize_per_token|quantized_embedding_xbit|quantized_add)_out\\("
  _quant_text "${_syms}")
list(LENGTH _quant_text _quant_count)
if(_quant_count LESS 5)
  message(FATAL_ERROR
    "quantized_ops_lib's kernels look absent from ${SO}: only ${_quant_count} defined quantized "
    "kernel text symbols (expected >= 5). Either quantized_ops_lib was dropped from "
    "target_link_libraries(et_runtime ...) in native/CMakeLists.txt, or ExecuTorchTargets.cmake "
    "stopped self-whole-archiving quantized_ops_lib.")
endif()

message(STATUS "quantized ops post-link assertion OK: ${_quant_count} quantized kernel text symbols")
