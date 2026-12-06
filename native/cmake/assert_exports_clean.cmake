# Post-link guard: prove only JNI entry points are dynamically exported from libexecutorch_djl.
#
# Prevents static ExecuTorch / XNNPACK / Eigen / c10 / cpuinfo / absl symbols from leaking into
# the shared library's dynamic export table, shrinking dynsym/strtab, speeding up dlopen, and
# avoiding symbol-interposition collisions when LibTorch (DJL PyTorch engine) runs in the same JVM.
#
# Invoked via: cmake -DSO=<lib> -DNM=<nm> -P assert_exports_clean.cmake

if(NOT SO OR NOT EXISTS "${SO}")
  message(FATAL_ERROR "assert_exports_clean: SO not found: '${SO}'")
endif()
if(NOT NM)
  set(NM "nm")
endif()

if(SO MATCHES "\\.dylib$")
  set(_nm_args -gU)
else()
  set(_nm_args -D --defined-only)
endif()

execute_process(
  COMMAND "${NM}" ${_nm_args} "${SO}"
  OUTPUT_VARIABLE _out
  RESULT_VARIABLE _rc
  ERROR_VARIABLE _err)
if(NOT _rc EQUAL 0)
  message(FATAL_ERROR "assert_exports_clean: '${NM} ${_nm_args} ${SO}' failed (rc=${_rc}): ${_err}")
endif()

string(REPLACE "\n" ";" _lines "${_out}")
set(_has_onload FALSE)
set(_jni_count 0)
set(_leaked "")

foreach(_line IN LISTS _lines)
  string(STRIP "${_line}" _trimmed)
  if(_trimmed STREQUAL "")
    continue()
  endif()
  # nm output format: "<addr> <type> <name>" (or "<addr> <type> <name>@@VER" on versioned ELF)
  string(REGEX MATCH "[^ ]+$" _sym "${_trimmed}")
  string(REGEX REPLACE "@@.*$" "" _sym "${_sym}")
  if(_sym MATCHES "^_?JNI_OnLoad$")
    set(_has_onload TRUE)
  elseif(_sym MATCHES "^_?Java_org_measly_executorch_")
    math(EXPR _jni_count "${_jni_count} + 1")
  elseif(_sym MATCHES "^(_init|_fini|__bss_start|_edata|_end)$")
    # Standard GNU ld ELF section markers; harmless if emitted.
  else()
    list(APPEND _leaked "${_sym}")
  endif()
endforeach()

if(NOT _has_onload)
  message(FATAL_ERROR "assert_exports_clean: JNI_OnLoad is missing from ${SO} dynamic exports")
endif()
if(_jni_count LESS 15)
  message(FATAL_ERROR
    "assert_exports_clean: only ${_jni_count} Java_org_measly_executorch_* exports in ${SO} (expected >= 15)")
endif()
list(LENGTH _leaked _leaked_count)
if(_leaked_count GREATER 0)
  list(SUBLIST _leaked 0 10 _sample)
  string(JOIN ", " _sample_str ${_sample})
  message(FATAL_ERROR
    "assert_exports_clean: ${_leaked_count} non-JNI symbols leaked into ${SO} dynamic exports "
    "(first entries: ${_sample_str}). Check visibility/export-list flags in native/CMakeLists.txt.")
endif()

message(STATUS "export hygiene post-link assertion OK: JNI_OnLoad + ${_jni_count} JNI exports, 0 leaked symbols")
