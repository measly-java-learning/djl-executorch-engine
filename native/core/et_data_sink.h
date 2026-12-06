#ifndef MEASLY_ET_DATA_SINK_H
#define MEASLY_ET_DATA_SINK_H

#ifdef ET_HAVE_DEVTOOLS

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include <executorch/devtools/etdump/data_sinks/data_sink_base.h>
#include <executorch/runtime/core/event_tracer.h>
#include <executorch/runtime/core/result.h>

namespace measly::et {

// Portable DataSinkBase that streams ETDump debug blobs (intermediate / program outputs) to a file
// with 64-byte alignment (matching BufferDataSink) and an optional maximum byte cap.
//
// Exists here because executorch-runtime-dist v1.6.0-1 links file_data_sink.cpp.o into libetdump.a
// without installing file_data_sink.h, while data_sink_base.h IS installed. Implementing our own
// subclass also adds max-bytes enforcement and UTF-8 path handling on Windows (_wfopen).
class BoundedFileDataSink final : public executorch::etdump::DataSinkBase {
 public:
  // Opens `path` for binary writing (truncating any existing file). Throws std::runtime_error if
  // the file cannot be opened or if alignment is not a non-zero power of two.
  // maxBytes == 0 means uncapped.
  static std::unique_ptr<BoundedFileDataSink> open(
      const std::string& path, size_t maxBytes = 0, size_t alignment = 64);

  ~BoundedFileDataSink() override;
  BoundedFileDataSink(const BoundedFileDataSink&) = delete;
  BoundedFileDataSink& operator=(const BoundedFileDataSink&) = delete;

  executorch::runtime::Result<size_t> write(const void* ptr, size_t length) override;
  size_t get_used_bytes() const override;

  // Flushes buffered stdio output to the OS so offline readers observe complete debug blobs
  // immediately after EtRuntime::etDump() returns.
  void flush();

  // Closes the file handle early (idempotent).
  void close();

 private:
  BoundedFileDataSink(std::FILE* fp, size_t maxBytes, size_t alignment);

  std::FILE* fp_ = nullptr;
  size_t usedBytes_ = 0;
  size_t maxBytes_ = 0;
  size_t alignment_ = 64;
};

// EventTracerFilterBase allowlist for delegation intermediate outputs, matching either string names
// or integer delegate debug IDs.
class DelegateOutputFilter final : public executorch::runtime::EventTracerFilterBase {
 public:
  DelegateOutputFilter(
      const std::vector<std::string>& names,
      const std::vector<int32_t>& ids);

  executorch::runtime::Result<bool> filter(
      const char* name,
      executorch::runtime::DelegateDebugIntId delegate_debug_index) override;

 private:
  std::unordered_set<std::string> names_;
  std::unordered_set<int32_t> ids_;
};

}  // namespace measly::et

#endif  // ET_HAVE_DEVTOOLS
#endif  // MEASLY_ET_DATA_SINK_H
