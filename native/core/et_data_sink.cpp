#include "et_data_sink.h"

#ifdef ET_HAVE_DEVTOOLS

#include <array>
#include <limits>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace measly::et {

namespace {

bool isPowerOfTwo(size_t v) { return v != 0 && (v & (v - 1)) == 0; }

std::FILE* openBinaryWrite(const std::string& path) {
#ifdef _WIN32
  int wideLen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
  if (wideLen <= 0) {
    return nullptr;
  }
  std::wstring widePath(static_cast<size_t>(wideLen), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, widePath.data(), wideLen);
  std::FILE* fp = nullptr;
  if (_wfopen_s(&fp, widePath.c_str(), L"wb") != 0) {
    return nullptr;
  }
  return fp;
#else
  return std::fopen(path.c_str(), "wb");
#endif
}

}  // namespace

BoundedFileDataSink::BoundedFileDataSink(std::FILE* fp, size_t maxBytes, size_t alignment)
    : fp_(fp), maxBytes_(maxBytes), alignment_(alignment) {}

BoundedFileDataSink::~BoundedFileDataSink() { close(); }

std::unique_ptr<BoundedFileDataSink> BoundedFileDataSink::open(
    const std::string& path, size_t maxBytes, size_t alignment) {
  if (path.empty()) {
    throw std::invalid_argument("BoundedFileDataSink: file path must not be empty");
  }
  if (!isPowerOfTwo(alignment)) {
    throw std::invalid_argument("BoundedFileDataSink: alignment must be a power of two");
  }
  std::FILE* fp = openBinaryWrite(path);
  if (fp == nullptr) {
    throw std::runtime_error("BoundedFileDataSink: failed to open debug file for writing: " + path);
  }
  return std::unique_ptr<BoundedFileDataSink>(new BoundedFileDataSink(fp, maxBytes, alignment));
}

executorch::runtime::Result<size_t> BoundedFileDataSink::write(const void* ptr, size_t length) {
  if (fp_ == nullptr) {
    return executorch::runtime::Error::InvalidState;
  }
  if (ptr == nullptr && length > 0) {
    return executorch::runtime::Error::InvalidArgument;
  }

  // Align the write start offset to alignment_, matching BufferDataSink's layout so debug_data
  // offsets stored in ETDump match what ExecuTorch's Inspector expects.
  const size_t rem = usedBytes_ & (alignment_ - 1);
  const size_t pad = (rem == 0) ? 0 : (alignment_ - rem);

  if (pad > std::numeric_limits<size_t>::max() - usedBytes_) {
    return executorch::runtime::Error::MemoryAllocationFailed;
  }
  const size_t alignedOffset = usedBytes_ + pad;
  if (length > std::numeric_limits<size_t>::max() - alignedOffset) {
    return executorch::runtime::Error::MemoryAllocationFailed;
  }
  const size_t nextUsed = alignedOffset + length;

  if (maxBytes_ > 0 && nextUsed > maxBytes_) {
    return executorch::runtime::Error::MemoryAllocationFailed;
  }

  if (pad > 0) {
    static constexpr std::array<uint8_t, 64> kZeros{};
    size_t left = pad;
    while (left > 0) {
      const size_t chunk = (left < kZeros.size()) ? left : kZeros.size();
      if (std::fwrite(kZeros.data(), 1, chunk, fp_) != chunk) {
        return executorch::runtime::Error::AccessFailed;
      }
      left -= chunk;
    }
  }

  if (length > 0) {
    if (std::fwrite(ptr, 1, length, fp_) != length) {
      return executorch::runtime::Error::AccessFailed;
    }
  }

  usedBytes_ = nextUsed;
  return alignedOffset;
}

size_t BoundedFileDataSink::get_used_bytes() const { return usedBytes_; }

void BoundedFileDataSink::flush() {
  if (fp_ != nullptr) {
    std::fflush(fp_);
  }
}

void BoundedFileDataSink::close() {
  if (fp_ != nullptr) {
    std::fclose(fp_);
    fp_ = nullptr;
  }
}

DelegateOutputFilter::DelegateOutputFilter(
    const std::vector<std::string>& names,
    const std::vector<int32_t>& ids)
    : names_(names.begin(), names.end()), ids_(ids.begin(), ids.end()) {}

executorch::runtime::Result<bool> DelegateOutputFilter::filter(
    const char* name,
    executorch::runtime::DelegateDebugIntId delegate_debug_index) {
  if (name != nullptr) {
    return names_.count(name) > 0;
  }
  return ids_.count(delegate_debug_index) > 0;
}

}  // namespace measly::et

#endif  // ET_HAVE_DEVTOOLS
