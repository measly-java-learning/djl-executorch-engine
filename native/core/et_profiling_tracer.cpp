#include "et_profiling_tracer.h"

#ifdef ET_HAVE_DEVTOOLS

#include <algorithm>
#include <limits>

#include <executorch/runtime/platform/platform.h>
#include <flatcc/flatcc_builder.h>

namespace measly::et {

namespace {

constexpr size_t kMaxActiveSpans = 256;

uint64_t ticksToNsSafe(uint64_t ticks, uint64_t num, uint64_t den) {
  if (den == 0 || num == 0 || ticks == 0) {
    return 0;
  }
  if (num == den) {
    return ticks;
  }
  const uint64_t q = ticks / den;
  const uint64_t r = ticks % den;
  if (q <= std::numeric_limits<uint64_t>::max() / num &&
      r <= std::numeric_limits<uint64_t>::max() / num) {
    const uint64_t hi = q * num;
    const uint64_t lo = (r * num) / den;
    if (lo <= std::numeric_limits<uint64_t>::max() - hi) {
      return hi + lo;
    }
  }
  return static_cast<uint64_t>(
      (static_cast<long double>(ticks) * static_cast<long double>(num)) /
      static_cast<long double>(den));
}

std::string delegateLabel(const char* name, executorch::runtime::DelegateDebugIntId id) {
  if (name != nullptr && *name != '\0') {
    return std::string(name);
  }
  return "delegate#" + std::to_string(id);
}

}  // namespace

EtProfilingTracer::EtProfilingTracer(executorch::runtime::Span<uint8_t> staticBuffer)
    : staticBuffer_(staticBuffer) {
  rebuildInner();
}

void EtProfilingTracer::rebuildInner() {
  // Destroy the previous ETDumpGen BEFORE constructing the new one: both place their
  // flatcc_builder inside staticBuffer_, so letting std::unique_ptr::operator= construct the
  // replacement before destroying the old instance lets ~ETDumpGen() clear the new builder's
  // function pointers right out of staticBuffer_.
  inner_.reset();
  inner_ = std::make_unique<executorch::etdump::ETDumpGen>(staticBuffer_);
  syncBaseStateToInner();
  if (dataSink_ != nullptr) {
    inner_->set_data_sink(dataSink_);
  }
  if (filter_ != nullptr) {
    inner_->set_delegation_intermediate_output_filter(filter_);
  }
}

void EtProfilingTracer::syncBaseStateToInner() {
  inner_->set_chain_debug_handle(chain_id_, debug_handle_);
  inner_->set_bundled_input_index(bundled_input_index_);
  inner_->set_event_tracer_debug_level(event_tracer_debug_level_);
  inner_->set_event_tracer_profiling_level(event_tracer_profiling_level_);
}

void EtProfilingTracer::setDataSink(executorch::etdump::DataSinkBase* sink) {
  dataSink_ = sink;
  if (inner_ != nullptr) {
    inner_->set_data_sink(sink);
  }
}

executorch::etdump::DataSinkBase* EtProfilingTracer::dataSink() const { return dataSink_; }

void EtProfilingTracer::create_event_block(const char* name) {
  syncBaseStateToInner();
  inner_->create_event_block(name);
}

executorch::runtime::EventTracerEntry EtProfilingTracer::start_profiling(
    const char* name,
    executorch::runtime::ChainID chain_id,
    executorch::runtime::DebugHandle debug_handle) {
  syncBaseStateToInner();
  auto entry = inner_->start_profiling(name, chain_id, debug_handle);
  if (active_.size() < kMaxActiveSpans) {
    active_.push_back(ActiveSpan{
        entry.event_id,
        (name != nullptr && *name != '\0') ? std::string(name) : std::string("<unnamed>"),
        false});
  }
  return entry;
}

void EtProfilingTracer::end_profiling(executorch::runtime::EventTracerEntry prof_entry) {
  const et_timestamp_t endTicks = executorch::runtime::pal_current_ticks();
  syncBaseStateToInner();
  inner_->end_profiling(prof_entry);

  const uint64_t delta =
      (endTicks >= prof_entry.start_time) ? static_cast<uint64_t>(endTicks - prof_entry.start_time) : 0;
  for (auto it = active_.rbegin(); it != active_.rend(); ++it) {
    if (!it->isDelegate && it->eventId == prof_entry.event_id) {
      std::string name = std::move(it->name);
      active_.erase(std::next(it).base());
      recordCompleted(name, false, delta);
      return;
    }
  }
}

executorch::runtime::EventTracerEntry EtProfilingTracer::start_profiling_delegate(
    const char* name,
    executorch::runtime::DelegateDebugIntId delegate_debug_index) {
  syncBaseStateToInner();
  auto entry = inner_->start_profiling_delegate(name, delegate_debug_index);
  if (active_.size() < kMaxActiveSpans) {
    active_.push_back(ActiveSpan{entry.event_id, delegateLabel(name, delegate_debug_index), true});
  }
  return entry;
}

void EtProfilingTracer::end_profiling_delegate(
    executorch::runtime::EventTracerEntry prof_entry,
    const void* metadata,
    size_t metadata_len) {
  const et_timestamp_t endTicks = executorch::runtime::pal_current_ticks();
  syncBaseStateToInner();
  inner_->end_profiling_delegate(prof_entry, metadata, metadata_len);

  const uint64_t delta =
      (endTicks >= prof_entry.start_time) ? static_cast<uint64_t>(endTicks - prof_entry.start_time) : 0;
  for (auto it = active_.rbegin(); it != active_.rend(); ++it) {
    if (it->isDelegate && it->eventId == prof_entry.event_id) {
      std::string name = std::move(it->name);
      active_.erase(std::next(it).base());
      recordCompleted(name, true, delta);
      return;
    }
  }
}

void EtProfilingTracer::log_profiling_delegate(
    const char* name,
    executorch::runtime::DelegateDebugIntId delegate_debug_index,
    et_timestamp_t start_time,
    et_timestamp_t end_time,
    const void* metadata,
    size_t metadata_len) {
  syncBaseStateToInner();
  inner_->log_profiling_delegate(
      name, delegate_debug_index, start_time, end_time, metadata, metadata_len);
  const uint64_t delta =
      (end_time >= start_time) ? static_cast<uint64_t>(end_time - start_time) : 0;
  recordCompleted(delegateLabel(name, delegate_debug_index), true, delta);
}

void EtProfilingTracer::track_allocation(
    executorch::runtime::AllocatorID id, size_t size) {
  syncBaseStateToInner();
  inner_->track_allocation(id, size);
}

executorch::runtime::AllocatorID EtProfilingTracer::track_allocator(const char* name) {
  syncBaseStateToInner();
  return inner_->track_allocator(name);
}

executorch::runtime::Result<bool> EtProfilingTracer::log_evalue(
    const executorch::runtime::EValue& evalue,
    executorch::runtime::LoggedEValueType evalue_type) {
  syncBaseStateToInner();
  return inner_->log_evalue(evalue, evalue_type);
}

executorch::runtime::Result<bool> EtProfilingTracer::log_intermediate_output_delegate(
    const char* name,
    executorch::runtime::DelegateDebugIntId delegate_debug_index,
    const executorch::aten::Tensor& output) {
  syncBaseStateToInner();
  return inner_->log_intermediate_output_delegate(name, delegate_debug_index, output);
}

executorch::runtime::Result<bool> EtProfilingTracer::log_intermediate_output_delegate(
    const char* name,
    executorch::runtime::DelegateDebugIntId delegate_debug_index,
    const executorch::runtime::ArrayRef<executorch::aten::Tensor> output) {
  syncBaseStateToInner();
  return inner_->log_intermediate_output_delegate(name, delegate_debug_index, output);
}

executorch::runtime::Result<bool> EtProfilingTracer::log_intermediate_output_delegate(
    const char* name,
    executorch::runtime::DelegateDebugIntId delegate_debug_index,
    const int& output) {
  syncBaseStateToInner();
  return inner_->log_intermediate_output_delegate(name, delegate_debug_index, output);
}

executorch::runtime::Result<bool> EtProfilingTracer::log_intermediate_output_delegate(
    const char* name,
    executorch::runtime::DelegateDebugIntId delegate_debug_index,
    const bool& output) {
  syncBaseStateToInner();
  return inner_->log_intermediate_output_delegate(name, delegate_debug_index, output);
}

executorch::runtime::Result<bool> EtProfilingTracer::log_intermediate_output_delegate(
    const char* name,
    executorch::runtime::DelegateDebugIntId delegate_debug_index,
    const double& output) {
  syncBaseStateToInner();
  return inner_->log_intermediate_output_delegate(name, delegate_debug_index, output);
}

void EtProfilingTracer::set_delegation_intermediate_output_filter(
    executorch::runtime::EventTracerFilterBase* event_tracer_filter) {
  filter_ = event_tracer_filter;
  if (inner_ != nullptr) {
    inner_->set_delegation_intermediate_output_filter(event_tracer_filter);
  }
}

std::vector<uint8_t> EtProfilingTracer::drainEtDump() {
  std::vector<uint8_t> out;
  executorch::etdump::ETDumpResult result = inner_->get_etdump_data();
  const bool isStatic = inner_->is_static_etdump();
  if (result.buf != nullptr) {
    if (result.size > 0) {
      const auto* p = static_cast<const uint8_t*>(result.buf);
      out.assign(p, p + result.size);
    }
    if (!isStatic) {
      // Dynamic path: caller owns the aligned flatcc allocation.
      flatcc_builder_aligned_free(result.buf);
    }
  }
  if (isStatic) {
    // Reconstruct ETDumpGen over the same pre-allocated static Span so ETDumpStaticAllocator
    // rewinds cleanly to the end of the buffer (working around upstream ETDumpGen::reset() not
    // rewinding front_cursor/front_left).
    rebuildInner();
  }
  return out;
}

size_t EtProfilingTracer::eventBlockCount() const {
  return inner_ != nullptr ? inner_->get_num_blocks() : 0;
}

void EtProfilingTracer::recordCompleted(
    const std::string& name, bool isDelegate, uint64_t durationTicks) {
  std::lock_guard<std::mutex> lock(mu_);
  auto it = ops_.find(name);
  if (it == ops_.end()) {
    if (ops_.size() >= kMaxTrackedOps) {
      auto& other = ops_["<other>"];
      other.callCount += 1;
      other.totalTicks += durationTicks;
      if (durationTicks > other.maxTicks) {
        other.maxTicks = durationTicks;
      }
      return;
    }
    auto [inserted, _] = ops_.emplace(name, OpAccum{1, durationTicks, durationTicks, isDelegate});
    (void)inserted;
    return;
  }
  it->second.callCount += 1;
  it->second.totalTicks += durationTicks;
  if (durationTicks > it->second.maxTicks) {
    it->second.maxTicks = durationTicks;
  }
}

std::vector<OpTiming> EtProfilingTracer::snapshotOpTimings() const {
  const et_tick_ratio_t ratio = executorch::runtime::pal_ticks_to_ns_multiplier();
  std::vector<OpTiming> out;
  {
    std::lock_guard<std::mutex> lock(mu_);
    out.reserve(ops_.size());
    for (const auto& [name, acc] : ops_) {
      out.push_back(OpTiming{
          name,
          acc.isDelegate,
          acc.callCount,
          ticksToNsSafe(acc.totalTicks, ratio.numerator, ratio.denominator),
          ticksToNsSafe(acc.maxTicks, ratio.numerator, ratio.denominator),
      });
    }
  }
  std::sort(out.begin(), out.end(), [](const OpTiming& a, const OpTiming& b) {
    if (a.totalNanos != b.totalNanos) {
      return a.totalNanos > b.totalNanos;
    }
    return a.name < b.name;
  });
  return out;
}

}  // namespace measly::et

#endif  // ET_HAVE_DEVTOOLS
