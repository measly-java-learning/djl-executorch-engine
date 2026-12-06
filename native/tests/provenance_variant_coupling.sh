#!/usr/bin/env bash
# Guards against CI provenance verification drifting away from the shipped runtime variant.
# Previously, native-build-job.yml hardcoded `logging-` in its Linux and Windows provenance steps
# even after variant_select.sh switched all four platforms to `devtools`, meaning CI attested a
# tarball it never linked. Every provenance step must resolve ET_RUNTIME_VARIANT through
# native/variant_select.sh so the attested tarball and the linked tarball cannot diverge.
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

WORKFLOW=".github/workflows/native-build-job.yml"
PIN="native/cmake/EtRuntimePin.cmake"

fail() { echo "FAIL: $1"; exit 1; }

# 1. No provenance grep may hardcode logging- or devtools- directly; all three jobs must resolve
#    through variant_select.sh.
if grep -nE 'grep -oE .*["'\''](logging|devtools)-' "${WORKFLOW}"; then
  fail "${WORKFLOW} hardcodes a runtime variant in a provenance grep; source native/variant_select.sh instead"
fi

# 2. All three build jobs (Linux matrix, Windows, macOS) must source native/variant_select.sh.
count="$(grep -c 'native/variant_select\.sh' "${WORKFLOW}")"
[ "${count}" -ge 3 ] || fail "expected >=3 native/variant_select.sh provenance lookups in ${WORKFLOW}, found ${count}"

# 3. For every shipped platform, the variant resolved by variant_select.sh must match a real URL
#    in EtRuntimePin.cmake using the same suffix rule the workflow uses.
for pair in \
  "linux-x86_64:linux-x86_64" \
  "linux-aarch64:linux-aarch64" \
  "windows-x86_64:windows-x86_64-static" \
  "macos-arm64:macos-arm64"; do
  platform="${pair%%:*}"
  row="${pair#*:}"
  variant="$( ( unset ET_RUNTIME_VARIANT
                export ET_PLATFORM_IDENTITY="${platform}"
                . native/variant_select.sh
                echo "${ET_RUNTIME_VARIANT}" ) )"
  url="$(grep -oE "https://[^\"]*${variant}-${row}\.tar\.gz" "${PIN}" | head -1)"
  [ -n "${url}" ] || fail "no ${variant}-${row}.tar.gz URL in ${PIN} (resolved for ${platform})"
done

echo "PASS: provenance variant coupling"
