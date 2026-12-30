## v0.1.26 - 2026-12-29

## v0.1.25 - 2026-12-28

## v0.1.24 - 2026-12-26

## v0.1.23 - 2026-12-17

## v0.1.22 - 2026-12-15

## v0.1.21 - 2026-12-14

## Unreleased

- 2026-12-23:
  - `compute/mps`: Route gather operations along non-zero axes to the exact
    gatherND decomposition: MPSGraph's `gatherAlongAxis` gathers along axis 0
    regardless of the axis argument, which made nearest-neighbor `Resize`
    numerically wrong (issue #20).

- 2026-12-14:
  - `compute/mps`, `compute/mlx`:
    - Implemented experimental `Builder.{PushAnnotation,PopAnnotation,CurrentAnnotation}` and `profile.BackendProfiler` (`Capabilities.Profiling`: `Annotations`, `RuntimeToggle`, `OpTimers`, `Timeline`), recording execution-level spans and Builder annotations into `compute/profile`.

## v0.1.20 - 2026-12-13

## v0.1.19 - 2026-12-07

## v0.1.18 - 2026-12-06

## v0.1.17 - 2026-12-05

## v0.1.16 - 2026-12-04

## v0.1.15 - 2026-12-01

- 2026-12-01:
  - Updated `FusedLayerNorm` in both `"mlx"` (`compute/mlx/fused.go`) and `"mps"` (`compute/mps/function.go`, `compute/mps/mps_test.go`) to the `compute.FusedLayerNormConfig` signature (returning `compute.ErrNotImplemented` for unsupported `RMSNorm`/`GammaOffset`/`NormalizationDType` options) and bumped `github.com/gomlx/compute` dependency.

## v0.1.14 - 2026-11-29

## v0.1.13, v0.1.12 - 2026/11/28

## v0.1.11 - 2026/11/24

## v0.1.10 - 2026/11/21

- 2026-11-20:
  - Implemented safe concurrent backend finalization and weak tracking for cold objects across both `"mps"` (`compute/mps/{backend,builder,executable,buffer,mps_test}.go`) and `"mlx"` (`compute/mlx/{backend,builder,executable,buffer,mlx_test}.go`):
    - Replaced `mu`/`isFinalized` with `xsync.Lifecycle` so `Backend.Finalize()` waits for all in-flight compilations, executions, and buffer transfers before tearing down backend resources, and post-finalize operations on derived objects return `compute.ErrBackendFinalized`.
    - Added `xsync.WeakTracker` on `Backend` for `Executable`, `ExecutableWithCF` (`mps`), and `Builder` (owning Metal `bridge.Context` / `mlxbridge.Tape`) so `Backend.Finalize()` frees native resources immediately without adding hot-path buffer tracking.
    - Wired `backendtest.TestFinalize` into `compute/mps/mps_test.go` and `compute/mlx/mlx_test.go`.
  - Updated `RNGBitGenerator(state, shape, algorithm)` for `compute.RNGAlgorithm`:
    - `compute/mlx` (`capabilities.go`, `conv_pool_norm.go`, `internal/mlxbridge/bridge.cpp`, `docs/MLX.md`): implemented stateful OpenXLA-exact `ThreeFry-2x32-20` (`RNGDefault` resolved to `RNGThreeFry` on `[2]uint64` state, supporting static and dynamic shapes) via vectorized `mlx::core` ops; unsupported explicit algorithms return `compute.ErrNotImplemented`.
    - `compute/mps` (`capabilities.go`, `function.go`): replaced the stateless float-based workaround with stateful OpenXLA-exact `ThreeFry-2x32-20` (`RNGDefault` resolved to `RNGThreeFry`) built from integer MPSGraph ops.
  - Updated `QuantizedEmbeddingLookup` references to `QuantizedGather` (`README.md`, `docs/MLX.md`, inherited via `notimplemented.Function`), updated `Slice`/`Gather` docstrings (`compute/{mlx,mps}`), and bumped `github.com/gomlx/compute` dependency.
  - Added Darwin/arm64 GitHub Actions CI workflow (`.github/workflows/darwin_tests.yaml`) and status badges to `README.md`.
  - Added dynamic-shape support to `RNGBitGenerator` in `"mlx:dynamic"` (`compute/mlx/conv_pool_norm.go`, `internal/mlxbridge/bridge.cpp`).
  - Implemented zero-copy `Function.ConstantFromBuffer` for both `"mlx"` (`mlx_tape_add_constant_array` retaining `mlx::core::array` unified-memory storage) and `"mps"` (`mpsgraph_constant_from_buffer` using `[[NSData alloc] initWithBytesNoCopy:length:deallocator:]` retaining `id<MTLBuffer>`).
  - Replaced `shapes.AnonymousAxis` (`"?"`), `Backend.UniqueAxisName`, and `Function.nameAnonymousDynamicAxes` in `compute/mlx` with `shapes.UniqueAxisName` and `shapes.AxisNamesCompatible` (`compute/mlx/{backend,executable,function,conv_pool_norm,dotgeneral}.go`).
  - Added Apple MLX (`"mlx"` and `"mlx:dynamic"`) backend (`compute/mlx` and `internal/mlxbridge`), documented in [`docs/MLX.md`](MLX.md).
  - Updated `"mlx"` and `"mps"` backends for the expanded `DynamicOps` and `DataDependentOps` compliance suites:
    - `compute/mlx`: Added `FusedTopK` (across all sortable dtypes and dynamic shapes with lower-index tie-breaking), `NonZero` (in `"mlx:dynamic"` mode with `#nonzeros_*` dynamic count-axis propagation), XLA start-index clamping (`[0, max(0, dim - sliceSize)]`) and empty-output handling to `Gather`, dynamic-shape execution for `Gather`, `ConvGeneral`, and `ReduceWindow` (including dynamic dimension resolution in `AsStrided`), and unique internal names (`#conv_*`, `#dot_*`) for derived anonymous dynamic axes in `ConvGeneral` and `DotGeneral`.
    - `compute/mps`: Added `FusedTopK` (via `MPSGraph` `bottomKWithSourceTensor:axis:k:name:` and `gatherAlongAxis` with lower-index tie-breaking across all sortable dtypes), plus XLA start-index clamping (`[0, max(0, dim - sliceSize)]`), multi-element window expansion on indexed axes (`sliceSizes[axis] > 1` in `startIndexMap`), and zero-sized output handling to `Gather`.

## v0.1.9 - 2026/11/19

## v0.1.8 - 2026/11/17

## v0.1.7 - 2026/11/15

## v0.1.6 - 2026/11/14

## v0.1.5 - 2026/11/11

## v0.1.4, v0.1.3 - 2026/11/10

## v0.1.2 - 2026/11/08

## v0.1.1 - 2026/11/06

## v0.1.0 - 2026/11/05

- 2026-11-05:
  - Migrated `go-darwinml` to the `github.com/gomlx/compute` backend interface:
    - Consolidated into a single Go module (`github.com/gomlx/go-darwinml`) without depending on `github.com/gomlx/gomlx`.
    - Removed legacy MIL/CoreML (`coreml/`, `proto/`, `blob/`) packages in favor of `MPSGraph`.
    - Moved the MPSGraph backend to `compute/mps` (registered as `"mps"`) and the Objective-C CGo bridge to `internal/bridge`.
    - Implemented true zero-copy unified memory shared buffers (`MTLBuffer` with `MTLResourceStorageModeShared` + `initWithMTLBuffer:shape:dataType:`) with `runtime.AddCleanup` automatic garbage-collection cleanup and mixed-scope ping-pong pooling of donated input buffers (per-`Executable` primary pool with cross-executable stealing and idle eviction).
    - Added [`docs/MPSGraph.md`](MPSGraph.md) documenting the backend architecture and buffer management design.
    - Implemented full `compute.Backend` / `compute.Function` compliance, including general `Gather` axis permutations, `Scatter` into non-zero operand tensors (`scatterNDWithDataTensor`), empty `Slice` handling, 32-bit/64-bit integer `RNGBitGenerator`, and fused operations (`FusedSoftmax`, `FusedGelu`, `FusedLayerNorm`, `FusedDense`, `FusedScaledDotProductAttention`, `FusedAttentionQKVProjection`, and `FusedActivation` with `HardSigmoid`, `LeakyRelu`, `Selu`, `HardSwish`, and `SwiGLU`).
    - Verified all unit tests and `backendtest.RunAll` compliance suites pass on Apple Silicon.
