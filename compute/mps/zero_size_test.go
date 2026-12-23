// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

package mps

import (
	"testing"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/dtypes"
	"github.com/gomlx/compute/shapes"
)

// TestZeroSizeBuffers covers graphs carrying zero-size (empty) buffers: Paddle
// exports (paddle2onnx) routinely carry empty initializers feeding optional
// inputs, and they used to fail execution with "Input N has NULL data pointer
// (size=0 bytes)" (issue #17).
func TestZeroSizeBuffers(t *testing.T) {
	backend, err := New("")
	if err != nil {
		t.Fatalf("New() failed: %+v", err)
	}
	defer backend.Finalize()

	// Mirrors the real Paddle-export scenario: an empty parameter is declared
	// (feeding an optional input like Resize's ROI) but not consumed by any
	// compute op.
	t.Run("declared empty input alongside live inputs", func(t *testing.T) {
		builder := backend.Builder("test_zero_size_declared")
		mainFn := builder.Main()
		_, err := mainFn.Parameter("empty", shapes.Make(dtypes.Float32, 0), nil)
		if err != nil {
			t.Fatalf("Parameter(empty) failed: %+v", err)
		}
		x, err := mainFn.Parameter("x", shapes.Make(dtypes.Float32, 2), nil)
		if err != nil {
			t.Fatalf("Parameter(x) failed: %+v", err)
		}
		neg, err := mainFn.Neg(x)
		if err != nil {
			t.Fatalf("Neg() failed: %+v", err)
		}
		if err := mainFn.Return([]compute.Value{neg}, nil); err != nil {
			t.Fatalf("Return() failed: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile() failed: %+v", err)
		}
		defer exec.Finalize()

		inBuf, err := backend.BufferFromFlatData(0, []float32{}, shapes.Make(dtypes.Float32, 0))
		if err != nil {
			t.Fatalf("BufferFromFlatData(empty) failed: %+v", err)
		}
		defer inBuf.Finalize()
		xBuf, err := backend.BufferFromFlatData(0, []float32{1, 2}, shapes.Make(dtypes.Float32, 2))
		if err != nil {
			t.Fatalf("BufferFromFlatData(x) failed: %+v", err)
		}
		defer xBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf, xBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute() failed: %+v", err)
		}
		result := make([]float32, 2)
		if err := outs[0].ToFlatData(result); err != nil {
			t.Fatalf("ToFlatData() failed: %+v", err)
		}
		if result[0] != -1 || result[1] != -2 {
			t.Fatalf("Neg of [1,2]: got %v, want [-1,-2]", result)
		}
	})

	t.Run("identity of empty input", func(t *testing.T) {
		builder := backend.Builder("test_zero_size_identity")
		mainFn := builder.Main()
		empty, err := mainFn.Parameter("empty", shapes.Make(dtypes.Float32, 0), nil)
		if err != nil {
			t.Fatalf("Parameter() failed: %+v", err)
		}
		if err := mainFn.Return([]compute.Value{empty}, nil); err != nil {
			t.Fatalf("Return() failed: %+v", err)
		}
		exec, err := builder.Compile()
		if err != nil {
			t.Fatalf("Compile() failed: %+v", err)
		}
		defer exec.Finalize()

		inShape := shapes.Make(dtypes.Float32, 0)
		inBuf, err := backend.BufferFromFlatData(0, []float32{}, inShape)
		if err != nil {
			t.Fatalf("BufferFromFlatData() failed: %+v", err)
		}
		defer inBuf.Finalize()
		outs, err := exec.Execute([]compute.Buffer{inBuf}, nil, 0)
		if err != nil {
			t.Fatalf("Execute() failed: %+v", err)
		}
		gotShape, err := outs[0].Shape()
		if err != nil {
			t.Fatalf("Shape() failed: %+v", err)
		}
		if size := gotShape.Size(); size != 0 {
			t.Fatalf("identity of empty input: got output size %d, want 0", size)
		}
	})
}
