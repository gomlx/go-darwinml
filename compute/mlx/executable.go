// Copyright 2023-2026 The GoMLX Authors. SPDX-License-Identifier: Apache-2.0

//go:build darwin && cgo

package mlx

import (
	"sync"
	"time"

	"github.com/gomlx/compute"
	"github.com/gomlx/compute/profile"
	"github.com/gomlx/compute/shapes"
	"github.com/gomlx/go-darwinml/internal/mlxbridge"
	"github.com/pkg/errors"
)

// Executable implements compute.Executable for the MLX backend.
type Executable struct {
	backend      *Backend
	name         string
	exec         *mlxbridge.Exec
	inputNames   []string
	inputShapes  []shapes.Shape
	outputShapes []shapes.Shape
	annotations  []profile.NodeAnnotation
	untrack      func()
	mu           sync.Mutex
}

// Verify interface compliance.
var _ compute.Executable = (*Executable)(nil)

func newExecutable(
	backend *Backend,
	exec *mlxbridge.Exec,
	inputNames []string,
	inputShapes, outputShapes []shapes.Shape,
) *Executable {
	e := &Executable{
		backend:      backend,
		exec:         exec,
		inputNames:   inputNames,
		inputShapes:  inputShapes,
		outputShapes: outputShapes,
	}
	e.untrack = backend.execTracker.Track(e).Untrack
	return e
}

// Finalize releases the compiled MLX executable.
func (e *Executable) Finalize() {
	if e == nil {
		return
	}
	e.mu.Lock()
	untrack := e.untrack
	e.untrack = nil
	if e.exec != nil {
		e.exec.Destroy()
		e.exec = nil
	}
	e.mu.Unlock()
	if untrack != nil {
		untrack()
	}
}

// Inputs returns the parameter names and shapes.
func (e *Executable) Inputs() (names []string, inputShapes []shapes.Shape) {
	return e.inputNames, e.inputShapes
}

// Outputs returns the output shapes.
func (e *Executable) Outputs() (outputShapes []shapes.Shape) {
	return e.outputShapes
}

// Execute runs the compiled or dynamic tape on the given input buffers.
func (e *Executable) Execute(inputs []compute.Buffer, donate []bool, defaultDevice compute.DeviceNum) ([]compute.Buffer, error) {
	if e == nil || e.backend == nil {
		return nil, errors.New("Execute: executable is nil")
	}
	if !e.backend.lifecycle.Enter() {
		return nil, errors.Wrapf(compute.ErrBackendFinalized, "backend %q: Executable.Execute", BackendName)
	}
	defer e.backend.lifecycle.Leave()
	e.mu.Lock()
	defer e.mu.Unlock()

	if e.exec == nil {
		return nil, errors.New("Execute: executable has been finalized")
	}
	if len(inputs) != len(e.inputShapes) {
		return nil, errors.Errorf("Execute: expected %d inputs, got %d", len(e.inputShapes), len(inputs))
	}

	inBuffers := make([]*Buffer, len(inputs))
	inHandles := make([]mlxbridge.ArrayHandle, len(inputs))
	donateFlags := make([]bool, len(inputs))

	var boundAxes map[string]int
	for i, in := range inputs {
		buf, ok := in.(*Buffer)
		if !ok || buf == nil {
			return nil, errors.Errorf("Execute: input #%d is not a *mlx.Buffer, got %T", i, in)
		}
		bufShape, err := buf.Shape()
		if err != nil {
			return nil, errors.Wrapf(err, "Execute: input #%d", i)
		}
		expected := e.inputShapes[i]
		if bufShape.DType != expected.DType || bufShape.Rank() != expected.Rank() {
			return nil, errors.Errorf("Execute: input #%d shape mismatch: expected %s, got %s",
				i, expected, bufShape)
		}
		for ax, expDim := range expected.Dimensions {
			gotDim := bufShape.Dimensions[ax]
			if expDim != shapes.DynamicDim && gotDim != expDim {
				return nil, errors.Errorf("Execute: input #%d dimension %d mismatch: expected %s, got %s",
					i, ax, expected, bufShape)
			}
			if name := expected.AxisName(ax); name != "" {
				if boundAxes == nil {
					boundAxes = make(map[string]int)
				}
				if prev, exists := boundAxes[name]; exists && prev != gotDim {
					return nil, errors.Errorf("Execute: input #%d dynamic axis %q mismatch: previously bound to %d, got %d",
						i, name, prev, gotDim)
				}
				boundAxes[name] = gotDim
			}
		}
		inBuffers[i] = buf
		if i < len(donate) && donate[i] {
			donateFlags[i] = true
		}
	}

	// Detach donated input handles so C++ can delete them right before mlx::core::eval()
	// without racing with Go GC cleanup.
	for i, buf := range inBuffers {
		if donateFlags[i] {
			inHandles[i] = buf.takeForDonation()
		} else {
			inHandles[i] = buf.handle.load()
		}
	}

	profSess := e.backend.profileSession.Load()
	var (
		profTok       profile.ExecToken
		profRecording bool
		profStartNs   int64
		profStartWall time.Time
	)
	if profSess != nil {
		profTok, profRecording = profSess.BeginExecution(e.name)
		if profRecording {
			profStartNs = profSess.NowNs()
			profStartWall = time.Now()
		}
	}

	outHandles, err := e.exec.Execute(inHandles, donateFlags, len(e.outputShapes))
	if profRecording {
		durNs := time.Since(profStartWall).Nanoseconds()
		if err == nil {
			var outBytes int64
			for _, s := range e.outputShapes {
				if s.Ok() && !s.IsDynamic() {
					outBytes += s.ByteSize()
				}
			}
			profSess.RecordAdHocOp(profile.NodeMeta{
				ExecName:           e.name,
				Label:              "MLX.Eval(" + e.name + ")",
				MultiOutputsShapes: e.outputShapes,
				Annotations:        e.annotations,
			}, durNs, durNs, outBytes, profStartNs, 1)
		}
		profSess.EndExecution(profTok, durNs, 0)
	}
	if err != nil {
		// If execution failed before C++ consumed donated handles, clean up any remaining handles.
		for i, d := range donateFlags {
			if d && inHandles[i] != 0 {
				// Note: mlx_exec_execute only deletes inputs[i] right before eval().
			}
		}
		return nil, errors.Wrap(err, "Execute")
	}

	results := make([]compute.Buffer, len(outHandles))
	for i, h := range outHandles {
		outShape := e.outputShapes[i]
		if e.backend.dynamicShapes {
			dims := mlxbridge.ArrayShape(h)
			outShape = shapes.Make(outShape.DType, dims...)
		}
		results[i] = e.backend.newBufferFromHandle(outShape, h)
	}
	return results, nil
}
