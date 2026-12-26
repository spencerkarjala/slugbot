package exec

import (
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func waitForIdleWeights(t *testing.T, r *ModelRunner, count int) {
	t.Helper()
	require.Eventually(t, func() bool {
		r.mu.Lock()
		defer r.mu.Unlock()
		return r.resident != nil && r.resident.process == nil && len(r.resident.weights) >= count
	}, 15*time.Second, 20*time.Millisecond)
	if info, err := os.ReadFile("/proc/self/status"); err == nil {
		for _, line := range strings.Split(string(info), "\n") {
			if strings.HasPrefix(line, "VmRSS:") {
				t.Log("Go process after Python exit", line)
			}
		}
	}
}

// Run on the bot host with SLUGBOT_CUDA_TEST=1. No production model required.
func TestWeightIPC(t *testing.T) {
	if os.Getenv("SLUGBOT_CUDA_TEST") != "1" {
		t.Skip("requires CUDA and FLUX venv")
	}
	r := &ModelRunner{idle: 10 * time.Millisecond}
	t.Cleanup(func() { require.NoError(t, r.Shutdown()) })
	w := &Worker{Name: "test", ResponsePrefix: "__DONE__"}
	var cmds []*exec.Cmd
	dir := t.TempDir()
	start := func() *exec.Cmd {
		cmd := exec.Command("./.venv/bin/python", "-c", `
import json, sys, torch
from pathlib import Path
import bitsandbytes as bnb
from safetensors.torch import save_file
from nf4_loader import Linear4Bit
from checkpoint_loader import load_checkpoint
from shared_weights import reserve
path = Path(sys.argv[1]) / "nf4.safetensors"
for line in sys.stdin:
    expected = json.loads(line)
    weights, reuse = reserve("unit", {"a": ([2, 2], torch.bfloat16), "b": ([], torch.int64)})
    assert reuse == expected
    if not reuse:
        weights["a"].fill_(3)
        weights["b"].fill_(5)
    assert (weights["a"] @ weights["a"])[0,0].item() == 18
    assert weights["b"].item() == 5
    if not reuse:
        packed, state = bnb.functional.quantize_4bit(
            torch.ones(64, 64, device="cuda", dtype=torch.bfloat16), quant_type="nf4")
        data = {"weight." + k: v for k, v in state.as_dict(packed=True).items()}
        save_file({**data, "weight": packed, "fp8": torch.ones(4).to(torch.float8_e4m3fn)}, path)
    state = load_checkpoint(path)
    assert state.pop("fp8").float().sum().item() == 4
    layer = Linear4Bit(64, 64, device="cuda")
    ptr = state["weight"].data_ptr()
    layer.load_state_dict(state, assign=True)
    assert layer.weight.data_ptr() == ptr
    assert (layer(torch.ones(1, 64, device="cuda", dtype=torch.bfloat16)) == 64).all()
    print('__DONE__{"ok":true}', flush=True)
`, dir)
		cmd.Dir = "../../pyproject/flux"
		cmds = append(cmds, cmd)
		return cmd
	}
	for _, reuse := range []bool{false, true} {
		require.NoError(t, r.run(w, "test", start, func() error { t.Fatal("unexpected switch"); return nil }, func(send func(any) error) error { return send(reuse) }))
		waitForIdleWeights(t, r, 2)
	}
	require.Len(t, cmds, 2)
	require.NoError(t, r.RunTransient(func() error { return nil }, func() error { require.Nil(t, r.resident); return nil }))
}

// Optional local checkpoint test. Load the real audio modules but do not sample.
func TestAudioReconnect(t *testing.T) {
	project := os.Getenv("SLUGBOT_AUDIO_TEST")
	if project != "stable-audio" && project != "stable-audio-3-medium" && project != "stable-audio-3-medium-base" {
		t.Skip("choose a local audio project")
	}
	r := &ModelRunner{idle: 10 * time.Millisecond}
	t.Cleanup(func() { require.NoError(t, r.Shutdown()) })
	w := &Worker{Name: "audio", ResponsePrefix: "__DONE__"}
	start := func() *exec.Cmd {
		cmd := exec.Command("./.venv/bin/python", "-c", `
import json, sys, torch, shared_weights
from generate import load_model
for line in sys.stdin:
    expected = json.loads(line)
    real = shared_weights.reserve
    def reserve(*args, **kwargs):
        views, reuse = real(*args, **kwargs)
        assert reuse == expected
        return views, reuse
    shared_weights.reserve = reserve
    if sys.argv[1] == "stable-audio":
        net = load_model(False)[0]
    else:
        net = load_model(sys.argv[1].removeprefix("stable-audio-3-")).model
    assert all(p.is_cuda for p in net.parameters())
    assert torch.isfinite(next(net.parameters()).flatten()[:64]).all()
    print('__DONE__{"ok":true}', flush=True)
`, project)
		cmd.Dir = "../../pyproject/" + strings.TrimSuffix(project, "-base")
		return cmd
	}
	for _, reuse := range []bool{false, true} {
		require.NoError(t, r.run(w, project, start, func() error { t.Fatal("unexpected switch"); return nil }, func(send func(any) error) error { return send(reuse) }))
		waitForIdleWeights(t, r, 2)
	}
}
