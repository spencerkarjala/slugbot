package exec

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// Exercise the real pipeline, loaders and JSON protocol with tiny local weights.
// Only the tokenizer and scheduler from the installed checkpoint are used.
func TestKleinReconnect(t *testing.T) {
	if os.Getenv("SLUGBOT_CUDA_TEST") != "1" {
		t.Skip("requires CUDA and Klein tokenizer")
	}
	dir := t.TempDir()
	const project = "../../pyproject/flux"
	setup := exec.Command("./.venv/bin/python", "-c", `
import sys, torch
from pathlib import Path
from generate_klein import AutoencoderKLFlux2, Flux2Transformer2DModel, Qwen3ForCausalLM, Qwen3Config, MODEL_DIR
root = Path(sys.argv[1])
for f in ('tokenizer', 'scheduler', 'model_index.json'):
    (root/f).symlink_to((MODEL_DIR/f).resolve())
torch.manual_seed(42)
net = Flux2Transformer2DModel(
    in_channels=8, num_layers=1, num_single_layers=1,
    attention_head_dim=16, num_attention_heads=2, joint_attention_dim=96,
    axes_dims_rope=(4, 4, 4, 4), guidance_embeds=False)
vae = AutoencoderKLFlux2(
    block_out_channels=(8, 8), latent_channels=2,
    down_block_types=('DownEncoderBlock2D',) * 2,
    up_block_types=('UpDecoderBlock2D',) * 2,
    norm_num_groups=4, layers_per_block=1)
text = Qwen3ForCausalLM(Qwen3Config(
    vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=28,
    num_attention_heads=2, num_key_value_heads=2, head_dim=16, tie_word_embeddings=True))
net.bfloat16().save_pretrained(root/'transformer')
vae.bfloat16().save_pretrained(root/'vae')
text.bfloat16().save_pretrained(root/'text_encoder', max_shard_size='5MB')
`, dir)
	setup.Dir = project
	log, err := setup.CombinedOutput()
	require.NoError(t, err, string(log))
	r := &ModelRunner{idle: 10 * time.Millisecond}
	t.Cleanup(func() { require.NoError(t, r.Shutdown()) })
	w := &Worker{Name: "Klein", ResponsePrefix: "__SLUGBOT_FLUX_RESPONSE__"}
	starts := 0
	start := func() *exec.Cmd {
		starts++
		cmd := exec.Command("./.venv/bin/python", "-c", `
import generate_klein as g, sys
if sys.argv[2] == "warm":
    from checkpoint_loader import DirectReader
    original = DirectReader.read_at
    def header_only(reader, offset, length):
        assert offset in (0, 8), "reloading weight bytes after idle"
        return original(reader, offset, length)
    DirectReader.read_at = header_only
g.MODEL_DIR = g.Path(sys.argv[1])
g.serve_worker(g.build_parser())
`, dir, []string{"cold", "warm"}[starts-1])
		cmd.Dir = project
		return cmd
	}
	var baseline []byte
	for _, name := range []string{"first", "again"} {
		path := filepath.Join(dir, name+".png")
		err := r.run(w, "klein", start, func() error { t.Fatal("unexpected switch"); return nil }, func(send func(any) error) error {
			return send(map[string]any{"prompt": "a kettle", "output": path, "seed": 42, "width": 32, "height": 32, "steps": 2})
		})
		require.NoError(t, err)
		waitForIdleWeights(t, r, 4)
		png, err := os.ReadFile(path)
		require.NoError(t, err)
		if baseline == nil {
			baseline = png
		} else {
			require.Equal(t, baseline, png)
		}
	}
	require.Equal(t, 2, starts)
}
