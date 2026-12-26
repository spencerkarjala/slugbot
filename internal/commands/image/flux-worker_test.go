package image

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"

	"github.com/stretchr/testify/require"

	modelexec "slugbot/internal/exec"
	"slugbot/internal/media"
)

func approveSwitch() error { return nil }

func TestFluxWorkerHelper(t *testing.T) {
	if os.Getenv("SLUGBOT_FLUX_WORKER_HELPER") != "1" {
		return
	}
	// A nonblocking OS lock stands in for exclusive ownership of VRAM.
	// Overlapping worker processes fail immediately, including during startup.
	if lease := os.Getenv("SLUGBOT_FLUX_LEASE"); lease != "" {
		file, err := os.OpenFile(lease, os.O_CREATE|os.O_RDWR, 0600)
		if err != nil || syscall.Flock(int(file.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) != nil {
			os.Exit(9)
		}
		defer file.Close()
	}
	scanner := bufio.NewScanner(os.Stdin)
	var frameSeed int64 = -1
	var edits int
	for scanner.Scan() {
		var request fluxWorkerRequest
		if json.Unmarshal(scanner.Bytes(), &request) != nil {
			os.Exit(2)
		}
		switch request.Prompt {
		case "crash":
			os.Exit(3)
		case "malformed":
			fmt.Println(fluxWorkerResponsePrefix + "not json")
			continue
		case "fail":
			fmt.Println(fluxWorkerResponsePrefix + `{"ok":false,"error":"synthetic CUDA failure"}`)
			continue
		}
		data := scanner.Bytes()
		if request.Prompt == "fast frame test" {
			if edits > 1 || request.FrameCache != []string{"reuse", "last"}[edits] {
				os.Exit(8)
			}
			if !request.Fast || request.FrameSize == nil || request.Seed < 0 || (frameSeed >= 0 && frameSeed != request.Seed) {
				os.Exit(5)
			}
			frameSeed = request.Seed
			var err error
			data, err = os.ReadFile(request.InitImage)
			if err != nil || len(data) != 4*request.FrameSize[0]*request.FrameSize[1] {
				os.Exit(6)
			}
			edits++
			if err := os.WriteFile(request.Output+".count", []byte(fmt.Sprint(edits)), 0600); err != nil {
				os.Exit(7)
			}
		}
		if err := os.WriteFile(request.Output, data, 0600); err != nil {
			os.Exit(4)
		}
		fmt.Println("library diagnostic output")
		fmt.Print("diagnostic without newline: " + fluxWorkerResponsePrefix)
		fmt.Println(`{"ok":true}`)
	}
	os.Exit(0)
}

func newTestFluxWorker(t *testing.T) (*fluxWorker, *int) {
	t.Helper()
	starts := 0
	w := newFluxWorker(func(FluxModel) *exec.Cmd {
		starts++
		cmd := exec.Command(os.Args[0], "-test.run=^TestFluxWorkerHelper$")
		cmd.Env = append(os.Environ(), "SLUGBOT_FLUX_WORKER_HELPER=1")
		return cmd
	})
	t.Cleanup(func() { require.NoError(t, w.Close()) })
	return w, &starts
}

func TestFluxWorkerSharesProcessAcrossImagineAndEdit(t *testing.T) {
	w, starts := newTestFluxWorker(t)
	dir := t.TempDir()
	params := &FluxParams{
		Prompt: "a slug\nwith a hat", Width: 512, Height: 768, Steps: 4,
		Seed: 42, GuidanceScale: 1.0,
	}
	for _, initImage := range []string{"", "/tmp/source image.png", ""} {
		req := newFluxWorkerRequest(params, filepath.Join(dir, "request.json"), "/tmp/progress", initImage)
		require.NoError(t, w.run(req, approveSwitch))
		data, err := os.ReadFile(req.Output)
		require.NoError(t, err)
		var received fluxWorkerRequest
		require.NoError(t, json.Unmarshal(data, &received))
		require.Equal(t, req, received, "all request options must reach the worker")
	}
	require.Equal(t, 1, *starts)
	require.NoError(t, w.Close())
	require.Empty(t, w.LoadedModel())
	require.NoError(t, w.Close(), "shutdown should be idempotent")
}

func TestFluxWeightedPromptReachesWorkerFromCommandParser(t *testing.T) {
	w, starts := newTestFluxWorker(t)
	params, err := ParseFluxArgs(strings.Fields("--seed 42 e :-1.35"))
	require.NoError(t, err)
	require.Equal(t, 3.5, params.GuidanceScale)
	for _, initImage := range []string{"", "/tmp/source.png"} {
		req := newFluxWorkerRequest(params, filepath.Join(t.TempDir(), "request.json"), "", initImage)
		require.NoError(t, w.run(req, approveSwitch))
		data, err := os.ReadFile(req.Output)
		require.NoError(t, err)
		var received fluxWorkerRequest
		require.NoError(t, json.Unmarshal(data, &received))
		require.Equal(t, "e :-1.35", received.Prompt)
		require.Equal(t, initImage, received.InitImage)
		require.Equal(t, int64(42), received.Seed)
	}
	require.Equal(t, 1, *starts)
}

func TestKleinFastModeIsPerRequest(t *testing.T) {
	w, starts := newTestFluxWorker(t)
	params, err := parseFluxArgs(strings.Fields("--seed 42 a kettle :-1.35"), FluxKlein)
	require.NoError(t, err)
	for i, fast := range []bool{false, true, true, false} {
		params.Fast = fast
		input := ""
		if i >= 2 {
			input = "source.png"
		}
		req := newFluxWorkerRequest(params, filepath.Join(t.TempDir(), "request.json"), "", input)
		require.NoError(t, w.run(req, approveSwitch))
		data, err := os.ReadFile(req.Output)
		require.NoError(t, err)
		var payload map[string]any
		require.NoError(t, json.Unmarshal(data, &payload))
		if fast {
			require.Equal(t, true, payload["fast"])
		} else {
			require.NotContains(t, payload, "fast")
		}
		if input == "" {
			require.NotContains(t, payload, "init_image")
		} else {
			require.Equal(t, input, payload["init_image"])
		}
		require.Equal(t, "a kettle :-1.35", payload["prompt"])
	}
	require.Equal(t, 1, *starts)
}

func TestKleinFastAnimationReusesWorkerAndSeed(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	dir := t.TempDir()
	video := media.VideoFile{Kind: media.KindVideo, WorkDir: dir, Path: filepath.Join(dir, "in.mp4"), Output: filepath.Join(dir, "out.mp4")}
	// Two identical black frames followed by a white one.
	require.NoError(t, exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i",
		"color=black:s=64x32:r=10:d=0.3,negate=enable='gte(n,2)'", "-qp", "0", video.Path).Run())
	w, starts := newTestFluxWorker(t)
	params, err := parseFluxArgs(strings.Fields("fast frame test"), FluxKlein)
	require.NoError(t, err)
	params.Fast = true
	var frames []int
	err = w.editAnimation(&video, params, func(frame, total int) { frames = append(frames, frame) }, approveSwitch)
	require.NoError(t, err)
	require.Equal(t, []int{1, 2, 3}, frames)
	require.Equal(t, 1, *starts)
	require.FileExists(t, video.Output)
	count, err := os.ReadFile(filepath.Join(dir, "edit.rgba.count"))
	require.NoError(t, err)
	require.Equal(t, "2", string(count))
	n, err := exec.Command("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", video.Output).Output()
	require.NoError(t, err)
	require.Equal(t, "3", strings.TrimSpace(string(n)))
}

func TestKleinExactAnimationFlag(t *testing.T) {
	cmd := FluxEditCommand{Model: FluxKlein, Fast: true}
	params, err := cmd.parseArgs(strings.Fields("--seed 123 --exact a kettle"))
	require.NoError(t, err)
	require.True(t, params.Fast)
	require.True(t, params.Exact)
	require.Equal(t, "a kettle", params.Prompt)
	require.Contains(t, cmd.Usage(), "--exact")
	cmd.Fast = false
	params, err = cmd.parseArgs(strings.Fields("--exact a kettle"))
	require.NoError(t, err)
	require.False(t, params.Exact)
	require.Equal(t, "--exact a kettle", params.Prompt)
	require.NotContains(t, cmd.Usage(), "--exact")
}

func TestKleinRepeatedFinalFrame(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skipf("%s required", tool)
		}
	}
	for _, exact := range []bool{false, true} {
		dir := t.TempDir()
		video := media.VideoFile{Kind: media.KindVideo, WorkDir: dir, Path: filepath.Join(dir, "in.mp4"), Output: filepath.Join(dir, "out.mp4")}
		require.NoError(t, exec.Command("ffmpeg", "-v", "error", "-f", "lavfi", "-i",
			"color=black:s=64x32:r=10:d=0.3", "-qp", "0", video.Path).Run())
		var requests []string
		params := FluxParams{Fast: true, Exact: exact, Model: FluxKlein}
		err := editFastFrames(&video, &params, 42, func(int, int) {}, func(req fluxWorkerRequest) error {
			requests = append(requests, req.FrameCache)
			if req.FrameCache == "release" {
				return nil
			}
			data, err := os.ReadFile(req.InitImage)
			require.NoError(t, err)
			return os.WriteFile(req.Output, data, 0600)
		})
		require.NoError(t, err)
		if exact {
			require.Equal(t, []string{""}, requests)
		} else {
			require.Equal(t, []string{"reuse", "release"}, requests)
		}
	}
}

func TestKleinFrontendOptions(t *testing.T) {
	for _, input := range []string{"--strength 0.75 cat", "--negative dog cat", "--guidance 3.5 cat", "--width 513 cat"} {
		_, err := parseFluxArgs(strings.Fields(input), FluxKlein)
		require.Error(t, err, input)
	}
	cmd := persistentFluxWorker.commandFactory(FluxKlein)
	require.Equal(t, []string{"./.venv/bin/python", "generate_klein.py", "--worker"}, cmd.Args)
}

func TestFluxEditDimensionDefaultsAndOverrides(t *testing.T) {
	for _, model := range []FluxModel{FluxSchnell, FluxKlein} {
		for _, tt := range []struct {
			name, flags, initImage string
			width, height          int
		}{
			{"imagine defaults", "", "", 512, 512},
			{"edit inherits source", "", "/tmp/source.png", 0, 0},
			{"explicit default width", "--width 512", "/tmp/source.png", 512, 0},
			{"explicit height", "--height 768", "/tmp/source.png", 0, 768},
			{"explicit size", "--width 640 --height 480", "/tmp/source.png", 640, 480},
		} {
			t.Run(fmt.Sprintf("%d/%s", model, tt.name), func(t *testing.T) {
				params, err := parseFluxArgs(strings.Fields(tt.flags+" make it glow"), model)
				require.NoError(t, err)
				request := newFluxWorkerRequest(params, "output.png", "", tt.initImage)
				data, err := json.Marshal(request)
				require.NoError(t, err)
				var payload map[string]any
				require.NoError(t, json.Unmarshal(data, &payload))
				for key, want := range map[string]int{"width": tt.width, "height": tt.height} {
					if want == 0 {
						require.NotContains(t, payload, key, "worker must infer omitted dimensions")
					} else {
						require.Equal(t, float64(want), payload[key])
					}
				}
			})
		}
	}
}

func TestFluxWorkerRecoversOnNextRequest(t *testing.T) {
	for _, failure := range []string{"fail", "crash", "malformed"} {
		t.Run(failure, func(t *testing.T) {
			w, starts := newTestFluxWorker(t)
			err := w.run(fluxWorkerRequest{Prompt: failure}, approveSwitch)
			require.Error(t, err)
			if failure == "fail" {
				require.ErrorContains(t, err, "synthetic CUDA failure")
			}
			require.Empty(t, w.LoadedModel())
			require.NoError(t, w.run(fluxWorkerRequest{Prompt: "recovered", Output: filepath.Join(t.TempDir(), "request.json")}, approveSwitch))
			require.Equal(t, 2, *starts)
		})
	}
}

func TestFluxWorkerSwitchesExclusivelyAndReusesCurrentModel(t *testing.T) {
	w, _ := newTestFluxWorker(t)
	lease := filepath.Join(t.TempDir(), "resident.lock")
	var previous *exec.Cmd
	var starts []FluxModel
	w.commandFactory = func(model FluxModel) *exec.Cmd {
		if previous != nil {
			require.NotNil(t, previous.ProcessState, "old worker must be reaped before starting the next")
		}
		starts = append(starts, model)
		cmd := exec.Command(os.Args[0], "-test.run=^TestFluxWorkerHelper$")
		cmd.Env = append(os.Environ(), "SLUGBOT_FLUX_WORKER_HELPER=1", "SLUGBOT_FLUX_LEASE="+lease, "GORACE=atexit_sleep_ms=0")
		previous = cmd
		return cmd
	}
	for _, model := range []FluxModel{FluxSchnell, FluxSchnell, FluxKlein, FluxKlein, FluxSchnell} {
		params, err := parseFluxArgs(strings.Fields("--seed 42 e :-1.35"), model)
		require.NoError(t, err)
		for _, initImage := range []string{"", "/tmp/edit-source.png"} {
			req := newFluxWorkerRequest(params, filepath.Join(t.TempDir(), "request.json"), "", initImage)
			require.NoError(t, w.run(req, approveSwitch))
			data, err := os.ReadFile(req.Output)
			require.NoError(t, err)
			var received map[string]any
			require.NoError(t, json.Unmarshal(data, &received))
			require.Equal(t, "e :-1.35", received["prompt"])
			_, hasStrength := received["strength"]
			require.Equal(t, model == FluxSchnell, hasStrength)
		}
	}
	require.Equal(t, []FluxModel{FluxSchnell, FluxKlein, FluxSchnell}, starts)
}

func trackFirstCommand(w *fluxWorker) func() *exec.Cmd {
	var first *exec.Cmd
	factory := w.commandFactory
	w.commandFactory = func(m FluxModel) *exec.Cmd {
		cmd := factory(m)
		if first == nil {
			first = cmd
		}
		return cmd
	}
	return func() *exec.Cmd { return first }
}

func TestCanceledSwitchKeepsKleinProcess(t *testing.T) {
	w, starts := newTestFluxWorker(t)
	first := trackFirstCommand(w)
	canceled := fmt.Errorf("canceled")
	deny := func() error { return canceled }
	req := fluxWorkerRequest{Model: FluxKlein, Prompt: "original", Output: filepath.Join(t.TempDir(), "image.json")}
	require.NoError(t, w.run(req, deny), "cold start must not prompt")

	schnell := req
	schnell.Model = FluxSchnell
	require.ErrorIs(t, w.run(schnell, deny), canceled)
	other, otherStarts := newTestFluxWorker(t)
	require.ErrorIs(t, other.run(req, deny), canceled, "changing workers requires confirmation")
	require.Zero(t, *otherStarts)
	require.ErrorIs(t, modelexec.Models.RunTransient(deny, func() error {
		t.Fatal("one-shot job ran without permission")
		return nil
	}), canceled)
	require.Equal(t, 1, *starts)
	require.Nil(t, first().ProcessState)
	require.NoError(t, w.run(req, deny), "reusing Klein must not prompt")
	require.Equal(t, 1, *starts)

	require.NoError(t, w.run(schnell, func() error {
		require.Nil(t, first().ProcessState, "confirm before unloading Klein")
		return nil
	}))
	require.NotNil(t, first().ProcessState)
	require.Equal(t, 2, *starts)
}

func TestFluxConcurrentModelsNeverOverlap(t *testing.T) {
	w, _ := newTestFluxWorker(t)
	dir := t.TempDir()
	w.commandFactory = func(model FluxModel) *exec.Cmd {
		cmd := exec.Command(os.Args[0], "-test.run=^TestFluxWorkerHelper$")
		cmd.Env = append(os.Environ(), "SLUGBOT_FLUX_WORKER_HELPER=1", "SLUGBOT_FLUX_LEASE="+filepath.Join(dir, "resident.lock"), "GORACE=atexit_sleep_ms=0")
		return cmd
	}
	var wg sync.WaitGroup
	errors := make(chan error, 12)
	for i := 0; i < 12; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			errors <- w.run(fluxWorkerRequest{Model: FluxModel(i % 2), Prompt: "concurrent", Output: filepath.Join(dir, fmt.Sprintf("%d.json", i))}, approveSwitch)
		}(i)
	}
	wg.Wait()
	close(errors)
	for err := range errors {
		require.NoError(t, err)
	}
}

func TestFluxWorkerReleasesModelBeforeOneShotJob(t *testing.T) {
	w, starts := newTestFluxWorker(t)
	first := trackFirstCommand(w)
	req := fluxWorkerRequest{Prompt: "image", Output: filepath.Join(t.TempDir(), "request.json")}
	require.NoError(t, w.run(req, approveSwitch))
	require.NoError(t, modelexec.Models.RunTransient(approveSwitch, func() error {
		require.NotNil(t, first().ProcessState, "the FLUX process must be reaped before starting another model")
		return nil
	}))
	require.NoError(t, w.run(req, approveSwitch))
	require.Equal(t, 2, *starts)
}

func TestSchnellAndKleinOptions(t *testing.T) {
	params, err := ParseFluxArgs(strings.Fields("--strength 0 --guidance 3.5 e :-1.35"))
	require.NoError(t, err)
	req := newFluxWorkerRequest(params, "/tmp/out", "", "/tmp/in")
	require.NotNil(t, req.Strength)
	require.Equal(t, 0.0, *req.Strength, "zero strength must survive JSON encoding")
	data, err := json.Marshal(req)
	require.NoError(t, err)
	require.Contains(t, string(data), `"strength":0`)
	params, err = parseFluxArgs(strings.Fields("e :-1.35"), FluxKlein)
	require.NoError(t, err)
	require.Equal(t, 1.0, params.GuidanceScale)
	require.Nil(t, newFluxWorkerRequest(params, "/tmp/out", "", "").Strength)
	for _, input := range []string{"--strength NaN cat", "--strength 2 cat", "--guidance Inf cat"} {
		_, err := ParseFluxArgs(strings.Fields(input))
		require.Error(t, err)
	}
	cmd := persistentFluxWorker.commandFactory(FluxSchnell)
	require.Equal(t, []string{"./.venv/bin/python", "generate_local.py", "--worker"}, cmd.Args)
}
