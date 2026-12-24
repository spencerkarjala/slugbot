package audio

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"

	modelexec "slugbot/internal/exec"
)

func approveSwitch() error { return nil }

func TestStableAudio3WorkerHelper(t *testing.T) {
	if os.Getenv("SLUGBOT_SA3_WORKER_HELPER") != "1" {
		return
	}

	scanner := bufio.NewScanner(os.Stdin)
	encoder := json.NewEncoder(os.Stdout)
	for scanner.Scan() {
		var request stableAudio3WorkerRequest
		if err := json.Unmarshal(scanner.Bytes(), &request); err != nil {
			os.Exit(2)
		}
		response := modelexec.WorkerResponse{OK: true}
		if request.Output == "fail.flac" {
			response = modelexec.WorkerResponse{OK: false, Error: "synthetic failure"}
		}
		fmt.Fprint(os.Stdout, stableAudio3WorkerResponsePrefix)
		if err := encoder.Encode(response); err != nil {
			os.Exit(3)
		}
	}
	if err := scanner.Err(); err != nil {
		os.Exit(4)
	}
	os.Exit(0)
}

func helperWorkerFactory(starts *int) func(string) *exec.Cmd {
	return func(string) *exec.Cmd {
		(*starts)++
		cmd := exec.Command(os.Args[0], "-test.run=^TestStableAudio3WorkerHelper$")
		cmd.Env = append(os.Environ(), "SLUGBOT_SA3_WORKER_HELPER=1", "GORACE=atexit_sleep_ms=0")
		return cmd
	}
}

func TestStableAudio3WorkerRequestUsesOptionalInpaintBounds(t *testing.T) {
	request := stableAudio3WorkerRequestFromOptions(
		workerTestOptions(StableAudio3Medium, "plain.flac"),
	)
	require.Nil(t, request.InpaintStart)
	require.Nil(t, request.InpaintEnd)
	require.Equal(t, []string{"drum loop", "warehouse reverb"}, request.Prompt)
	require.Equal(t, []string{"vocals"}, request.NegativePrompt)

	opts := workerTestOptions(StableAudio3Medium, "inpaint.flac")
	opts.InpaintAudioPath = "source.flac"
	opts.InpaintStart = 0
	opts.InpaintEnd = 12.5
	request = stableAudio3WorkerRequestFromOptions(opts)
	require.NotNil(t, request.InpaintStart)
	require.NotNil(t, request.InpaintEnd)
	require.Equal(t, 0.0, *request.InpaintStart)
	require.Equal(t, 12.5, *request.InpaintEnd)
}

func workerTestOptions(model StableAudio3Variant, output string) stableAudio3RunOptions {
	return stableAudio3RunOptions{
		Variant:         model,
		PositivePrompts: []string{"drum loop", "warehouse reverb"},
		NegativePrompts: []string{"vocals"},
		OutputFile:      output,
		Length:          30,
		Steps:           8,
		Strength:        3,
		APG:             1,
		Amount:          0.45,
		Seed:            42,
	}
}

func TestStableAudio3WorkerReusesProcessAndRestartsForVariant(t *testing.T) {
	starts := 0
	factory := helperWorkerFactory(&starts)
	var previous *exec.Cmd
	worker := newStableAudio3Worker(func(projectDir string) *exec.Cmd {
		if previous != nil {
			require.NotNil(t, previous.ProcessState, "previous worker must be reaped before starting the next")
			require.True(t, previous.ProcessState.Exited())
		}
		previous = factory(projectDir)
		return previous
	})
	t.Cleanup(func() { require.NoError(t, worker.Close()) })

	require.NoError(t, worker.run(t.TempDir(), workerTestOptions(StableAudio3Medium, "one.flac"), approveSwitch))
	require.NoError(t, worker.run(t.TempDir(), workerTestOptions(StableAudio3Medium, "two.flac"), approveSwitch))
	require.Equal(t, 1, starts, "same model should reuse its worker process")

	denied := fmt.Errorf("denied")
	base := workerTestOptions(StableAudio3MediumBase, "base.flac")
	require.ErrorIs(t, worker.run(t.TempDir(), base, func() error { return denied }), denied)
	require.Equal(t, StableAudio3Medium, worker.CurrentModel())
	require.Equal(t, 1, starts)
	require.NoError(t, worker.run(t.TempDir(), base, approveSwitch))
	require.Equal(t, 2, starts, "changing checkpoints should restart the worker")
	require.Equal(t, StableAudio3MediumBase, worker.CurrentModel())
	require.NoError(t, worker.run(t.TempDir(), workerTestOptions(StableAudio3MediumBase, "base-again.flac"), approveSwitch))
	require.Equal(t, 2, starts, "base requests should also reuse their worker")

	require.NoError(t, worker.run(t.TempDir(), workerTestOptions(StableAudio3Medium, "tuned-again.flac"), approveSwitch))
	require.Equal(t, 3, starts, "switching back must release the base worker")
	require.Equal(t, StableAudio3Medium, worker.CurrentModel())
}

func TestStableAudio3WorkerDropsFailedProcess(t *testing.T) {
	starts := 0
	var proc *exec.Cmd
	worker := newStableAudio3Worker(func(dir string) *exec.Cmd {
		proc = helperWorkerFactory(&starts)(dir)
		return proc
	})
	t.Cleanup(func() { require.NoError(t, worker.Close()) })

	err := worker.run(t.TempDir(), workerTestOptions(StableAudio3Medium, "fail.flac"), approveSwitch)
	require.Error(t, err)
	require.True(t, strings.Contains(err.Error(), "synthetic failure"))
	require.NotNil(t, proc.ProcessState)
	require.Empty(t, worker.CurrentModel())

	require.NoError(t, worker.run(t.TempDir(), workerTestOptions(StableAudio3Medium, "recovered.flac"), approveSwitch))
	require.Equal(t, 2, starts, "the request after a failure should get a fresh process")
}

func TestStableAudioOpenWorkerHelper(t *testing.T) {
	if os.Getenv("SLUGBOT_SAO_WORKER_HELPER") != "1" {
		return
	}
	scanner := bufio.NewScanner(os.Stdin)
	for scanner.Scan() {
		var argv []string
		if json.Unmarshal(scanner.Bytes(), &argv) != nil || len(argv) != 2 || argv[0] != "--prompt" {
			os.Exit(2)
		}
		fmt.Println("__SLUGBOT_SAO_RESPONSE__" + `{"ok":true}`)
	}
	if scanner.Err() != nil {
		os.Exit(3)
	}
	os.Exit(0)
}

func TestStableAudioOpenReusesWorkerAndSharesResidency(t *testing.T) {
	original := persistentStableAudioOpenWorker
	var openProcesses []*exec.Cmd
	openWorker := newStableAudioOpenWorker(func(projectDir string) *exec.Cmd {
		require.Equal(t, stableAudioOpenProjectDir, projectDir)
		cmd := exec.Command(os.Args[0], "-test.run=^TestStableAudioOpenWorkerHelper$")
		cmd.Env = append(os.Environ(), "SLUGBOT_SAO_WORKER_HELPER=1", "GORACE=atexit_sleep_ms=0")
		openProcesses = append(openProcesses, cmd)
		return cmd
	})
	persistentStableAudioOpenWorker = openWorker
	t.Cleanup(func() {
		persistentStableAudioOpenWorker = original
		require.NoError(t, openWorker.Close())
	})

	starts := 0
	var audio3Process *exec.Cmd
	audio3Worker := newStableAudio3Worker(func(dir string) *exec.Cmd {
		require.NotNil(t, openProcesses[0].ProcessState, "Open 1.0 must exit before Stable Audio 3 starts")
		audio3Process = helperWorkerFactory(&starts)(dir)
		return audio3Process
	})
	t.Cleanup(func() { require.NoError(t, audio3Worker.Close()) })

	require.NoError(t, runStableAudioOpen([]string{"--prompt", "first prompt"}, false, approveSwitch))
	require.NoError(t, runStableAudioOpen([]string{"--prompt", "second prompt"}, false, approveSwitch))
	require.Len(t, openProcesses, 1)
	require.NoError(t, audio3Worker.run(t.TempDir(), workerTestOptions(StableAudio3Medium, "medium.flac"), approveSwitch))
	require.NoError(t, runStableAudioOpen([]string{"--prompt", "switch back"}, false, approveSwitch))
	require.NotNil(t, audio3Process.ProcessState, "Stable Audio 3 must exit before Open 1.0 starts")
	require.Len(t, openProcesses, 2)
	require.NoError(t, modelexec.Models.RunTransient(approveSwitch, func() error {
		require.NotNil(t, openProcesses[1].ProcessState, "Open 1.0 must exit before a one-shot job starts")
		return nil
	}))
}
