package audio

import (
	"os/exec"

	modelexec "slugbot/internal/exec"
)

const stableAudio3WorkerResponsePrefix = "__SLUGBOT_SA3_RESPONSE__"

type stableAudio3WorkerRequest struct {
	Model          StableAudio3Variant        `json:"model"`
	Prompt         []string                   `json:"prompt"`
	NegativePrompt []string                   `json:"negative_prompt"`
	Output         string                     `json:"output"`
	Length         float64                    `json:"length"`
	Steps          int64                      `json:"steps"`
	CFGScale       float64                    `json:"cfg_scale"`
	APGScale       float64                    `json:"apg_scale"`
	InitNoiseLevel float64                    `json:"init_noise_level"`
	Seed           int64                      `json:"seed"`
	InitAudio      string                     `json:"init_audio,omitempty"`
	InpaintAudio   string                     `json:"inpaint_audio,omitempty"`
	InpaintStart   *float64                   `json:"inpaint_start,omitempty"`
	InpaintEnd     *float64                   `json:"inpaint_end,omitempty"`
	ProgressFile   string                     `json:"progress_file,omitempty"`
	NeuronOffsets  []stableAudio3NeuronOffset `json:"neuron_offsets,omitempty"`
	NeuronDeltas   bool                       `json:"neuron_deltas,omitempty"`
}

type stableAudio3Worker struct {
	*modelexec.PythonWorker[StableAudio3Variant]
}

func newStableAudio3Worker(factory func(projectDir string) *exec.Cmd) *stableAudio3Worker {
	return &stableAudio3Worker{
		PythonWorker: modelexec.NewPythonWorker[StableAudio3Variant]("Stable Audio 3", stableAudio3WorkerResponsePrefix, factory),
	}
}

var persistentStableAudio3Worker = newStableAudio3Worker(modelexec.PythonWorkerCommand)

func (w *stableAudio3Worker) run(projectDir string, opts stableAudio3RunOptions, confirm modelexec.ConfirmSwitch) error {
	return w.RunModel(projectDir, opts.Variant, stableAudio3WorkerRequestFromOptions(opts), confirm)
}

func stableAudio3WorkerRequestFromOptions(opts stableAudio3RunOptions) stableAudio3WorkerRequest {
	prompts := opts.PositivePrompts
	if len(prompts) == 0 && opts.Prompt != "" {
		prompts = []string{opts.Prompt}
	}
	negativePrompts := opts.NegativePrompts
	if len(negativePrompts) == 0 && opts.NegativePrompt != "" {
		negativePrompts = []string{opts.NegativePrompt}
	}
	request := stableAudio3WorkerRequest{
		Model:          opts.Variant,
		Prompt:         prompts,
		NegativePrompt: negativePrompts,
		Output:         opts.OutputFile,
		Length:         opts.Length,
		Steps:          opts.Steps,
		CFGScale:       opts.Strength,
		APGScale:       opts.APG,
		InitNoiseLevel: opts.Amount,
		Seed:           opts.Seed,
		InitAudio:      opts.InitAudioPath,
		InpaintAudio:   opts.InpaintAudioPath,
		ProgressFile:   opts.ProgressFile,
		NeuronOffsets:  opts.NeuronOffsets,
		NeuronDeltas:   opts.NeuronDeltas,
	}
	if opts.InpaintAudioPath != "" {
		request.InpaintStart = &opts.InpaintStart
		request.InpaintEnd = &opts.InpaintEnd
	}
	return request
}
