package audio

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"

	"slugbot/internal/commands"
	"slugbot/internal/commands/traits"
	"slugbot/internal/discord"
)

type StableAudio3ModCommand struct {
	commands.Command
	traits.Promptable
}

// SA3 Medium's diffusion config has depth=24, embed_dim=1536, and ff mult=4.
// These describe the feed-forward channels before the output projection.
const (
	stableAudio3ModLayers      = 24
	stableAudio3ModActivations = 1536 * 4
)

func (c *StableAudio3ModCommand) Usage() string {
	return "`.saudio3mod info` — layer and activation counts\n" +
		stableAudio3ModRandomHelp
}

const stableAudio3ModRandomHelp = "```\n" +
	".saudio3mod r|rand|random <layers> <neurons> <generations> <prompt> [options]\n\n" +
	"Arguments:\n" +
	"  layers        Comma-separated layer numbers, 0–23 (e.g. 1,14).\n" +
	"  neurons       Number of neurons per layer, 1–6144.\n" +
	"  generations   Number of clips to generate, at least 1.\n" +
	"  prompt        Audio description.\n\n" +
	"Options:\n" +
	"  --deltas, -d    Modify activation changes; gains uniform in [-1, 1].\n" +
	"  --base, -b      Use the base model (50 steps); default tuned (8 steps).\n" +
	"  --strength, -s N  CFG guidance; default 3 (tuned), 7 (base).\n" +
	"  --seed, -S N    Audio seed; default random.\n" +
	"  --length, -l S  Seconds per clip; default 30, maximum 380.\n" +
	"  --extend, -e S  Append S seconds to attached/replied audio; no --length.\n" +
	"                  Each clip extends the same source; maximum 380s total.\n\n" +
	"Things you probably don't care about:\n" +
	"  --mindist D     Spacing floor; default 1 (deltas: 0), 0 disables.\n" +
	"                  Rerolls within max(D, previous magnitude / 6).\n" +
	"```\n\n" +
	"this performs 3 generations by modifying 2 neurons in layers 1 and 14, using the prompt \"metallic drum loop\"\n\n" +
	"`.saudio3mod random 1,14 2 3 --seed 1234 metallic drum loop`"

func (c *StableAudio3ModCommand) RandomHelpRequested() bool {
	if c.Message == nil || c.Message.Message == nil {
		return false
	}
	parts := strings.Fields(c.Message.Content)
	return len(parts) == 3 &&
		(parts[1] == "r" || parts[1] == "rand" || parts[1] == "random") &&
		(parts[2] == "--help" || parts[2] == "-h")
}

type stableAudio3NeuronOffset struct {
	Layer  int     `json:"layer"`
	Neuron int     `json:"neuron"`
	Offset float64 `json:"offset"`
}

type stableAudio3ModParams struct {
	Layers          []int
	NeuronsPerLayer int
	Generations     int
	Prompt          string
	Base            bool
	Deltas          bool
	Strength        float64
	StrengthSet     bool
	Seed            int64
	Length          float64
	ExtendLength    float64
	ExtendSet       bool
	MinDistance     float64
}

// args starts with the subcommand. Supported flags are consumed from the prompt.
func parseStableAudio3ModArgs(args []string) (*stableAudio3ModParams, error) {
	if len(args) < 5 {
		return nil, fmt.Errorf("expected r|rand|random <layers> <neurons per layer> <generations> <prompt>")
	}
	switch args[0] {
	case "r", "rand", "random":
	default:
		return nil, fmt.Errorf("unknown subcommand %q", args[0])
	}
	p := &stableAudio3ModParams{Seed: -1, Length: 30, MinDistance: 1}
	seen := make(map[int]bool)
	for _, word := range strings.Split(args[1], ",") {
		layer, err := strconv.Atoi(word)
		if err != nil || layer < 0 || layer >= stableAudio3ModLayers {
			return nil, fmt.Errorf("invalid layer %q (use comma-separated numbers from 0 to 23)", word)
		}
		if seen[layer] {
			return nil, fmt.Errorf("duplicate layer %d", layer)
		}
		seen[layer] = true
		p.Layers = append(p.Layers, layer)
	}
	var err error
	p.NeuronsPerLayer, err = strconv.Atoi(args[2])
	if err != nil || p.NeuronsPerLayer < 1 || p.NeuronsPerLayer > stableAudio3ModActivations {
		return nil, fmt.Errorf("neurons per layer must be an integer from 1 to %d", stableAudio3ModActivations)
	}
	p.Generations, err = strconv.Atoi(args[3])
	if err != nil || p.Generations < 1 {
		return nil, fmt.Errorf("number of generations must be a positive integer")
	}
	var prompt []string
	minDistanceSet := false
	lengthSet := false
	for i := 4; i < len(args); i++ {
		switch args[i] {
		case "--deltas", "-d":
			p.Deltas = true
		case "--base", "-b":
			p.Base = true
		case "--strength", "-s":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --strength")
			}
			i++
			p.Strength, err = strconv.ParseFloat(args[i], 64)
			if err != nil || math.IsNaN(p.Strength) || math.IsInf(p.Strength, 0) {
				return nil, fmt.Errorf("invalid strength %q (must be a finite number)", args[i])
			}
			p.StrengthSet = true
		case "--seed", "-S":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --seed")
			}
			i++
			p.Seed, err = strconv.ParseInt(args[i], 10, 64)
			if err != nil || p.Seed < 0 {
				return nil, fmt.Errorf("invalid seed %q (must be a non-negative integer)", args[i])
			}
		case "--length", "-l":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --length")
			}
			i++
			p.Length, err = strconv.ParseFloat(args[i], 64)
			if err != nil || p.Length <= 0 || math.IsNaN(p.Length) || math.IsInf(p.Length, 0) {
				return nil, fmt.Errorf("invalid length %q (must be positive seconds)", args[i])
			}
			lengthSet = true
		case "--extend", "-e":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --extend (seconds to add, e.g. --extend 30)")
			}
			i++
			p.ExtendLength, err = strconv.ParseFloat(args[i], 64)
			if err != nil || p.ExtendLength <= 0 || math.IsNaN(p.ExtendLength) || math.IsInf(p.ExtendLength, 0) {
				return nil, fmt.Errorf("invalid extend amount %q (must be positive seconds)", args[i])
			}
			p.ExtendSet = true
		case "-m", "--min", "--mindist", "--mindistance":
			if i+1 >= len(args) {
				return nil, fmt.Errorf("missing value for --min")
			}
			i++
			p.MinDistance, err = strconv.ParseFloat(args[i], 64)
			if err != nil || p.MinDistance < 0 || math.IsNaN(p.MinDistance) || math.IsInf(p.MinDistance, 0) {
				return nil, fmt.Errorf("invalid minimum distance %q (must be a non-negative number)", args[i])
			}
			minDistanceSet = true
		default:
			prompt = append(prompt, args[i])
		}
	}
	if p.Deltas && !minDistanceSet {
		p.MinDistance = 0
	}
	if p.ExtendSet && lengthSet {
		return nil, fmt.Errorf("--length cannot be used with --extend (each specifies its own length)")
	}
	p.Length = math.Min(p.Length, stableAudio3MaxLength("medium"))
	p.Prompt = strings.Join(prompt, " ")
	if p.Prompt == "" {
		return nil, fmt.Errorf("prompt is empty")
	}
	return p, nil
}

func randomStableAudio3Offsets(p *stableAudio3ModParams, rng *rand.Rand) []stableAudio3NeuronOffset {
	offsets := make([]stableAudio3NeuronOffset, 0, len(p.Layers)*p.NeuronsPerLayer)
	for _, layer := range p.Layers {
		neurons := rng.Perm(stableAudio3ModActivations)[:p.NeuronsPerLayer]
		sort.Ints(neurons)
		for _, neuron := range neurons {
			offset := randomStableAudio3OffsetAmount(rng, p.Deltas)
			offsets = append(offsets, stableAudio3NeuronOffset{Layer: layer, Neuron: neuron, Offset: offset})
		}
	}
	return offsets
}

func randomStableAudio3OffsetAmount(rng *rand.Rand, deltas bool) float64 {
	// Keep the displayed configuration exact and compact.
	if deltas {
		return math.Round((2*rng.Float64()-1)*10000) / 10000
	}
	offset := math.Round(math.Pow(10, -1+3*rng.Float64())*10000) / 10000
	if rng.Intn(2) == 0 {
		offset = -offset
	}
	return offset
}

func rerandomizeStableAudio3Amounts(offsets []stableAudio3NeuronOffset, rng *rand.Rand, deltas bool) []stableAudio3NeuronOffset {
	next := slices.Clone(offsets)
	for i := range next {
		next[i].Offset = randomStableAudio3OffsetAmount(rng, deltas)
	}
	return next
}

// Every vector in a batch uses the same ordered layer/neuron coordinates.
func stableAudio3OffsetsSeparated(candidate []stableAudio3NeuronOffset, previous [][]stableAudio3NeuronOffset, minimum float64) bool {
	if minimum == 0 {
		return true
	}
	for _, vector := range previous {
		magnitude, distance := 0.0, 0.0
		for i, offset := range vector {
			magnitude = math.Hypot(magnitude, offset.Offset)
			distance = math.Hypot(distance, candidate[i].Offset-offset.Offset)
		}
		if distance < math.Max(minimum, magnitude/6) {
			return false
		}
	}
	return true
}

func sampleSeparatedStableAudio3Offsets(candidate []stableAudio3NeuronOffset, previous [][]stableAudio3NeuronOffset, minimum float64, rng *rand.Rand, deltas bool) ([]stableAudio3NeuronOffset, error) {
	const maxAttempts = 1000
	for attempt := 0; attempt < maxAttempts; attempt++ {
		if attempt > 0 {
			candidate = rerandomizeStableAudio3Amounts(candidate, rng, deltas)
		}
		if stableAudio3OffsetsSeparated(candidate, previous, minimum) {
			return candidate, nil
		}
	}
	return nil, fmt.Errorf("could not find offsets far enough from earlier vectors after %d attempts; lower --mindist or request fewer generations", maxAttempts)
}

func planStableAudio3ModRuns(p *stableAudio3ModParams, rng *rand.Rand) ([]stableAudio3RunOptions, error) {
	// Match normal .saudio3 defaults for the selected checkpoint.
	variant, steps, strength := StableAudio3Medium, int64(8), 3.0
	if p.Base {
		variant, steps, strength = StableAudio3MediumBase, 50, 7.0
	}
	if p.StrengthSet {
		strength = p.Strength
	}
	offsets := randomStableAudio3Offsets(p, rng)
	var runs []stableAudio3RunOptions
	var previous [][]stableAudio3NeuronOffset
	for i := 0; i < p.Generations; i++ {
		if i > 0 {
			offsets = rerandomizeStableAudio3Amounts(offsets, rng, p.Deltas)
		}
		var err error
		offsets, err = sampleSeparatedStableAudio3Offsets(offsets, previous, p.MinDistance, rng, p.Deltas)
		if err != nil {
			return nil, fmt.Errorf("generation %d/%d: %w", i+1, p.Generations, err)
		}
		previous = append(previous, offsets)
		seed := p.Seed
		if seed < 0 {
			seed = rand.Int63n(1 << 31)
		}
		// Freeze the exact request before publishing it.
		runs = append(runs, stableAudio3RunOptions{
			Variant: variant, Prompt: p.Prompt,
			Length: p.Length, Steps: steps, Strength: strength, APG: 1, Amount: 0.45,
			Seed: seed, NeuronOffsets: offsets, NeuronDeltas: p.Deltas,
			OutputFile: filepath.Join("saudio3mod", fmt.Sprintf("%02d.flac", i+1)),
		})
	}
	return runs, nil
}

func extendStableAudio3ModRuns(runs []stableAudio3RunOptions, inputAudioPath string, inputDuration, extendLength float64) error {
	if inputAudioPath == "" {
		return fmt.Errorf("--extend requires an attached or replied-to audio file")
	}
	if inputDuration <= 0 || math.IsNaN(inputDuration) || math.IsInf(inputDuration, 0) {
		return fmt.Errorf("invalid input audio duration")
	}
	maxLength := stableAudio3MaxLength("medium")
	targetLength := math.Min(inputDuration+extendLength, maxLength)
	if targetLength <= inputDuration {
		return fmt.Errorf("input audio (%.1fs) already at or above medium max %.1fs; nothing to extend", inputDuration, maxLength)
	}
	for i := range runs {
		runs[i].Length = targetLength
		runs[i].InpaintAudioPath = inputAudioPath
		runs[i].InpaintStart = inputDuration
		runs[i].InpaintEnd = targetLength
	}
	return nil
}

func stableAudio3ModBatchConfig(runs []stableAudio3RunOptions) (caption, fullConfig string) {
	if len(runs) == 0 {
		return "", ""
	}
	var table strings.Builder
	if runs[0].NeuronDeltas {
		table.WriteString("Delta gains\n")
	}
	w := tabwriter.NewWriter(&table, 0, 0, 2, ' ', 0)
	fmt.Fprint(w, "File")
	for _, run := range runs {
		fmt.Fprintf(w, "\t%s", filepath.Base(run.OutputFile))
	}
	fmt.Fprintln(w)
	fmt.Fprint(w, "Seed")
	for _, run := range runs {
		fmt.Fprintf(w, "\t%d", run.Seed)
	}
	fmt.Fprintln(w)
	for i, offset := range runs[0].NeuronOffsets {
		fmt.Fprintf(w, "L%d:N%d", offset.Layer, offset.Neuron)
		for _, run := range runs {
			fmt.Fprintf(w, "\t%+.4f", run.NeuronOffsets[i].Offset)
		}
		fmt.Fprintln(w)
	}
	w.Flush()
	// Keep the first message short too; attach larger tables instead of previewing them.
	if len(runs) > 6 || len(runs[0].NeuronOffsets) > 4 || table.Len() > 1000 {
		return fmt.Sprintf("Config for %d generations.", len(runs)), table.String()
	}
	return "```\n" + table.String() + "```", ""
}

func (c *StableAudio3ModCommand) sendBatchConfig(runs []stableAudio3RunOptions) error {
	caption, fullConfig := stableAudio3ModBatchConfig(runs)
	if fullConfig != "" {
		return c.ReplyAttachment(caption, "config.txt", strings.NewReader(fullConfig))
	}
	return c.Reply(caption)
}

func (c *StableAudio3ModCommand) Validate() error {
	if c.Session == nil || c.Message == nil || c.Message.Message == nil {
		return fmt.Errorf("invalid session or message")
	}
	parts := strings.Fields(c.Message.Content)
	if c.RandomHelpRequested() || len(parts) <= 1 || (len(parts) == 2 && (parts[1] == "info" || parts[1] == "--help" || parts[1] == "-h")) {
		return nil
	}
	p, err := parseStableAudio3ModArgs(parts[1:])
	if err == nil {
		c.SetPrompt(p.Prompt)
	}
	return err
}

func (c *StableAudio3ModCommand) Apply() error {
	if err := c.Validate(); err != nil {
		return err
	}
	if c.RandomHelpRequested() {
		return c.Reply(stableAudio3ModRandomHelp)
	}

	parts := strings.Fields(c.Message.Content)
	if len(parts) > 1 && (parts[1] == "r" || parts[1] == "rand" || parts[1] == "random") {
		p, err := parseStableAudio3ModArgs(parts[1:])
		if err != nil {
			return err
		}
		return c.applyRandom(p)
	}
	if len(parts) != 2 || parts[1] != "info" {
		return c.Reply(c.Usage())
	}

	var body strings.Builder
	fmt.Fprintf(&body, "Stable Audio 3 Medium: %d transformer layers\nFeed-forward activations.\n```\n", stableAudio3ModLayers)
	fmt.Fprintf(&body, "%-7s %11s\n", "Layer", "Activations")
	for layer := 0; layer < stableAudio3ModLayers; layer++ {
		fmt.Fprintf(&body, "L%-6d %11d\n", layer, stableAudio3ModActivations)
	}
	body.WriteString("```")

	return c.Reply(body.String())
}

func (c *StableAudio3ModCommand) applyRandom(p *stableAudio3ModParams) error {
	// --seed controls audio noise only, never neuron selection or offsets.
	rng := rand.New(rand.NewSource(rand.Int63()))
	runs, err := planStableAudio3ModRuns(p, rng)
	if err != nil {
		return err
	}

	if p.ExtendSet {
		inputAudioPath, err := downloadStableAudio3Input(c.Session, c.Message)
		if err != nil {
			return err
		}
		if inputAudioPath == "" {
			return fmt.Errorf("--extend requires an attached or replied-to audio file")
		}
		defer os.Remove(inputAudioPath)
		inputDuration, err := probeAudioDuration(inputAudioPath)
		if err != nil {
			return fmt.Errorf("failed to probe input audio duration: %w", err)
		}
		if err := extendStableAudio3ModRuns(runs, inputAudioPath, inputDuration, p.ExtendLength); err != nil {
			return err
		}
	}

	const projectDir = "./pyproject/stable-audio-3-medium"
	outDir := filepath.Join(projectDir, "saudio3mod")
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return err
	}
	fp, err := c.StartProgress(fmt.Sprintf("Generating %d clips...", p.Generations))
	if err != nil {
		return err
	}
	defer fp.Stop()

	for i, opts := range runs {
		opts.ProgressFile = fp.FilePath
		name := filepath.Base(opts.OutputFile)
		if err := fp.Update(fmt.Sprintf("Generating clip %d/%d (seed %d)...", i+1, p.Generations, opts.Seed)); err != nil {
			return err
		}
		if err := runStableAudio3Generate(projectDir, opts, c.ConfirmModelSwitch); err != nil {
			return fmt.Errorf("generation %d/%d failed: %w", i+1, p.Generations, err)
		}
		// An unconfirmed batch should leave no config reply behind.
		if i == 0 {
			if err := c.sendBatchConfig(runs); err != nil {
				return err
			}
		}
		path := filepath.Join(outDir, name)
		if stat, err := os.Stat(path); err != nil {
			return err
		} else if stat.Size() > discord.UploadLimitBytes(c.Session, c.Message.GuildID) {
			path, name, err = transcodeFLACToOpus(path, name)
			if err != nil {
				return err
			}
		}
		err = c.ReplyFile(path, name)
		if err != nil && isPayloadTooLarge(err) && strings.HasSuffix(path, ".flac") {
			path, name, err = transcodeFLACToOpus(path, name)
			if err == nil {
				err = c.ReplyFile(path, name)
			}
		}
		if err != nil {
			return err
		}
	}
	return nil
}
