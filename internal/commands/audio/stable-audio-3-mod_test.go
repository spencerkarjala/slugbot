package audio

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/bwmarrin/discordgo"
	"github.com/stretchr/testify/require"
)

func TestStableAudio3ModPromptAndFlagParsing(t *testing.T) {
	for _, alias := range []string{"r", "rand", "random"} {
		for _, tail := range []string{
			"--length 10.5 --seed 42 808 drums",
			"808 --seed 42 --length 10.5 drums",
			"808 drums --seed 42 --length 10.5",
			"808 -l 10.5 drums -S 42",
		} {
			t.Run(alias+"/"+tail, func(t *testing.T) {
				p, err := parseStableAudio3ModArgs(strings.Fields(alias + " 0,14,23 2 3 " + tail))
				require.NoError(t, err)
				require.Equal(t, []int{0, 14, 23}, p.Layers)
				require.Equal(t, 2, p.NeuronsPerLayer)
				require.Equal(t, 3, p.Generations)
				require.Equal(t, int64(42), p.Seed)
				require.Equal(t, 10.5, p.Length)
				require.Equal(t, 1.0, p.MinDistance)
				require.Equal(t, "808 drums", p.Prompt)
			})
		}
	}

	p, err := parseStableAudio3ModArgs(strings.Fields("r 1 2 3 808 --length 10 ++ drums -- vocals"))
	require.NoError(t, err)
	require.Equal(t, int64(-1), p.Seed)
	require.Equal(t, 10.0, p.Length)
	require.Equal(t, "808 ++ drums -- vocals", p.Prompt)
	p, err = parseStableAudio3ModArgs(strings.Fields("r 1 2 3 drums --seed 0"))
	require.NoError(t, err)
	require.Zero(t, p.Seed)
	require.Equal(t, 30.0, p.Length)
	p, err = parseStableAudio3ModArgs(strings.Fields("r 1 2 3 drums --length 500"))
	require.NoError(t, err)
	require.Equal(t, stableAudio3MaxLength("medium"), p.Length)
	p, err = parseStableAudio3ModArgs(strings.Fields("r 1 2 3 drums --length 10 -l 12.5"))
	require.NoError(t, err)
	require.Equal(t, 12.5, p.Length)
}

func TestStableAudio3ModStrengthParsing(t *testing.T) {
	for _, flag := range []string{"--strength", "-s"} {
		for _, tail := range []string{flag + " 4.5 drum loop", "drum " + flag + " 4.5 loop", "drum loop " + flag + " 4.5"} {
			p, err := parseStableAudio3ModArgs(strings.Fields("r 1,14 2 3 --seed 42 " + tail))
			require.NoError(t, err)
			require.True(t, p.StrengthSet)
			require.Equal(t, 4.5, p.Strength)
			require.Equal(t, "drum loop", p.Prompt)
			require.Equal(t, int64(42), p.Seed)
		}
		for _, value := range []string{"", "NaN", "+Inf", "-Inf", "nope"} {
			_, err := parseStableAudio3ModArgs(strings.Fields("r 1 1 1 drums " + flag + " " + value))
			require.Error(t, err)
		}
	}
}

func TestStableAudio3ModStrengthForLengthAndExtend(t *testing.T) {
	for _, mode := range []string{"--length 12.5", "--extend 12.5"} {
		for _, tc := range []struct {
			flags string
			want  float64
		}{
			{"", 3},
			{"--base", 7},
			{"--strength 4.5", 4.5},
			{"--strength 4.5 --base", 4.5},
			{"--base -s 5.5", 5.5},
			{"--deltas --strength 4.5", 4.5},
			{"--base --deltas -s 0", 0},
			{"--strength 4.5 -s 2", 2},
		} {
			t.Run(mode+"/"+tc.flags, func(t *testing.T) {
				p, err := parseStableAudio3ModArgs(strings.Fields("r 1,14 2 3 --seed 42 drums " + mode + " " + tc.flags))
				require.NoError(t, err)
				runs, err := planStableAudio3ModRuns(p, rand.New(rand.NewSource(42)))
				require.NoError(t, err)
				wantLength := 12.5
				if p.ExtendSet {
					require.NoError(t, extendStableAudio3ModRuns(runs, "/tmp/source.flac", 20, p.ExtendLength))
					wantLength = 32.5
				}
				require.Len(t, runs, 3)
				for _, run := range runs {
					data, err := json.Marshal(stableAudio3WorkerRequestFromOptions(run))
					require.NoError(t, err)
					var request stableAudio3WorkerRequest
					require.NoError(t, json.Unmarshal(data, &request))
					require.Equal(t, tc.want, request.CFGScale)
					require.Equal(t, wantLength, request.Length)
					require.Equal(t, []string{"drums"}, request.Prompt)
					require.Equal(t, int64(42), request.Seed)
					require.Equal(t, p.Deltas, request.NeuronDeltas)
					if p.ExtendSet {
						require.Equal(t, "/tmp/source.flac", request.InpaintAudio)
						require.Equal(t, 20.0, *request.InpaintStart)
						require.Equal(t, wantLength, *request.InpaintEnd)
					}
				}
			})
		}
	}
}

func TestStableAudio3ModMinimumDistanceParsing(t *testing.T) {
	for _, flag := range []string{"-m", "--min", "--mindist", "--mindistance"} {
		for _, tail := range []string{flag + " 2.5 drum loop", "drum " + flag + " 2.5 loop", "drum loop " + flag + " 2.5"} {
			p, err := parseStableAudio3ModArgs(strings.Fields("r 1,14 2 3 " + tail))
			require.NoError(t, err)
			require.Equal(t, 2.5, p.MinDistance)
			require.Equal(t, "drum loop", p.Prompt)
		}
		for _, value := range []string{"", "-1", "NaN", "Inf", "nope"} {
			_, err := parseStableAudio3ModArgs(strings.Fields("r 1 1 1 drums " + flag + " " + value))
			require.Error(t, err)
		}
	}
	p, err := parseStableAudio3ModArgs(strings.Fields("r 1 1 1 --min 3 drums -m 0 --length 10 --seed 42"))
	require.NoError(t, err)
	require.Zero(t, p.MinDistance)
	require.Equal(t, 10.0, p.Length)
	require.Equal(t, int64(42), p.Seed)
	require.Equal(t, "drums", p.Prompt)
}

func TestStableAudio3ModExtendParsing(t *testing.T) {
	for _, flag := range []string{"--extend", "-e"} {
		for _, tail := range []string{flag + " 12.5 drum loop", "drum " + flag + " 12.5 loop", "drum loop " + flag + " 12.5"} {
			p, err := parseStableAudio3ModArgs(strings.Fields("r 1,14 2 3 --seed 42 " + tail))
			require.NoError(t, err)
			require.True(t, p.ExtendSet)
			require.Equal(t, 12.5, p.ExtendLength)
			require.Equal(t, "drum loop", p.Prompt)
			require.Equal(t, int64(42), p.Seed)
		}
		for _, value := range []string{"", "0", "-1", "NaN", "+Inf", "nope"} {
			_, err := parseStableAudio3ModArgs(strings.Fields("r 1 1 1 drums " + flag + " " + value))
			require.Error(t, err)
		}
	}
	for _, flags := range []string{"--extend 30 --length 60", "-l 60 -e 30"} {
		_, err := parseStableAudio3ModArgs(strings.Fields("r 1 1 1 drums " + flags))
		require.ErrorContains(t, err, "--length cannot be used with --extend")
	}
}

func TestStableAudio3ModExtendsSameSourceForEveryRun(t *testing.T) {
	for _, flags := range []string{"", "--base", "--deltas", "--base --deltas"} {
		for _, inputDuration := range []float64{20.5, 375} {
			p, err := parseStableAudio3ModArgs(strings.Fields("r 1,14 2 3 --extend 12.5 --seed 42 drums " + flags))
			require.NoError(t, err)
			runs, err := planStableAudio3ModRuns(p, rand.New(rand.NewSource(42)))
			require.NoError(t, err)
			before := slices.Clone(runs)
			require.NoError(t, extendStableAudio3ModRuns(runs, "/tmp/source.flac", inputDuration, p.ExtendLength))
			wantLength := 33.0
			if inputDuration == 375 {
				wantLength = 380
			}
			for i, run := range runs {
				data, err := json.Marshal(stableAudio3WorkerRequestFromOptions(run))
				require.NoError(t, err)
				var request stableAudio3WorkerRequest
				require.NoError(t, json.Unmarshal(data, &request))
				require.Equal(t, "/tmp/source.flac", request.InpaintAudio)
				require.Empty(t, request.InitAudio)
				require.Equal(t, inputDuration, *request.InpaintStart)
				require.Equal(t, wantLength, *request.InpaintEnd)
				require.Equal(t, wantLength, request.Length)
				require.Equal(t, before[i].NeuronOffsets, request.NeuronOffsets)
				require.Equal(t, before[i].NeuronDeltas, request.NeuronDeltas)
				require.Equal(t, before[i].Variant, request.Model)
				require.Equal(t, before[i].Seed, request.Seed)
			}
		}
	}
	for _, duration := range []float64{380, 400} {
		require.ErrorContains(t, extendStableAudio3ModRuns(nil, "source.flac", duration, 30), "nothing to extend")
	}
	for _, duration := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		require.ErrorContains(t, extendStableAudio3ModRuns(nil, "source.flac", duration, 30), "invalid input audio duration")
	}

	p, err := parseStableAudio3ModArgs(strings.Fields("r 1 1 1 drums --extend 30"))
	require.NoError(t, err)
	cmd := &StableAudio3ModCommand{}
	cmd.Message = &discordgo.MessageCreate{Message: &discordgo.Message{}}
	require.ErrorContains(t, cmd.applyRandom(p), "requires an attached or replied-to audio file")
}

type stableAudio3InputTransport func(*http.Request) (*http.Response, error)

func (f stableAudio3InputTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	return f(r)
}

func TestStableAudio3InputAttachmentAndReply(t *testing.T) {
	var requests []string
	client := &http.Client{Transport: stableAudio3InputTransport(func(r *http.Request) (*http.Response, error) {
		requests = append(requests, r.URL.Path)
		body := r.URL.Path
		if strings.HasSuffix(r.URL.Path, "/channels/channel/messages/source") {
			body = `{"attachments":[{"filename":"config.txt","url":"https://example.test/config"},{"filename":"02.FLAC","url":"https://example.test/replied"}]}`
		}
		return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}, nil
	})}
	previousClient := http.DefaultClient
	http.DefaultClient = client
	t.Cleanup(func() { http.DefaultClient = previousClient })
	session, err := discordgo.New("")
	require.NoError(t, err)
	session.Client = client
	message := &discordgo.MessageCreate{Message: &discordgo.Message{
		ChannelID: "channel", MessageReference: &discordgo.MessageReference{MessageID: "source"},
		Attachments: []*discordgo.MessageAttachment{
			{Filename: "config.txt", URL: "https://example.test/config"},
			{Filename: "01.flac", URL: "https://example.test/attached"},
		},
	}}
	for _, want := range []string{"/attached", "/replied"} {
		path, err := downloadStableAudio3Input(session, message)
		require.NoError(t, err)
		t.Cleanup(func() { os.Remove(path) })
		data, err := os.ReadFile(path)
		require.NoError(t, err)
		require.Equal(t, want, string(data))
		if want == "/attached" {
			require.Equal(t, []string{"/attached"}, requests, "direct attachment takes priority over the reply")
		}
		message.Attachments = nil
	}
	require.Len(t, requests, 3, "reply is fetched once, then its audio is downloaded")
}

func TestStableAudio3ModBaseSelection(t *testing.T) {
	for _, flag := range []string{"--base", "-b"} {
		for _, prompt := range []string{flag + " drum loop", "drum " + flag + " loop", "drum loop " + flag} {
			p, err := parseStableAudio3ModArgs(strings.Fields("r 1,14 2 3 --seed 42 --length 10 " + prompt))
			require.NoError(t, err)
			require.True(t, p.Base)
			require.Equal(t, "drum loop", p.Prompt)
			runs, err := planStableAudio3ModRuns(p, rand.New(rand.NewSource(42)))
			require.NoError(t, err)
			require.Len(t, runs, 3)
			for _, run := range runs {
				request := stableAudio3WorkerRequestFromOptions(run)
				require.Equal(t, StableAudio3MediumBase, request.Model)
				require.Equal(t, int64(50), request.Steps)
				require.Equal(t, 7.0, request.CFGScale)
				require.Equal(t, int64(42), request.Seed)
				require.Equal(t, 10.0, request.Length)
				require.Len(t, request.NeuronOffsets, 4)
			}
		}
	}
}

func TestStableAudio3ModDeltaMode(t *testing.T) {
	for _, flag := range []string{"--deltas", "-d"} {
		for _, prompt := range []string{flag + " drum loop", "drum " + flag + " loop", "drum loop " + flag} {
			p, err := parseStableAudio3ModArgs(strings.Fields("r 1 1 100 --base --seed 42 " + prompt))
			require.NoError(t, err)
			require.True(t, p.Deltas)
			require.True(t, p.Base)
			require.Zero(t, p.MinDistance)
			require.Equal(t, "drum loop", p.Prompt)
			runs, err := planStableAudio3ModRuns(p, rand.New(rand.NewSource(42)))
			require.NoError(t, err)
			require.Len(t, runs, 100, "default spacing must allow many samples in the small gain range")
			var bins [4]int
			for i, run := range runs {
				data, err := json.Marshal(stableAudio3WorkerRequestFromOptions(run))
				require.NoError(t, err)
				var request stableAudio3WorkerRequest
				require.NoError(t, json.Unmarshal(data, &request))
				require.True(t, request.NeuronDeltas)
				require.Equal(t, StableAudio3MediumBase, request.Model)
				require.Equal(t, int64(42), request.Seed)
				require.Equal(t, run.NeuronOffsets, request.NeuronOffsets)
				require.Len(t, request.NeuronOffsets, 1)
				offset := request.NeuronOffsets[0]
				require.Equal(t, runs[0].NeuronOffsets[0].Neuron, offset.Neuron)
				require.GreaterOrEqual(t, offset.Offset, -1.0)
				require.LessOrEqual(t, offset.Offset, 1.0)
				bins[min(int((offset.Offset+1)*2), 3)]++
				if i > 0 {
					require.NotEqual(t, runs[i-1].NeuronOffsets, run.NeuronOffsets)
				}
			}
			for _, count := range bins {
				require.Greater(t, count, 10, "uniform gains should cover the full range")
			}
			_, config := stableAudio3ModBatchConfig(runs)
			require.True(t, strings.HasPrefix(config, "Delta gains\n"))
			lines := strings.Split(strings.TrimSpace(config), "\n")
			values := strings.Fields(lines[3])
			for i, run := range runs {
				require.Equal(t, fmt.Sprintf("%+.4f", run.NeuronOffsets[0].Offset), values[i+1])
			}
		}
	}

	for _, flags := range []string{"--mindist 0.1 -d", "-d --mindist 0.1"} {
		p, err := parseStableAudio3ModArgs(strings.Fields("r 1 1 3 drums " + flags))
		require.NoError(t, err)
		require.Equal(t, 0.1, p.MinDistance)
	}
	first := []stableAudio3NeuronOffset{{Layer: 1, Neuron: 123, Offset: 0.5}}
	got, err := sampleSeparatedStableAudio3Offsets(first, [][]stableAudio3NeuronOffset{first}, 0.1, rand.New(rand.NewSource(42)), true)
	require.NoError(t, err)
	require.GreaterOrEqual(t, math.Abs(got[0].Offset-0.5), 0.1)
	require.GreaterOrEqual(t, got[0].Offset, -1.0)
	require.LessOrEqual(t, got[0].Offset, 1.0)
}

func TestStableAudio3ModVectorSpacing(t *testing.T) {
	vector := func(values ...float64) []stableAudio3NeuronOffset {
		result := make([]stableAudio3NeuronOffset, len(values))
		for i, value := range values {
			result[i] = stableAudio3NeuronOffset{Layer: i, Neuron: 123, Offset: value}
		}
		return result
	}
	for _, tc := range []struct {
		name      string
		candidate []stableAudio3NeuronOffset
		previous  [][]stableAudio3NeuronOffset
		minimum   float64
		accepted  bool
	}{
		{"first vector is not scaled", vector(0.1, -0.1), nil, 1, true},
		{"near zero uses floor", vector(0.2, -0.2), [][]stableAudio3NeuronOffset{vector(0.1, -0.1)}, 1, false},
		{"floor boundary accepted", vector(1.1, -0.1), [][]stableAudio3NeuronOffset{vector(0.1, -0.1)}, 1, true},
		{"large vector uses relative radius", vector(36, 57), [][]stableAudio3NeuronOffset{vector(36, 48)}, 1, false},
		{"relative boundary accepted", vector(42, 56), [][]stableAudio3NeuronOffset{vector(36, 48)}, 1, true},
		{"all coordinates contribute", vector(13.5, 1.5), [][]stableAudio3NeuronOffset{vector(12, 0)}, 1, true},
		{"equal magnitudes different directions", vector(-12, 0), [][]stableAudio3NeuronOffset{vector(12, 0)}, 1, true},
		{"checks older vectors too", vector(12.5, 0), [][]stableAudio3NeuronOffset{vector(12, 0), vector(0, 12)}, 1, false},
		{"custom floor", vector(3, 0.1), [][]stableAudio3NeuronOffset{vector(0.1, 0.1)}, 5, false},
		{"disabled", vector(12, 0), [][]stableAudio3NeuronOffset{vector(12, 0)}, 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			require.Equal(t, tc.accepted, stableAudio3OffsetsSeparated(tc.candidate, tc.previous, tc.minimum))
		})
	}
}

func TestStableAudio3ModRerollsCloseVectors(t *testing.T) {
	first := []stableAudio3NeuronOffset{{Layer: 1, Neuron: 123, Offset: 0.3}, {Layer: 14, Neuron: 432, Offset: -0.4}}
	snapshot := slices.Clone(first)
	history := [][]stableAudio3NeuronOffset{first}
	rng := rand.New(rand.NewSource(42))
	for i := 0; i < 8; i++ {
		// Deliberately propose a previously used vector to force a reroll.
		got, err := sampleSeparatedStableAudio3Offsets(first, history, 1, rng, false)
		require.NoError(t, err)
		for j, offset := range got {
			require.Equal(t, first[j].Layer, offset.Layer)
			require.Equal(t, first[j].Neuron, offset.Neuron)
			require.GreaterOrEqual(t, math.Abs(offset.Offset), 0.1)
			require.LessOrEqual(t, math.Abs(offset.Offset), 100.0)
		}
		for _, previous := range history {
			distance := math.Hypot(got[0].Offset-previous[0].Offset, got[1].Offset-previous[1].Offset)
			radius := math.Max(1, math.Hypot(previous[0].Offset, previous[1].Offset)/6)
			require.GreaterOrEqual(t, distance, radius)
		}
		history = append(history, got)
	}
	require.Equal(t, snapshot, first, "rerolling must not change earlier vectors")
	accepted, err := sampleSeparatedStableAudio3Offsets(first, nil, 1, rng, false)
	require.NoError(t, err)
	require.Equal(t, first, accepted, "first sample retains its original amounts")

	// All samples lie within 100 of zero, so a 300-unit exclusion is impossible.
	_, err = sampleSeparatedStableAudio3Offsets(first, [][]stableAudio3NeuronOffset{first}, 300, rng, false)
	require.ErrorContains(t, err, "1000 attempts")
}

func TestStableAudio3ModRejectsInvalidArguments(t *testing.T) {
	for _, command := range []string{
		"r", "r 1 2 3", "other 1 2 3 drums",
		"r -1 2 3 drums", "r 24 2 3 drums", "r 1, 2 3 drums", "r 1,1 2 3 drums",
		"r 1 0 3 drums", "r 1 6145 3 drums", "r 1 1.5 3 drums",
		"r 1 2 0 drums", "r 1 2 -1 drums", "r 1 2 three drums",
		"r --seed 42 1 2 3 drums", "r 1 --seed 42 2 3 drums", "r 1 2 --seed 42 3 drums",
		"r 1 2 3 drums --seed", "r 1 2 3 drums --seed nope", "r 1 2 3 drums --seed -1",
		"r 1 2 3 --seed 42",
		"r 1 2 3 drums --length", "r 1 2 3 drums --length nope",
		"r 1 2 3 drums --length 0", "r 1 2 3 drums -l -1",
		"r 1 2 3 drums --length NaN", "r 1 2 3 drums --length +Inf",
		"r 1 2 3 --length 10", "r 1 --length 10 2 3 drums",
		"r 1 2 3 --base", "r --base 1 2 3 drums", "r 1 2 -b 3 drums",
		"r 1 2 3 --deltas", "r --deltas 1 2 3 drums", "r 1 2 -d 3 drums",
	} {
		t.Run(command, func(t *testing.T) {
			_, err := parseStableAudio3ModArgs(strings.Fields(command))
			require.Error(t, err)
		})
	}
}

func TestStableAudio3ModRandomConfiguration(t *testing.T) {
	p := &stableAudio3ModParams{Layers: []int{1, 14}, NeuronsPerLayer: 128}
	offsets := randomStableAudio3Offsets(p, rand.New(rand.NewSource(42)))
	require.Equal(t, offsets, randomStableAudio3Offsets(p, rand.New(rand.NewSource(42))))
	require.NotEqual(t, offsets, randomStableAudio3Offsets(p, rand.New(rand.NewSource(43))))
	require.Len(t, offsets, 256)
	seen := make(map[[2]int]bool)
	layers := make(map[int]int)
	var decades [3]int
	negativeCount := 0
	for _, v := range offsets {
		key := [2]int{v.Layer, v.Neuron}
		require.False(t, seen[key], "neurons must be sampled without replacement")
		seen[key] = true
		layers[v.Layer]++
		require.GreaterOrEqual(t, v.Neuron, 0)
		require.Less(t, v.Neuron, 6144)
		magnitude := math.Abs(v.Offset)
		require.GreaterOrEqual(t, magnitude, 0.1)
		require.LessOrEqual(t, magnitude, 100.0)
		if v.Offset < 0 {
			negativeCount++
		}
		switch {
		case magnitude < 1:
			decades[0]++
		case magnitude < 10:
			decades[1]++
		default:
			decades[2]++
		}
	}
	require.Equal(t, map[int]int{1: 128, 14: 128}, layers)
	require.Greater(t, negativeCount, 80)
	require.Less(t, negativeCount, 176)
	for _, count := range decades {
		require.Greater(t, count, 40, "log-uniform sampling should cover each decade")
	}
}

func TestStableAudio3ModConfigAndWorkerPayload(t *testing.T) {
	offsets := []stableAudio3NeuronOffset{{Layer: 1, Neuron: 123, Offset: 0.1}, {Layer: 1, Neuron: 432, Offset: -100}}
	opts := workerTestOptions(StableAudio3Medium, "saudio3mod/01.flac")
	opts.NeuronOffsets = offsets
	caption, fullConfig := stableAudio3ModBatchConfig([]stableAudio3RunOptions{opts})
	lines := strings.Split(caption, "\n")
	require.Len(t, lines, 6)
	require.Equal(t, "```", lines[0])
	require.Equal(t, []string{"File", "01.flac"}, strings.Fields(lines[1]))
	require.Equal(t, []string{"Seed", "42"}, strings.Fields(lines[2]))
	require.Equal(t, []string{"L1:N123", "+0.1000"}, strings.Fields(lines[3]))
	require.Equal(t, []string{"L1:N432", "-100.0000"}, strings.Fields(lines[4]))
	require.Equal(t, "```", lines[5])
	require.Empty(t, fullConfig)

	data, err := json.Marshal(stableAudio3WorkerRequestFromOptions(opts))
	require.NoError(t, err)
	var request stableAudio3WorkerRequest
	require.NoError(t, json.Unmarshal(data, &request))
	require.Equal(t, offsets, request.NeuronOffsets)
	require.Equal(t, int64(42), request.Seed)

	plain, err := json.Marshal(stableAudio3WorkerRequestFromOptions(workerTestOptions(StableAudio3Medium, "normal.flac")))
	require.NoError(t, err)
	require.NotContains(t, string(plain), "neuron_offsets")
	require.NotContains(t, string(plain), "neuron_deltas")
}

func TestStableAudio3ModLargeConfigStaysCompact(t *testing.T) {
	for _, tc := range []struct{ generations, neurons int }{{100, 2}, {1, 100}} {
		runs := make([]stableAudio3RunOptions, tc.generations)
		for i := range runs {
			runs[i] = workerTestOptions(StableAudio3Medium, fmt.Sprintf("saudio3mod/%02d.flac", i+1))
			for j := 0; j < tc.neurons; j++ {
				runs[i].NeuronOffsets = append(runs[i].NeuronOffsets, stableAudio3NeuronOffset{Layer: 14, Neuron: j, Offset: -0.1234})
			}
		}
		caption, fullConfig := stableAudio3ModBatchConfig(runs)
		require.Equal(t, fmt.Sprintf("Config for %d generations.", tc.generations), caption)
		lines := strings.Split(strings.TrimSpace(fullConfig), "\n")
		require.Len(t, lines, tc.neurons+2)
		header := strings.Fields(lines[0])
		require.Len(t, header, tc.generations+1)
		require.Equal(t, "File", header[0])
		seeds := strings.Fields(lines[1])
		require.Len(t, seeds, tc.generations+1)
		require.Equal(t, "Seed", seeds[0])
		for j := 0; j < tc.generations; j++ {
			require.Equal(t, fmt.Sprintf("%02d.flac", j+1), header[j+1])
			require.Equal(t, "42", seeds[j+1])
		}
		for i, line := range lines[2:] {
			fields := strings.Fields(line)
			require.Len(t, fields, tc.generations+1)
			require.Equal(t, fmt.Sprintf("L14:N%d", i), fields[0])
			for _, amount := range fields[1:] {
				require.Equal(t, "-0.1234", amount)
			}
		}
	}
}

func TestStableAudio3ModAmountsChangeBetweenGenerations(t *testing.T) {
	p := &stableAudio3ModParams{
		Layers: []int{1, 14}, NeuronsPerLayer: 2, Generations: 3,
		Prompt: "drums", Seed: 42, Length: 10, MinDistance: 1,
	}
	runs, err := planStableAudio3ModRuns(p, rand.New(rand.NewSource(42)))
	require.NoError(t, err)
	require.Len(t, runs, 3)
	caption, fullConfig := stableAudio3ModBatchConfig(runs)
	require.Empty(t, fullConfig)
	lines := strings.Split(caption, "\n")
	require.Len(t, lines, 8)
	var history [][]stableAudio3NeuronOffset
	for i, run := range runs {
		require.Equal(t, StableAudio3Medium, run.Variant)
		require.Equal(t, int64(8), run.Steps)
		require.Equal(t, 3.0, run.Strength)
		require.Equal(t, filepath.Join("saudio3mod", fmt.Sprintf("%02d.flac", i+1)), run.OutputFile)
		require.Equal(t, int64(42), run.Seed, "audio seed stays fixed while amounts change")
		require.Equal(t, "drums", run.Prompt)
		require.Equal(t, 10.0, run.Length)
		request := stableAudio3WorkerRequestFromOptions(run)
		require.Equal(t, run.NeuronOffsets, request.NeuronOffsets)
		require.Equal(t, filepath.Base(run.OutputFile), strings.Fields(lines[1])[i+1])
		require.Equal(t, "42", strings.Fields(lines[2])[i+1])
		for j, offset := range request.NeuronOffsets {
			require.Equal(t, runs[0].NeuronOffsets[j].Layer, offset.Layer)
			require.Equal(t, runs[0].NeuronOffsets[j].Neuron, offset.Neuron)
			require.GreaterOrEqual(t, math.Abs(offset.Offset), 0.1)
			require.LessOrEqual(t, math.Abs(offset.Offset), 100.0)
			row := strings.Fields(lines[j+3])
			require.Equal(t, fmt.Sprintf("L%d:N%d", offset.Layer, offset.Neuron), row[0])
			require.Equal(t, fmt.Sprintf("%+.4f", offset.Offset), row[i+1], "published values must match the worker request")
		}
		for _, previous := range history {
			require.NotEqual(t, previous, run.NeuronOffsets)
		}
		require.True(t, stableAudio3OffsetsSeparated(run.NeuronOffsets, history, p.MinDistance))
		history = append(history, run.NeuronOffsets)
	}

	replay, err := planStableAudio3ModRuns(p, rand.New(rand.NewSource(42)))
	require.NoError(t, err)
	require.Equal(t, runs, replay)
}
