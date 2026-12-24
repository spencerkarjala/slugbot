package media

import (
	"bufio"
	"bytes"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

// decodeRGBA keeps the decoded pixels resident up to the frame budget. The caller
// owns Frames and closes it after encoding. FFmpeg sends pixels and timestamps on
// separate pipes so neither raw frames nor timing manifests need temporary files.
func (v *VideoFile) decodeRGBA() (*FrameData, error) {
	return v.decodeRGBAWithBudget(frameMemoryBudget)
}

func (v *VideoFile) decodeRGBAWithBudget(budget int64) (*FrameData, error) {
	times, writer, err := os.Pipe()
	if err != nil {
		return nil, err
	}
	defer times.Close()
	defer writer.Close()
	cmd := v.decodeCommand("[f=image2pipe]pipe:1|[f=framecrc]pipe:3")
	cmd.ExtraFiles = []*os.File{writer}
	var log bytes.Buffer
	cmd.Stderr = &log
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err = cmd.Start(); err != nil {
		return nil, err
	}
	writer.Close()
	var durations []time.Duration
	finished := make(chan error, 1)
	go func() {
		var e error
		durations, e = frameDurations(times)
		times.Close()
		finished <- e
	}()
	frames, readErr := readPAMFrames(pipe, budget)
	if readErr != nil {
		cmd.Process.Kill()
	}
	waitErr := cmd.Wait()
	timeErr := <-finished
	if readErr != nil {
		return nil, readErr
	}
	success := false
	defer func() {
		if !success && frames != nil {
			frames.Close()
		}
	}()
	if waitErr != nil {
		return nil, fmt.Errorf("decode RGBA: %w: %s", waitErr, log.String())
	}
	if timeErr != nil {
		return nil, timeErr
	}
	if frames == nil || frames.Len() != len(durations) {
		return nil, fmt.Errorf("decoded frame and timestamp counts differ")
	}
	loops, err := v.loopCount()
	if err != nil {
		return nil, err
	}
	success = true
	return &FrameData{Frames: frames, Durations: durations, Loops: loops}, nil
}

func readPAMFrames(r io.Reader, budget int64) (*RGBAFrames, error) {
	in := bufio.NewReaderSize(r, 64*1024)
	var s *RGBAFrames
	var err error
	for {
		var line string
		line, err = in.ReadString('\n')
		if err == io.EOF && line == "" {
			return s, nil
		}
		if err != nil || line != "P7\n" {
			err = fmt.Errorf("incomplete PAM frame header")
			break
		}
		var w, h int
		_, err = fmt.Fscanf(in, "WIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n", &w, &h)
		if err != nil {
			break
		}
		if s == nil {
			s, err = newRGBAFrames(w, h, budget)
		} else if w != s.Width || h != s.Height {
			err = fmt.Errorf("frame canvas changed from %dx%d to %dx%d", s.Width, s.Height, w, h)
		}
		if err != nil {
			break
		}
		if err = s.appendFrame(in); err != nil {
			break
		}
	}
	if s != nil {
		s.Close()
	}
	return nil, err
}

func frameDurations(r io.Reader) ([]time.Duration, error) {
	var durations []time.Duration
	var previous int64
	scanner := bufio.NewScanner(r)
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "#") {
			continue
		}
		fields := strings.Split(line, ",")
		if len(fields) < 4 {
			return nil, fmt.Errorf("invalid FFmpeg frame record %q", line)
		}
		pts, e1 := strconv.ParseInt(strings.TrimSpace(fields[2]), 10, 64)
		duration, e2 := strconv.ParseInt(strings.TrimSpace(fields[3]), 10, 64)
		if e1 != nil || e2 != nil {
			return nil, fmt.Errorf("invalid FFmpeg timestamps in %q", line)
		}
		if n := len(durations); n > 0 {
			if pts <= previous {
				return nil, fmt.Errorf("out-of-order timestamp %d", pts)
			}
			durations[n-1] = time.Duration(pts-previous) * time.Microsecond
		}
		durations = append(durations, time.Duration(duration)*time.Microsecond)
		previous = pts
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if len(durations) == 0 {
		return nil, fmt.Errorf("no video frames found")
	}
	return durations, nil
}

var frameEdit sync.Mutex

// EditRGBA decodes, transforms and encodes in presentation order, sharing a
// single decoded-frame memory budget across concurrent requests.
func (v *VideoFile) EditRGBA(transform func(*RGBAFrames) error) error {
	return v.withRGBAFrames(func(data *FrameData) error {
		if err := transform(data.Frames); err != nil {
			return err
		}
		return v.Encode(*data)
	})
}

func (v *VideoFile) withRGBAFrames(edit func(*FrameData) error) error {
	frameEdit.Lock()
	defer frameEdit.Unlock()
	data, err := v.decodeRGBA()
	if err != nil {
		return err
	}
	defer data.Frames.Close()
	return edit(data)
}
