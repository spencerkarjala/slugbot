package commands

import (
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestFrameProgressNeverWaitsForDiscord(t *testing.T) {
	c := switchCommand(t)
	creating, editing := make(chan struct{}), make(chan struct{})
	allowCreate, allowEdit := make(chan struct{}), make(chan struct{})
	deleted := make(chan string, 2)
	var edits int
	c.Session.Client.Transport = switchTransport(func(r *http.Request) (*http.Response, error) {
		switch r.Method {
		case "GET":
			return switchResponse(`{"id":"source","channel_id":"channel"}`), nil
		case "POST":
			close(creating)
			<-allowCreate
			return switchResponse(`{"id":"progress"}`), nil
		case "PATCH":
			edits++
			if edits == 1 {
				close(editing)
				<-allowEdit
			}
		case "DELETE":
			deleted <- r.URL.Path
		default:
			return nil, fmt.Errorf("unexpected request: %s", r.Method)
		}
		return switchResponse(`{}`), nil
	})
	finished := make(chan struct{})
	go func() {
		progress := c.StartFrameProgress("editing")
		progress.Report(1, 100)
		<-creating
		close(allowCreate)
		<-editing
		for frame := 2; frame <= 100; frame++ {
			progress.Report(frame, 100)
		}
		c.confirmedPrompts = []string{"approved"}
		progress.Stop()
		close(finished)
	}()
	select {
	case <-finished:
	case <-time.After(2 * time.Second):
		t.Fatal("processing stalled on Discord")
	}
	require.Empty(t, deleted, "deletion must wait for the pending edit")
	close(allowEdit)
	for _, suffix := range []string{"/progress", "/approved"} {
		select {
		case path := <-deleted:
			require.True(t, strings.HasSuffix(path, suffix), path)
		case <-time.After(2 * time.Second):
			t.Fatal("missing cleanup", suffix)
		}
	}
	require.Equal(t, 1, edits, "pending updates should be dropped on completion")
}

func TestFrameProgressKeepsLatestFrame(t *testing.T) {
	p := &FrameProgress{updates: make(chan string, 1), done: make(chan struct{})}
	p.Report(1, 5)
	p.Report(2, 5)
	require.Equal(t, "Editing frame 1/5", <-p.updates)
	p.last = time.Time{}
	p.Report(3, 5)
	p.Report(5, 5)
	require.Equal(t, "Editing frame 5/5", <-p.updates)
	p.Stop()
}

func TestFrameProgressCleansUpWithoutProgressMessage(t *testing.T) {
	for _, name := range []string{"edited", "create failed"} {
		t.Run(name, func(t *testing.T) {
			c := switchCommand(t)
			c.Edited = name == "edited"
			failed := make(chan struct{})
			deleted := make(chan string, 1)
			c.Session.Client.Transport = switchTransport(func(r *http.Request) (*http.Response, error) {
				if r.Method == "DELETE" {
					deleted <- r.URL.Path
					return switchResponse(`{}`), nil
				}
				close(failed)
				return nil, fmt.Errorf("progress unavailable")
			})
			p := c.StartFrameProgress("editing")
			if !c.Edited {
				select {
				case <-failed:
				case <-time.After(2 * time.Second):
					t.Fatal("expected a progress request")
				}
			}
			c.confirmedPrompts = []string{"approved"}
			p.Report(1, 1)
			p.Stop()
			select {
			case path := <-deleted:
				require.True(t, strings.HasSuffix(path, "/approved"), path)
			case <-time.After(2 * time.Second):
				t.Fatal("missing prompt cleanup")
			}
		})
	}
}
