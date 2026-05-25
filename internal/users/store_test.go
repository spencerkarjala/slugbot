package users

import (
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

// newTestStore returns a Store with a fixed clock for deterministic tests.
func newTestStore(t *testing.T) (*Store, string) {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "users.json")
	s, err := LoadStore(path)
	if err != nil {
		t.Fatalf("LoadStore: %v", err)
	}
	tick := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	s.now = func() time.Time {
		tick = tick.Add(time.Second)
		return tick
	}
	return s, path
}

func TestTouch_NewUserCreatesRecord(t *testing.T) {
	s, _ := newTestStore(t)
	if err := s.Touch("user1"); err != nil {
		t.Fatal(err)
	}
	u := s.Get("user1")
	if u == nil {
		t.Fatal("expected user record, got nil")
	}
	if u.FirstSeen.IsZero() || u.LastSeen.IsZero() {
		t.Fatalf("expected timestamps set, got %+v", u)
	}
	if !u.FirstSeen.Equal(u.LastSeen) {
		t.Fatalf("first touch should set FirstSeen == LastSeen, got first=%v last=%v",
			u.FirstSeen, u.LastSeen)
	}
}

func TestTouch_RepeatedUpdatesLastSeenOnly(t *testing.T) {
	s, _ := newTestStore(t)
	if err := s.Touch("user1"); err != nil {
		t.Fatal(err)
	}
	first := s.Get("user1").FirstSeen
	if err := s.Touch("user1"); err != nil {
		t.Fatal(err)
	}
	u := s.Get("user1")
	if !u.FirstSeen.Equal(first) {
		t.Fatalf("FirstSeen drifted: %v vs %v", u.FirstSeen, first)
	}
	if !u.LastSeen.After(first) {
		t.Fatalf("LastSeen should advance, got first=%v last=%v", first, u.LastSeen)
	}
}

func TestGet_UnknownUserReturnsNil(t *testing.T) {
	s, _ := newTestStore(t)
	if s.Get("nope") != nil {
		t.Fatal("expected nil for unknown user")
	}
}

func TestSetMacro_RoundTrip(t *testing.T) {
	s, _ := newTestStore(t)
	if err := s.SetMacro("user1", "vibe", "lo-fi piano"); err != nil {
		t.Fatal(err)
	}
	got := s.Macros("user1")
	want := map[string]string{"vibe": "lo-fi piano"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestSetMacro_RejectsInvalidTag(t *testing.T) {
	s, _ := newTestStore(t)
	if err := s.SetMacro("user1", "bad tag", "anything"); err == nil {
		t.Fatal("expected error for invalid tag")
	}
}

func TestSetMacro_RejectsEmptyValue(t *testing.T) {
	s, _ := newTestStore(t)
	if err := s.SetMacro("user1", "tag", "   "); err == nil {
		t.Fatal("expected error for whitespace-only value")
	}
}

func TestRemoveMacro_Works(t *testing.T) {
	s, _ := newTestStore(t)
	_ = s.SetMacro("user1", "vibe", "lo-fi")
	if err := s.RemoveMacro("user1", "vibe"); err != nil {
		t.Fatal(err)
	}
	if got := s.Macros("user1"); len(got) != 0 {
		t.Fatalf("expected no macros, got %v", got)
	}
}

func TestRemoveMacro_MissingErrors(t *testing.T) {
	s, _ := newTestStore(t)
	if err := s.RemoveMacro("user1", "nope"); err == nil {
		t.Fatal("expected error for missing macro")
	}
}

func TestPersistenceRoundTrip(t *testing.T) {
	s, path := newTestStore(t)
	if err := s.SetMacro("user1", "vibe", "lo-fi piano"); err != nil {
		t.Fatal(err)
	}
	if err := s.Touch("user2"); err != nil {
		t.Fatal(err)
	}

	// Reload from disk into a fresh store.
	s2, err := LoadStore(path)
	if err != nil {
		t.Fatalf("reload: %v", err)
	}
	if got := s2.Macros("user1"); !reflect.DeepEqual(got, map[string]string{"vibe": "lo-fi piano"}) {
		t.Fatalf("reloaded macros mismatch: %v", got)
	}
	if u := s2.Get("user2"); u == nil {
		t.Fatal("user2 missing after reload")
	}
}

func TestCopyMacrosFrom_BasicCopy(t *testing.T) {
	s, _ := newTestStore(t)
	_ = s.SetMacro("source", "vibe", "lo-fi")
	_ = s.SetMacro("source", "drums", "808s")

	added, skipped, err := s.CopyMacrosFrom("target", "source")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(added, []string{"drums", "vibe"}) {
		t.Fatalf("added = %v, want [drums vibe]", added)
	}
	if len(skipped) != 0 {
		t.Fatalf("skipped = %v, want empty", skipped)
	}
	got := s.Macros("target")
	want := map[string]string{"vibe": "lo-fi", "drums": "808s"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("target macros = %v, want %v", got, want)
	}
}

func TestCopyMacrosFrom_SkipsExisting(t *testing.T) {
	s, _ := newTestStore(t)
	_ = s.SetMacro("source", "vibe", "lo-fi from source")
	_ = s.SetMacro("source", "drums", "808s")
	_ = s.SetMacro("target", "vibe", "lo-fi already here")

	added, skipped, err := s.CopyMacrosFrom("target", "source")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(added, []string{"drums"}) {
		t.Fatalf("added = %v, want [drums]", added)
	}
	if !reflect.DeepEqual(skipped, []string{"vibe"}) {
		t.Fatalf("skipped = %v, want [vibe]", skipped)
	}
	// The existing macro on target must be untouched.
	if got := s.Macros("target")["vibe"]; got != "lo-fi already here" {
		t.Fatalf("target's vibe was clobbered: %q", got)
	}
}

func TestCopyMacrosFrom_SourceWithNoMacros(t *testing.T) {
	s, _ := newTestStore(t)
	_ = s.Touch("source") // source exists but has no macros
	added, skipped, err := s.CopyMacrosFrom("target", "source")
	if err != nil {
		t.Fatal(err)
	}
	if len(added) != 0 || len(skipped) != 0 {
		t.Fatalf("expected empty result, got added=%v skipped=%v", added, skipped)
	}
}

func TestCopyMacrosFrom_UnknownSource(t *testing.T) {
	s, _ := newTestStore(t)
	added, skipped, err := s.CopyMacrosFrom("target", "ghost")
	if err != nil {
		t.Fatal(err)
	}
	if len(added) != 0 || len(skipped) != 0 {
		t.Fatalf("expected empty result for missing source, got added=%v skipped=%v", added, skipped)
	}
}

func TestCopyMacrosFrom_SelfRejected(t *testing.T) {
	s, _ := newTestStore(t)
	if _, _, err := s.CopyMacrosFrom("user1", "user1"); err == nil {
		t.Fatal("expected error when source == target")
	}
}

func TestCopyMacrosFrom_EmptyIDsRejected(t *testing.T) {
	s, _ := newTestStore(t)
	if _, _, err := s.CopyMacrosFrom("", "source"); err == nil {
		t.Fatal("expected error for empty target id")
	}
	if _, _, err := s.CopyMacrosFrom("target", ""); err == nil {
		t.Fatal("expected error for empty source id")
	}
}

func TestSortedMacroTags(t *testing.T) {
	s, _ := newTestStore(t)
	_ = s.SetMacro("user1", "vibe", "x")
	_ = s.SetMacro("user1", "drums", "y")
	_ = s.SetMacro("user1", "ambient", "z")
	got := s.SortedMacroTags("user1")
	want := []string{"ambient", "drums", "vibe"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}
