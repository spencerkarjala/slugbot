package users

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"sync"
	"time"
)

// User is the persisted per-user record. ID isn't stored inside — it's the
// map key — so we don't carry the same string twice.
type User struct {
	FirstSeen time.Time         `json:"first_seen"`
	LastSeen  time.Time         `json:"last_seen"`
	Macros    map[string]string `json:"macros,omitempty"`
}

// storeFile is the on-disk JSON shape. Versioned so future migrations have
// somewhere to branch.
type storeFile struct {
	Version int              `json:"version"`
	Users   map[string]*User `json:"users"`
}

const storeVersion = 1

// Store is a thread-safe, JSON-backed user record store.
type Store struct {
	path  string
	mu    sync.RWMutex
	users map[string]*User

	// now is injected so tests can pin the clock. Defaults to time.Now.
	now func() time.Time
}

// LoadStore opens the JSON file at path, creating an empty file if it doesn't
// exist. Subsequent mutations autosave on every change.
func LoadStore(path string) (*Store, error) {
	s := &Store{
		path:  path,
		users: make(map[string]*User),
		now:   time.Now,
	}
	if err := s.loadFromDisk(); err != nil {
		return nil, err
	}
	return s, nil
}

func (s *Store) loadFromDisk() error {
	data, err := os.ReadFile(s.path)
	if errors.Is(err, os.ErrNotExist) {
		return nil // empty store
	}
	if err != nil {
		return fmt.Errorf("read user store %q: %w", s.path, err)
	}
	if len(data) == 0 {
		return nil
	}
	var sf storeFile
	if err := json.Unmarshal(data, &sf); err != nil {
		return fmt.Errorf("parse user store %q: %w", s.path, err)
	}
	if sf.Users != nil {
		s.users = sf.Users
	}
	return nil
}

// save writes the store atomically (write to tmp + rename). Caller must hold
// the write lock.
func (s *Store) save() error {
	if err := os.MkdirAll(filepath.Dir(s.path), 0o755); err != nil {
		return fmt.Errorf("mkdir for user store: %w", err)
	}
	sf := storeFile{Version: storeVersion, Users: s.users}
	data, err := json.MarshalIndent(sf, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal user store: %w", err)
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o644); err != nil {
		return fmt.Errorf("write tmp user store: %w", err)
	}
	if err := os.Rename(tmp, s.path); err != nil {
		return fmt.Errorf("rename user store: %w", err)
	}
	return nil
}

// Touch records that userID interacted with the bot. Creates the record if
// missing, otherwise just bumps LastSeen.
func (s *Store) Touch(userID string) error {
	if userID == "" {
		return errors.New("empty user id")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	u, ok := s.users[userID]
	if !ok {
		u = &User{FirstSeen: now}
		s.users[userID] = u
	}
	u.LastSeen = now
	return s.save()
}

// Get returns a snapshot copy of the user record, or nil if no record exists.
// Returning a copy keeps callers from racing on the map under the hood.
func (s *Store) Get(userID string) *User {
	s.mu.RLock()
	defer s.mu.RUnlock()
	u, ok := s.users[userID]
	if !ok {
		return nil
	}
	return copyUser(u)
}

// Macros returns a copy of the user's macro map (or nil if the user has no
// record / no macros). Safe for callers to read freely.
func (s *Store) Macros(userID string) map[string]string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	u, ok := s.users[userID]
	if !ok || len(u.Macros) == 0 {
		return nil
	}
	out := make(map[string]string, len(u.Macros))
	for k, v := range u.Macros {
		out[k] = v
	}
	return out
}

// SetMacro creates or replaces macro `tag` for the user. Validates both tag
// and value via the package-level rules so all callers behave the same way.
func (s *Store) SetMacro(userID, tag, value string) error {
	if userID == "" {
		return errors.New("empty user id")
	}
	if err := ValidateMacroTag(tag); err != nil {
		return err
	}
	if err := ValidateMacroValue(value); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.now()
	u, ok := s.users[userID]
	if !ok {
		u = &User{FirstSeen: now}
		s.users[userID] = u
	}
	if u.Macros == nil {
		u.Macros = make(map[string]string)
	}
	u.Macros[tag] = value
	u.LastSeen = now
	return s.save()
}

// RemoveMacro deletes a macro by tag. Returns an error if no such macro exists.
func (s *Store) RemoveMacro(userID, tag string) error {
	if err := ValidateMacroTag(tag); err != nil {
		return err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	u, ok := s.users[userID]
	if !ok || u.Macros == nil {
		return fmt.Errorf("no macro %q", tag)
	}
	if _, ok := u.Macros[tag]; !ok {
		return fmt.Errorf("no macro %q", tag)
	}
	delete(u.Macros, tag)
	u.LastSeen = s.now()
	return s.save()
}

// CopyMacrosFrom copies macros from sourceID into targetID. Tags that already
// exist on the target are skipped (never silently clobbered); the returned
// `skipped` slice lets callers report what was left alone. `added` are the
// tags newly present on the target after the call. Both slices are returned
// in sorted order for deterministic display.
//
// Returns an error if either ID is empty or if source == target. Returns
// (nil, nil, nil) when the source has no macros — the caller can detect that
// from len() == 0 on both slices.
func (s *Store) CopyMacrosFrom(targetID, sourceID string) (added, skipped []string, err error) {
	if targetID == "" || sourceID == "" {
		return nil, nil, errors.New("empty user id")
	}
	if targetID == sourceID {
		return nil, nil, errors.New("source and target are the same user")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	source, ok := s.users[sourceID]
	if !ok || len(source.Macros) == 0 {
		return nil, nil, nil
	}
	target, ok := s.users[targetID]
	if !ok {
		target = &User{FirstSeen: s.now()}
		s.users[targetID] = target
	}
	if target.Macros == nil {
		target.Macros = make(map[string]string)
	}
	tags := make([]string, 0, len(source.Macros))
	for tag := range source.Macros {
		tags = append(tags, tag)
	}
	sort.Strings(tags)
	for _, tag := range tags {
		if _, exists := target.Macros[tag]; exists {
			skipped = append(skipped, tag)
			continue
		}
		target.Macros[tag] = source.Macros[tag]
		added = append(added, tag)
	}
	target.LastSeen = s.now()
	if len(added) > 0 {
		if err := s.save(); err != nil {
			return added, skipped, err
		}
	}
	return added, skipped, nil
}

// SortedMacroTags returns the user's macro tags in sorted order. Useful for
// rendering a deterministic list message.
func (s *Store) SortedMacroTags(userID string) []string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	u, ok := s.users[userID]
	if !ok || len(u.Macros) == 0 {
		return nil
	}
	tags := make([]string, 0, len(u.Macros))
	for k := range u.Macros {
		tags = append(tags, k)
	}
	sort.Strings(tags)
	return tags
}

func copyUser(u *User) *User {
	c := &User{FirstSeen: u.FirstSeen, LastSeen: u.LastSeen}
	if u.Macros != nil {
		c.Macros = make(map[string]string, len(u.Macros))
		for k, v := range u.Macros {
			c.Macros[k] = v
		}
	}
	return c
}
