package users

import (
	"strings"
	"testing"
)

func TestValidateMacroTag(t *testing.T) {
	cases := []struct {
		name    string
		tag     string
		wantErr bool
	}{
		{"simple alphabetic", "vibe", false},
		{"alphanumeric", "vibe9", false},
		{"underscore", "lo_fi", false},
		{"mixed case", "LoFi", false},
		{"single char", "a", false},
		{"empty", "", true},
		{"contains hyphen", "lo-fi", true},
		{"contains space", "lo fi", true},
		{"contains punctuation", "lo.fi", true},
		{"contains unicode", "vibé", true},
		{"too long", strings.Repeat("a", MacroTagMaxLength+1), true},
		{"exactly max length", strings.Repeat("a", MacroTagMaxLength), false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := ValidateMacroTag(c.tag)
			if (err != nil) != c.wantErr {
				t.Fatalf("ValidateMacroTag(%q) err=%v, wantErr=%v", c.tag, err, c.wantErr)
			}
		})
	}
}

func TestValidateMacroValue(t *testing.T) {
	cases := []struct {
		name    string
		value   string
		wantErr bool
	}{
		{"simple", "lo-fi piano", false},
		{"with punctuation", "drums, bass, vinyl crackle", false},
		{"empty", "", true},
		{"whitespace only", "   ", true},
		{"too long", strings.Repeat("a", MacroValueMaxLength+1), true},
		{"exactly max length", strings.Repeat("a", MacroValueMaxLength), false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := ValidateMacroValue(c.value)
			if (err != nil) != c.wantErr {
				t.Fatalf("ValidateMacroValue(%q) err=%v, wantErr=%v", c.value, err, c.wantErr)
			}
		})
	}
}

func TestExpandMacros(t *testing.T) {
	macros := map[string]string{
		"vibe":   "lo-fi piano",
		"drums":  "punchy 808s",
		"empty1": "",
	}
	cases := []struct {
		name string
		in   string
		want string
	}{
		{"no macros at all", "plain text", "plain text"},
		{"empty input", "", ""},
		{"single at start", "!vibe with drums", "lo-fi piano with drums"},
		{"single mid-message", "play !vibe softly", "play lo-fi piano softly"},
		{"single at end", "feel the !vibe", "feel the lo-fi piano"},
		{"two different macros", "!vibe and !drums", "lo-fi piano and punchy 808s"},
		{"unknown tag preserved", "!unknown vibe", "!unknown vibe"},
		{"mid-token ! is not a macro", "foo!vibe", "foo!vibe"},
		{"trailing punctuation", "!vibe.", "lo-fi piano."},
		{"non-recursive", "!vibe then !nested", "lo-fi piano then !nested"},
		{"newline before tag", "prompt\n!vibe", "prompt\nlo-fi piano"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			got := ExpandMacros(c.in, macros)
			if got != c.want {
				t.Fatalf("ExpandMacros(%q) = %q, want %q", c.in, got, c.want)
			}
		})
	}
}

func TestExpandMacros_EmptyMacroMap(t *testing.T) {
	// When the user has no macros, expansion should be a no-op even on text
	// containing !something.
	got := ExpandMacros("!vibe and !drums", nil)
	if got != "!vibe and !drums" {
		t.Fatalf("expected no expansion, got %q", got)
	}
}
