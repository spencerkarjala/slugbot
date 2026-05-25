// Package users tracks per-Discord-user state — currently a JSON-backed
// activity log and a per-user macro dictionary that expands !tag tokens in
// messages.
//
// Macro tag validation and expansion live here so any caller (the .smacro
// command, the message dispatcher, future commands) goes through the same
// rules without duplication.
package users

import (
	"errors"
	"fmt"
	"regexp"
	"strings"
	"unicode/utf8"
)

const (
	// MacroTagMaxLength caps tag length so absurdly long tags can't bloat the
	// per-user JSON record. Tags are typed by hand at the keyboard; 32 is
	// generous.
	MacroTagMaxLength = 32

	// MacroValueMaxLength caps macro body size. Discord's message limit is
	// 2000; a single macro filling most of that is degenerate. 1500 leaves
	// room for surrounding text.
	MacroValueMaxLength = 1500

	// MacroPrefix is the single-character sigil that introduces a macro
	// reference in a message.
	MacroPrefix = "!"
)

// macroTagRegex matches a valid macro tag: 1+ chars of [A-Za-z0-9_].
//
// Kept here (not inline in ValidateMacroTag) because ExpandMacros needs the
// same character class to scan messages for !tag occurrences. Sharing the
// regex guarantees they agree on what a tag *is*.
var macroTagRegex = regexp.MustCompile(`^[A-Za-z0-9_]+$`)

// macroReferenceRegex finds !tag references inside a message body. The
// surrounding word-boundary `\B!` ensures we only match the start of a token
// (won't match `foo!bar`), and `[A-Za-z0-9_]+` mirrors macroTagRegex's class.
var macroReferenceRegex = regexp.MustCompile(`(^|[^A-Za-z0-9_])!([A-Za-z0-9_]+)`)

// ValidateMacroTag returns nil if tag is acceptable as a macro identifier.
// Rules: 1..MacroTagMaxLength chars, only [A-Za-z0-9_]. Empty / too-long /
// containing other chars → error.
func ValidateMacroTag(tag string) error {
	if tag == "" {
		return errors.New("macro tag cannot be empty")
	}
	if utf8.RuneCountInString(tag) > MacroTagMaxLength {
		return fmt.Errorf("macro tag too long (max %d chars)", MacroTagMaxLength)
	}
	if !macroTagRegex.MatchString(tag) {
		return fmt.Errorf("macro tag %q must be alphanumeric / underscore only", tag)
	}
	return nil
}

// ValidateMacroValue returns nil if value is an acceptable macro body.
// Empty body is rejected (call RemoveMacro to delete a macro). Length is
// capped at MacroValueMaxLength so a single macro can't blow Discord's
// 2000-char message budget on expansion.
func ValidateMacroValue(value string) error {
	trimmed := strings.TrimSpace(value)
	if trimmed == "" {
		return errors.New("macro value cannot be empty")
	}
	if utf8.RuneCountInString(value) > MacroValueMaxLength {
		return fmt.Errorf("macro value too long (max %d chars)", MacroValueMaxLength)
	}
	return nil
}

// ExpandMacros substitutes !tag references in text using the given macro map.
// Unknown tags (no entry in macros) are left exactly as written — this is by
// design so unrelated text containing "!" isn't mangled.
//
// Expansion is one-pass and non-recursive: a macro's body isn't re-scanned
// for further !tags. This avoids cycles and surprise blow-ups; if a user
// wants composition, they can chain macros explicitly.
func ExpandMacros(text string, macros map[string]string) string {
	if len(macros) == 0 || !strings.Contains(text, MacroPrefix) {
		return text
	}
	return macroReferenceRegex.ReplaceAllStringFunc(text, func(match string) string {
		// match looks like "<prefix>!tag" where <prefix> is either "" (start
		// of string) or a non-tag char. Pull tag back out via the same regex.
		sub := macroReferenceRegex.FindStringSubmatch(match)
		if len(sub) != 3 {
			return match
		}
		prefix, tag := sub[1], sub[2]
		body, ok := macros[tag]
		if !ok {
			return match
		}
		return prefix + body
	})
}
