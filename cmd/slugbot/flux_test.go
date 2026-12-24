package main

import (
	"testing"

	"github.com/stretchr/testify/require"
	"slugbot/internal/commands/image"
)

func TestFluxCommandModels(t *testing.T) {
	for _, tc := range []struct {
		name  string
		model image.FluxModel
		edit  bool
	}{
		{".simagine", image.FluxSchnell, false},
		{".sedit", image.FluxSchnell, true},
		{".simagine2", image.FluxKlein, false},
		{".simagine2hack", image.FluxKlein, false},
		{".sedit2", image.FluxKlein, true},
		{".sedit2hack", image.FluxKlein, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			command := commandHandlers[tc.name]()
			if tc.edit {
				edit, ok := command.(*image.FluxEditCommand)
				require.True(t, ok)
				require.Equal(t, tc.model, edit.Model)
				require.Equal(t, tc.name == ".sedit2hack", edit.Fast)
			} else {
				imagine, ok := command.(*image.FluxImagineCommand)
				require.True(t, ok)
				require.Equal(t, tc.model, imagine.Model)
				require.Equal(t, tc.name == ".simagine2hack", imagine.Fast)
			}
			require.Contains(t, command.Usage(), "`"+tc.name+" [flags]")
		})
	}
}
