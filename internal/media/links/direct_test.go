package links

import (
	"testing"

	"github.com/stretchr/testify/require"
)

func TestVideoAddress(t *testing.T) {
	for _, addr := range []string{"127.0.0.1:80", "[::1]:80", "169.254.169.254:80", "10.0.0.1:443",
		"[::ffff:192.168.0.1]:80", "[fc00::1]:80", "100.64.0.1:443"} {
		require.Error(t, checkVideoAddress("tcp", addr, nil), addr)
	}
	require.NoError(t, checkVideoAddress("tcp", "1.1.1.1:443", nil))
}
