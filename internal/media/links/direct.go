package links

import (
	"errors"
	"net"
	"net/http"
	"net/netip"
	"syscall"
	"time"
)

// Check the actual dial address after DNS resolution, including on redirects.
// A chat link must not grant access to services on the bot's local network.
func checkVideoAddress(_, address string, _ syscall.RawConn) error {
	addr, err := netip.ParseAddrPort(address)
	if err != nil {
		return err
	}
	ip := addr.Addr().Unmap()
	if !ip.IsGlobalUnicast() || ip.IsPrivate() || netip.MustParsePrefix("100.64.0.0/10").Contains(ip) {
		return errors.New("video address is not public")
	}
	return nil
}

// NewClient restricts untrusted external media links to public addresses.
func NewClient() *http.Client {
	return &http.Client{
		Transport: &http.Transport{
			DialContext:     (&net.Dialer{Timeout: 15 * time.Second, Control: checkVideoAddress}).DialContext,
			IdleConnTimeout: 30 * time.Second,
		},
	}
}
