package exec

import (
	"errors"
	"os/exec"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"slugbot/internal/cuda"
)

func TestIdleSlotAndSwitch(t *testing.T) {
	// An empty block models a valid retained allocation on machines without CUDA.
	w := &Worker{Name: "fixture", ResponsePrefix: "__DONE__"}
	spec := weightSpec{"test", 128, "layout"}
	store := weightStore{"test": {spec, &cuda.Block{}}}
	r := &ModelRunner{idle: 5 * time.Millisecond, resident: &resident{worker: w, model: "one", weights: store}}
	t.Cleanup(func() { require.NoError(t, r.Shutdown()) })
	starts := 0
	start := func() *exec.Cmd {
		starts++
		return exec.Command("sh", "-c", `while read -r request; do
    echo '__SLUGBOT_WEIGHTS__{"name":"test","size":128,"layout":"layout"}'
    read -r reply || exit 1
    case "$reply" in *'"reuse":true'*) echo '__DONE__{"ok":true}';; *) exit 2;; esac
 done`)
	}
	denied := errors.New("denied")
	deny := func() error { return denied }
	for n := 1; n <= 2; n++ {
		require.NoError(t, r.run(w, "one", start, deny, func(send func(any) error) error {
			if err := send("frame"); err != nil {
				return err
			}
			time.Sleep(2 * r.idle)
			return send("last")
		}))
		require.Equal(t, n, starts)
		require.Eventually(t, func() bool {
			r.mu.Lock()
			defer r.mu.Unlock()
			return r.resident != nil && r.resident.process == nil
		}, time.Second, time.Millisecond)
		require.ErrorIs(t, r.run(w, "two", start, deny, nil), denied)
		require.ErrorIs(t, r.RunTransient(deny, nil), denied)
		require.Len(t, store, 1)
	}
	require.NoError(t, r.RunTransient(func() error { return nil }, func() error {
		require.Empty(t, store)
		return nil
	}))
	require.NoError(t, r.Shutdown())
	require.ErrorContains(t, r.RunTransient(nil, nil), "shut down")
}

func TestChangedWeightLayoutInvalidatesSlot(t *testing.T) {
	w := &Worker{Name: "fixture", ResponsePrefix: "__DONE__"}
	store := weightStore{"test": {weightSpec{"test", 128, "old"}, &cuda.Block{}}}
	r := &ModelRunner{resident: &resident{worker: w, model: "one", weights: store}}
	start := func() *exec.Cmd {
		return exec.Command("sh", "-c", `read -r request
 echo '__SLUGBOT_WEIGHTS__{"name":"test","size":128,"layout":"new"}'
 read -r reply || exit 0`)
	}
	err := r.run(w, "one", start, nil, func(send func(any) error) error { return send("test") })
	require.ErrorContains(t, err, "layout changed")
	require.Empty(t, store)
	require.Nil(t, r.resident)
}

func TestIdleWithoutSharedWeights(t *testing.T) {
	w := &Worker{Name: "offload", ResponsePrefix: "__DONE__"}
	r := &ModelRunner{idle: time.Millisecond}
	start := func() *exec.Cmd {
		return exec.Command("sh", "-c", `read -r request; echo '__DONE__{"ok":true}'; read -r reply || exit 0`)
	}
	require.NoError(t, r.run(w, "one", start, nil, func(send func(any) error) error { return send("job") }))
	require.Eventually(t, func() bool {
		r.mu.Lock()
		defer r.mu.Unlock()
		return r.resident == nil
	}, time.Second, time.Millisecond)
}
