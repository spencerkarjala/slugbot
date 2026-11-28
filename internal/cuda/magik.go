// Package cuda calls optional native image operations in the bot process.
package cuda

/*
#cgo linux LDFLAGS: -ldl
#include <dlfcn.h>
#include <stdlib.h>

typedef struct {
    void *(*open)(int, int, int, int, int, int *);
    int (*put)(void *, int, const void *);
    int (*run)(void *, int, double);
    int (*get)(void *, int, void *);
    void (*close)(void *);
    int (*still)(const char *, const char *, double);
    int (*cpu)(unsigned char *, int, int, double);
} Backend;

static Backend *load_magik(const char *path, const char *images) {
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h)
        return NULL;
    Backend *b = calloc(1, sizeof(*b));
    if (b) {
        b->open = dlsym(h, "magik_batch_open");
        b->put = dlsym(h, "magik_batch_put");
        b->run = dlsym(h, "magik_batch_run");
        b->get = dlsym(h, "magik_batch_get");
        b->close = dlsym(h, "magik_batch_close");
        if (b->open && b->put && b->run && b->get && b->close) {
            void *codecs = dlopen(images, RTLD_NOW | RTLD_LOCAL);
            if (codecs) {
                b->still = dlsym(codecs, "magik_still");
                b->cpu = dlsym(codecs, "magik_cpu_rgba");
            }
            return b;
        }
        free(b);
    }
    dlclose(h);
    return NULL;
}
static void *batch_open(Backend *b, int w, int h, int n, int *capacity) {
    return b->open(w, h, n, 0, 1, capacity);
}
static int put(Backend *b, void *s, int i, void *p) {
    return b->put(s, i, p);
}
static int run(Backend *b, void *s, int n, double scale) {
    return b->run(s, n, scale);
}
static int get(Backend *b, void *s, int i, void *p) {
    return b->get(s, i, p);
}
static void finish(Backend *b, void *s) {
    b->close(s);
}
static int still(Backend *b, const char *in, const char *out, double scale) {
    return b->still ? b->still(in, out, scale) : 0;
}
static int cpu(Backend *b, void *p, int w, int h, double scale) {
    return b->cpu(p, w, h, scale);
}
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"unsafe"

	"slugbot/internal/media"
)

type Magik struct{ backend *C.Backend }

var loader sync.Mutex
var libraries = map[string]*Magik{}

func OpenMagik() (*Magik, error) {
	dir := os.Getenv("SLUGBOT_MAGIK_CUDA_DIR")
	if dir == "" {
		dir = "tools/sim-gpu/target/magik-cuda"
	}
	path, err := filepath.Abs(filepath.Join(dir, "libsim_magik.so"))
	if err != nil {
		return nil, err
	}
	loader.Lock()
	defer loader.Unlock()
	if b := libraries[path]; b != nil {
		return b, nil
	}
	name := C.CString(path)
	defer C.free(unsafe.Pointer(name))
	images := C.CString(filepath.Join(filepath.Dir(path), "libsim_magik_images.so"))
	defer C.free(unsafe.Pointer(images))
	b := C.load_magik(name, images)
	if b == nil {
		return nil, fmt.Errorf("cannot load native magik library %s", path)
	}
	op := &Magik{backend: b}
	libraries[path] = op
	return op, nil
}

// Still writes the edited image and reports whether the CUDA backend handled it.
func (m *Magik) Still(input, output string, scale float64) (bool, error) {
	in, out := C.CString(input), C.CString(output)
	defer C.free(unsafe.Pointer(in))
	defer C.free(unsafe.Pointer(out))
	rc := C.still(m.backend, in, out, C.double(scale))
	if rc == 0 {
		return false, fmt.Errorf("native magik could not process still")
	}
	return rc == 2, nil
}

var ErrDevice = errors.New("CUDA frame processing failed")

func (m *Magik) Frames(s *media.RGBAFrames, scale float64) error {
	var capacity C.int
	b := C.batch_open(m.backend, C.int(s.Width), C.int(s.Height), C.int(s.Len()), &capacity)
	if b == nil {
		if m.HasCPU() {
			return m.CPUFrames(s, scale)
		}
		return ErrDevice
	}
	defer C.finish(m.backend, b)
	for first := 0; first < s.Len(); {
		count := min(int(capacity), s.Len()-first)
		for j := 0; j < count; j++ {
			p, err := s.Frame(first + j)
			if err != nil {
				return err
			}
			if C.put(m.backend, b, C.int(j), unsafe.Pointer(&p[0])) == 0 {
				return fmt.Errorf("%w uploading frame %d", ErrDevice, first+j)
			}
		}
		if C.run(m.backend, b, C.int(count), C.double(scale)) == 0 {
			return fmt.Errorf("%w carving batch at frame %d", ErrDevice, first)
		}
		for j := 0; j < count; j++ {
			p, err := s.Frame(first + j)
			if err != nil {
				return err
			}
			if C.get(m.backend, b, C.int(j), unsafe.Pointer(&p[0])) == 0 {
				return fmt.Errorf("%w downloading frame %d", ErrDevice, first+j)
			}
			if err = s.Save(first+j, p); err != nil {
				return err
			}
		}
		first += count
	}
	return nil
}

func (m *Magik) HasCPU() bool { return m.backend.cpu != nil }

func (m *Magik) CPUFrames(s *media.RGBAFrames, scale float64) error {
	if !m.HasCPU() {
		return errors.New("native CPU magik is unavailable")
	}
	return s.Transform(func(p []byte) error {
		if C.cpu(m.backend, unsafe.Pointer(&p[0]), C.int(s.Width), C.int(s.Height), C.double(scale)) == 0 {
			return errors.New("CPU magik failed")
		}
		return nil
	})
}
