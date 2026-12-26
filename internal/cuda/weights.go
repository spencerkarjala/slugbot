package cuda

/*
#cgo linux LDFLAGS: -ldl
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>

// Minimal CUDA driver ABI. Resolve lazily so the bot still starts without CUDA
// and does not need the SDK headers or a link-time driver dependency.
typedef struct { char bytes[64]; } IpcHandle;
typedef struct {
    int (*init)(unsigned);
    int (*retain)(void **, int);
    int (*release)(int);
    int (*push)(void *);
    int (*pop)(void **);
    int (*alloc)(uint64_t *, size_t);
    int (*export_mem)(IpcHandle *, uint64_t);
    int (*free_mem)(uint64_t);
    int (*error_name)(int, const char **);
} Driver;
static Driver driver;

static const char *open_driver(void) {
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return dlerror();
    #define LOAD(field, symbol) if (!(driver.field = dlsym(lib, symbol))) return dlerror()
    LOAD(init, "cuInit");
    LOAD(retain, "cuDevicePrimaryCtxRetain");
    LOAD(release, "cuDevicePrimaryCtxRelease_v2");
    LOAD(push, "cuCtxPushCurrent_v2");
    LOAD(pop, "cuCtxPopCurrent_v2");
    LOAD(alloc, "cuMemAlloc_v2");
    LOAD(export_mem, "cuIpcGetMemHandle");
    LOAD(free_mem, "cuMemFree_v2");
    LOAD(error_name, "cuGetErrorName");
    #undef LOAD
    return NULL;
}

static const char *driver_error(int code) {
    const char *name = NULL;
    driver.error_name(code, &name);
    return name;
}

// Keep all thread-local context operations within one cgo call. Retain one
// reference per live block and restore any prior context on this OS thread.
static int create_block(size_t bytes, uintptr_t *owner, uint64_t *ptr, IpcHandle *handle) {
    void *ctx;
    int rc = driver.init(0);
    if (rc) return rc;
    rc = driver.retain(&ctx, 0);
    if (rc) return rc;
    *owner = (uintptr_t)ctx;
    rc = driver.push(ctx);
    if (!rc) {
        rc = driver.alloc(ptr, bytes);
        if (!rc) {
            rc = driver.export_mem(handle, *ptr);
            if (rc) driver.free_mem(*ptr);
        }
        driver.pop(&ctx);
    }
    if (rc) driver.release(0);
    return rc;
}

static int destroy_block(uintptr_t owner, uint64_t ptr) {
    void *ctx = (void *)owner;
    int rc = driver.push(ctx);
    if (!rc) {
        rc = driver.free_mem(ptr);
        driver.pop(&ctx);
    }
    int released = driver.release(0);
    return rc ? rc : released;
}
*/
import "C"

import (
	"errors"
	"fmt"
	"sync"
	"unsafe"
)

var loadDriver = sync.OnceValue(func() error {
	if msg := C.open_driver(); msg != nil {
		return errors.New(C.GoString(msg))
	}
	return nil
})

// Block is a dedicated IPC allocation on the first visible CUDA device.
type Block struct {
	owner  C.uintptr_t
	ptr    C.uint64_t
	handle C.IpcHandle
}

func Allocate(bytes int64) (*Block, error) {
	if bytes <= 0 {
		return nil, errors.New("invalid CUDA allocation size")
	}
	if err := loadDriver(); err != nil {
		return nil, err
	}
	b := new(Block)
	if rc := C.create_block(C.size_t(bytes), &b.owner, &b.ptr, &b.handle); rc != 0 {
		return nil, fmt.Errorf("allocate/export %d bytes: %s (%d)", bytes, C.GoString(C.driver_error(rc)), rc)
	}
	return b, nil
}

func (b *Block) Handle() []byte { return C.GoBytes(unsafe.Pointer(&b.handle), C.sizeof_IpcHandle) }

func (b *Block) Close() error {
	if b.ptr == 0 {
		return nil
	}
	rc := C.destroy_block(b.owner, b.ptr)
	b.ptr = 0
	if rc != 0 {
		return fmt.Errorf("release CUDA weights: %s (%d)", C.GoString(C.driver_error(rc)), rc)
	}
	return nil
}
