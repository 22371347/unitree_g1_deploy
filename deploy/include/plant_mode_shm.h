#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <fcntl.h>
#include <new>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

// Controller <-> simulator plant-mode handshake.
//
// The real robot's Passive/FixStand are tuned for the real actuator/plant:
// 1 kHz async PD and the original MuJoCo scene (0.002 s solver, ±25 Nm ankle/waist).
// The learned policies in this repo were trained with the training plant:
// 0.005 s / implicitfast / elliptic / impratio 10 and ±50 Nm ankle/waist, with
// synchronous 5 ms PD.  Using one profile for both makes either FixStand or the
// learned policy unstable.  The controller publishes the requested profile; the
// simulator applies it and acknowledges.
namespace plant_mode {
inline constexpr const char* kShmName = "g1_plant_mode_shm";

struct Shared {
    std::atomic<uint32_t> mode{0};  // 0 = real/original, 1 = training/policy
    std::atomic<uint32_t> seq{0};
    std::atomic<uint32_t> ack{0};
};

inline Shared* Create() {
    int fd = shm_open(kShmName, O_CREAT | O_RDWR, 0666);
    if (fd < 0) return nullptr;
    if (ftruncate(fd, static_cast<off_t>(sizeof(Shared))) != 0) {
        ::close(fd);
        return nullptr;
    }
    void* p = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return nullptr;
    // The simulator is the owner/creator; reset the handshake at startup.
    Shared* s = new (p) Shared();
    return s;
}

inline Shared* Attach() {
    int fd = shm_open(kShmName, O_RDWR, 0);
    if (fd < 0) return nullptr;
    struct stat st {};
    if (fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) < sizeof(Shared)) {
        ::close(fd);
        return nullptr;
    }
    void* p = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return nullptr;
    return static_cast<Shared*>(p);
}
}  // namespace plant_mode
