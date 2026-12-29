// One AIV block, one raw file per GM pointer in ABI order. Read back every buffer.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "runtime/kernel.h"
#include "runtime/rt.h"

#define CHECK(call) do { auto rc = (call); if (rc != 0) { \
    std::fprintf(stderr, "%s failed: %d\n", #call, int(rc)); return 1; } } while (0)

using Bytes = std::vector<char>;
static Bytes load(const char *name) {
    std::ifstream in(name, std::ios::binary);
    return Bytes(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

int main(int argc, char **argv) {
    if (argc < 4) return 2;
    auto elf = load(argv[1]);
    if (elf.empty()) return 2;
    const char *name = argv[2];
    rtStream_t stream{};
    void *handle{}, *stub{};
    std::vector<void *> args(argc - 3);
    std::vector<Bytes> buffers;
    CHECK(aclInit(nullptr));
    CHECK(rtSetDevice(0));
    CHECK(rtStreamCreate(&stream, 0));
    for (size_t i = 0; i < args.size(); ++i) {
        buffers.emplace_back(load(argv[i+3]));
        auto &b = buffers.back();
        if (b.empty()) return 2;
        CHECK(rtMalloc(&args[i], b.size(), RT_MEMORY_HBM, 0));
        CHECK(rtMemcpy(args[i], b.size(), b.data(), b.size(), RT_MEMCPY_HOST_TO_DEVICE));
    }
    rtDevBinary_t binary{};
    binary.magic = RT_DEV_BINARY_MAGIC_ELF_AIVEC;
    binary.length = elf.size();
    binary.data = elf.data();
    CHECK(rtDevBinaryRegister(&binary, &handle));
    CHECK(rtFunctionRegister(handle, name, name, name, 0));
    CHECK(rtGetFunctionByName(name, &stub));
    CHECK(rtKernelLaunch(stub, 1, args.data(), args.size()*sizeof(void *), nullptr, stream));
    CHECK(rtStreamSynchronize(stream));
    for (size_t i = 0; i < args.size(); ++i) {
        auto &b = buffers[i];
        CHECK(rtMemcpy(b.data(), b.size(), args[i], b.size(), RT_MEMCPY_DEVICE_TO_HOST));
        std::ofstream out("actual" + std::to_string(i) + ".bin", std::ios::binary);
        out.write(b.data(), b.size());
        out.close();
        if (!out) return 3;
        CHECK(rtFree(args[i]));
    }
    CHECK(rtStreamDestroy(stream));
    CHECK(rtDeviceReset(0));
    CHECK(aclFinalize());
}
