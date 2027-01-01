# Native SM3.7 compile-only checkpoint — 2027-01-01

Draft/HOLD, runtime lane #7. Exact clean source parent
`36fce743c1ec51d358df0a9c731e79bfc3c098ce`, tree
`2a4e3af09a6f1957cfa51bf525565a3b7e5ca20c`.
The packed CUDA kernel, witness, arithmetic headers and CPU fixtures are
unchanged. Only the compile helper and documentation are new.

## Toolchain provenance

Cloud Linux x86-64; Debian 13 host. No owner PC access, GPU execution,
system package installation, driver or machine configuration changes.
The toolchain used `nvcc` and `ptxas` 11.8.89, `cuobjdump` and
`nvdisasm` 11.8.86, GCC 11.3.0 (Debian 11.3.0-12), and a separate
Debian 12/glibc 2.36 sysroot. Components were extracted only into an isolated
workspace. There was no CUDA dependency header modification or unsupported
compiler override.

Primary NVIDIA [11.8 redistributable manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_11.8.0.json),
SHA-256 `941a950a4ab3b95311c50df7b3c8bca973e0cdda76fc2f4b456d2d5e4dac0281`.
All five downloaded linux-x86_64 archives matched the official manifest size
and SHA-256 before extraction:

| Redistributable | Bytes | SHA-256 |
|---|---:|---|
| cuda_nvcc 11.8.89 | 43230952 | 7ee8450dbcc16e9fe5d2a7b567d6dec220c5894a94ac6640459e06231e3b39a5 |
| cuda_cudart 11.8.89 | 913876 | 56129e0c42df03ecb50a7bb23fc3285fa39af1a818f8826b183cf793529098bb |
| cuda_cccl 11.8.89 | 1006416 | 99d77d9e4c75d5e4663e473577f1871e65bca4ea0b9023f544a3556f0c1776c7 |
| cuda_cuobjdump 11.8.86 | 162092 | 28218273db8ffeb3ae4b31bfb4e4d90f0ae3373454c7970703c063dfd0377ba7 |
| cuda_nvdisasm 11.8.86 | 50769012 | 9c1a92d012ec7e63334863a70f8c48b25d3a7df13253813318454358eeaa4400 |

Debian [Bookworm InRelease](https://deb.debian.org/debian/dists/bookworm/InRelease)
was verified with preinstalled Debian archive keyring, including signatures
from the Bookworm automatic archive key and Bookworm release key.
The corresponding `main/binary-amd64/Packages.xz` hash from that signed
metadata matched `9e0b5aabb2465b3d2e7a7fe27f9913846277833f7a2826e7767acccff5b588c5`.
All eleven Debian archives matched the index size and hash before individual
`dpkg-deb -x`:

| Package | Version | SHA-256 |
|---|---|---|
| cpp-11 | 11.3.0-12 | 2fffa4164a7d4103c410fce5b76fae2cb9508e6f0095c99a6f91f686566a22a1 |
| gcc-11 | 11.3.0-12 | ffd171e4df5bbc0ace8ecc6efcb6192a8f64fa5bb22ef2f193be66a43431c356 |
| g++-11 | 11.3.0-12 | 4ccab3ebfb3edd0c32a5f7abe98fcb1865e52c369418fe468c1f793e5ccda1f5 |
| libgcc-11-dev | 11.3.0-12 | ca9f6d0e48c482e32b5198b4dd6bd406b4eeb79b8557acc7ce4e89697cd6afa0 |
| gcc-11-base | 11.3.0-12 | 846f7bd292a13856263497f295fea3c2551305c8172f7796f84ce0231a0a1f70 |
| libstdc++-11-dev | 11.3.0-12 | 9db1a0a4f4db845191380e25ce7d8669ee4785e24e9550c2fcd79d010ea2d513 |
| libc6 | 2.36-9+deb12u14 | ba4f88f73dbc3ae9055f3c20f4523bfdbaf1ad13ff95e258924f77d20b4fbedf |
| libc6-dev | 2.36-9+deb12u14 | 0218fc2befcd784c1b0c6292c0a137ce89fad054efaa579ad083bee0f2c01aae |
| linux-libc-dev | 6.1.176-1 | 8bb258735b9dffbb111da778ebdd024750878e435ffd9dfcadcb6762ede6b4cf |
| libgcc-s1 | 12.2.0-14+deb12u1 | 3016e62cb4b7cd8038822870601f5ed131befe942774d0f745622cc77d8a88f7 |
| libstdc++6 | 12.2.0-14+deb12u1 | 5cd3171216d4ab0fc911cfe9c35509bf2dd8f47761c43b7f6a4296701551a24d |

Archive bytes, tools and build outputs stayed in scratch; none are committed
or redistributed. NVIDIA archive resources and Debian package indices are
not owned by this project. Reuse a separately verified cached toolchain
when possible.

## Reproduction and retained failures

Extract matching NVIDIA archives with the first directory stripped into
one `CUDA_ROOT`. Extract matching Debian packages into `HOST_SYSROOT`
without installing. Relocate absolute symlinks **inside that extracted
tree only** to relative paths where the same target exists within that
sysroot. For example, `lib64/ld-linux-x86-64.so.2` needs its relative
`../lib/x86_64-linux-gnu/ld-linux-x86-64.so.2` target, not the host
loader. No system symlink may be modified. Use the private compiler's
`HOST_SYSROOT/usr/bin/g++-11` and the helper:

```sh
bash runtime/kepler/qualify_sm37.sh "$CUDA_ROOT" \
  "$HOST_SYSROOT/usr/bin/g++-11" "$HOST_SYSROOT" "$NEW_OUTPUT"
```

Initial compile with GCC11 but system glibc 2.41 headers failed on mismatched
exception specifications for `sinpi/cospi/sinpif/cospif`. The Bookworm
sysroot resolved that without changing source. Initial link lacked CUDA
redistributable archives in its search path and needed explicit
`-L$CUDA_ROOT/lib`. The sysroot also needed GCC runtime libraries and
relocated absolute loader/library symlinks; the earlier mixed loader caused
a GLIBC_PRIVATE unresolved symbol. These are actual, resolved toolchain
errors, not GPU execution failures. CUDA's expected deprecated-target warning
was retained.

## Actual observed results

Host packed C++ reference using GCC11 and
`-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off`:
exit 0, `PACKED PASS checks=35106 scope=host_cpu_synthetic`.

Native kernel `nvcc -std=c++17 -O2 -ccbin <g++-11>
-Xcompiler --sysroot=<host> -gencode arch=compute_37,code=sm_37
--fmad=false --ftz=false -Xptxas=-v -c`: exit 0.
ptxas reported actual `sm_37` entry `packed_kernel`, 36 registers,
1024 bytes shared memory, 448 bytes constant bank 0, 28 bytes constant bank 2,
zero stack bytes and zero spill stores/loads. This is static compiler metadata,
not an occupancy or throughput measurement.

Owner witness compile/link with same flags and CUDA static runtime search
path: exit 0. Both direct and independent helper build produced three
`sm_37.cubin` images, no PTX, one packed-kernel SASS function. Disassembly
contained 826 instruction sites, including 29 FADD, 37 FMUL, eight BAR.SYNC,
no FFMA, DP4A, HMMA or IMMA. The SASS output was byte-identical across builds.
Incorrect target `compute_50,code=sm_50` rejected with the existing explicit
source guard and no object produced. The helper also refused reused output.

| Artifact | Direct SHA-256 | Helper SHA-256 |
|---|---|---|
| packed_cuda.o | b87ad5876e8c3170adf8954f8dddd8123782196637c7cd1fc65c926a32811719 | 30ed7e8b3e04919a6f4737379818b2eea9aa84d99b6267052ac0729b8afafd62 |
| owner-witness | fa2379806d1de57818654afcaad40ffbbbc379cf3c072c536ec26e9ede4a28d8 | e50495d2ca761b89c24aef684278ea5857876e5c8b4f56ff86d15ee8146ac698 |
| owner.sass | 4946ad79834ddf3e40a758a3b5b1e77aa37cc0d453dd3a765691b77694830408 | 4946ad79834ddf3e40a758a3b5b1e77aa37cc0d453dd3a765691b77694830408 |

Object and host binary hashes differ when using different absolute source
paths; no whole-binary reproducibility claim. Direct witness is an ELF
x86-64 PIE (870528 bytes); neither GPU executable was invoked.

| Gate | Disposition |
|---|---|
| Exact CUDA11.8 compile, real sm_37 SASS, no PTX fallback | PASS |
| Synthetic GPU witness compile/link | PASS |
| GCC11 CPU arithmetic reference | PASS 35,106 checks |
| Incorrect target negative | PASS refusal |
| CMake/CTest path | NOT RUN (CMake absent) |
| CUDA driver compatibility, physical GPU witness, peer link | NOT RUN |
| Windows compiler and driver path | NOT RUN |
| Model generation, actual >200K context, throughput | NOT RUN |

Next gate is explicitly owner-authorized physical qualification on the
actual GK210, using a native build and verified runtime/driver. Do not
autoadvance to GPU operation. KAT's independent 204800-token memory capacity
plan remains a plan, not a measured model context, and full attention,
recurrent/DeltaNet, routing, model mapping and topology remain open.
