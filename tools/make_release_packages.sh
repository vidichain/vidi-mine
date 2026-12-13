#!/usr/bin/env sh
# Build the Linux release package (.deb) for the VIDI miner.
#
# Produces build/release/vidi-mine_<version>-1_amd64.deb from a CUDA-enabled
# release build of crates/vidi-mine. Requires on PATH: cargo, rustc, nvcc
# (>= 12.8 so sm_120 is covered), dpkg-deb; and the sibling checkouts beside
# this repository (vidi-kernels, vidi-node — see README), since the miner
# depends on them via relative paths.
#
# The glibc floor of the binary equals the build host's glibc; BUILD-INFO.txt
# records it so release pages can state the requirement honestly.
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$ROOT"

# Cross-version glibc builds (optional): set CARGO_BIN=cargo-zigbuild and
# GLIBC_TARGET=x86_64-unknown-linux-gnu.2.31 (or .2.17) to cross-link the
# miner against an older glibc than the build host's - the deb floor and
# BUILD-INFO follow whatever the binary actually references. The default
# build with the plain host toolchain is unchanged.
CARGO_BIN="${CARGO_BIN:-cargo}"
TARGET_DIR_SUFFIX=""
TARGET_FLAG=""
if [ -n "${GLIBC_TARGET:-}" ]; then
    TARGET_FLAG="--target $GLIBC_TARGET"
    TARGET_DIR_SUFFIX="${GLIBC_TARGET%%.*}/"
fi

VERSION=$(sed -n 's/^version = "\(.*\)"$/\1/p' crates/vidi-mine/Cargo.toml | head -1)
[ -n "$VERSION" ] || { echo "cannot read crate version" >&2; exit 1; }
DEB_VERSION="$VERSION-1"

# 1. CUDA-enabled release build (sm_86/sm_89/sm_120 SASS embedded via build.rs)
# Dedicated build dir: never a target dir whose miner binary a live miner may
# be executing - Linux holds a write lock on running executables (ETXTBSY),
# and silently overwriting a fleet exe in place is a hazard even when it
# succeeds. Seed it with `cp -al target target-relpkg` first to reuse dep
# artifacts via hardlinks.
export CARGO_TARGET_DIR="$ROOT/target-relpkg"
"$CARGO_BIN" build --release --features cuda $TARGET_FLAG -p vidi-mine
BIN="target-relpkg/${TARGET_DIR_SUFFIX}release/mine_8b_net"
[ -x "$BIN" ] || { echo "build did not produce $BIN" >&2; exit 1; }

# 2. staging tree
PKG=build/pkg-deb
rm -rf "$PKG"
mkdir -p "$PKG/usr/bin" "$PKG/usr/share/doc/vidi-mine" "$PKG/DEBIAN"
install -m 0755 "$BIN" "$PKG/usr/bin/mine_8b_net"
install -m 0644 README.md LICENSE NOTICE "$PKG/usr/share/doc/vidi-mine/"

# 3. build provenance record shipped inside the package
# Provenance: an exported (git-less) source tree can carry the commit it was
# exported from; a checkout uses its own HEAD.
GIT_SHA=${GIT_SHA:-$(git rev-parse HEAD)}
RUSTC_V=$(rustc --version)
NVCC_V=$(nvcc --version | tail -1)
GLIBC_V=$(ldd --version | head -1 | sed 's/^ldd //')
# The honest dependency floor: the highest glibc symbol version the binary
# actually references. A hand-written floor invites install-then-segfault.
GLIBC_FLOOR=$(objdump -T "$BIN" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1 | cut -d_ -f2)
[ -n "$GLIBC_FLOOR" ] || { echo "cannot derive glibc floor" >&2; exit 1; }
INSTALLED_SIZE=$(du -sk --exclude=DEBIAN "$PKG" | cut -f1)
{
    echo "VIDI miner release package (Linux)"
    echo "version: $VERSION"
    echo "git commit: $GIT_SHA"
    echo "built: $(date -Is)"
    echo "host: linux/amd64, deb"
    echo "rustc: $RUSTC_V"
    echo "nvcc: $NVCC_V"
    echo "glibc: binary floor $GLIBC_FLOOR (objdump-derived, what the deb Depends on); build host had $GLIBC_V"
    echo "backends: wgsl (reference) + cuda (performance; sm_86/sm_89/sm_120 SASS embedded, other compute capabilities fail closed)"
    echo "weights: NOT bundled - fetch and verify them with vidi-models (SHA256SUMS) before mining"
} > "$PKG/usr/share/doc/vidi-mine/BUILD-INFO.txt"

# 4. debian control file from the template
sed -e "s|@DEB_VERSION@|$DEB_VERSION|" \
    -e "s|@GLIBC_FLOOR@|$GLIBC_FLOOR|" \
    -e "s|@INSTALLED_SIZE@|$INSTALLED_SIZE|" \
    packaging/deb/control > "$PKG/DEBIAN/control"
install -m 0644 packaging/deb/copyright "$PKG/usr/share/doc/vidi-mine/copyright"

# 5. build the archive (--root-owner-group keeps uid/gid sane when built unprivileged)
mkdir -p build/release
dpkg-deb --build --root-owner-group "$PKG" "build/release/vidi-mine_${DEB_VERSION}_amd64.deb"
echo "OK build/release/vidi-mine_${DEB_VERSION}_amd64.deb"
