#!/bin/bash
# fetch_sysroot.sh - download, verify and unpack the Ubuntu 25.04 ("plucky") riscv64 packages needed to run
# the distribution's NumPy (and NumPy's own FFT tests) under qemu-user, plus the matching NumPy source package.
#
#   scripts/numpy_distro/fetch_sysroot.sh [--check-index]
#
# environment: SYSROOT, DEB_CACHE, MIRROR, WORK, RESULTS (see common.sh)
# output:      $SYSROOT, $WORK/src (NumPy source), $RESULTS/numpy_distro_packages.csv (what was used)
#
# * Nothing is installed on the host: every .deb is fetched into $DEB_CACHE, its SHA256 is compared with the
#   value pinned below (taken from dists/plucky/{main,universe}/binary-riscv64/Packages.xz) and it is unpacked
#   with `dpkg-deb -x` into $SYSROOT. Maintainer scripts are not run.
# * Idempotent: verified downloads are kept, unpacked packages are recorded in
#   $SYSROOT/var/lib/pfft-numpy-distro/<package>_<sha256 prefix> and skipped on the next run.
# * --check-index additionally downloads InRelease + Packages.xz from the mirror, verifies the InRelease
#   signature with gpgv against the Ubuntu archive keyring, the Packages.xz hashes against InRelease, and every
#   pinned (Filename, SHA256) pair against the index.
# * The NumPy source (numpy_2.2.3+ds.orig.tar.xz, SHA256 as listed in the signed .dsc of 1:2.2.3+ds-5 and in
#   dists/plucky/main/source/Sources.xz) is unpacked into $WORK/src.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

CHECK_INDEX=0
[ "${1:-}" = --check-index ] && CHECK_INDEX=1

# package | version | component path under $MIRROR | SHA256
PACKAGES='
libc6|2.41-6ubuntu1|pool/main/g/glibc/libc6_2.41-6ubuntu1_riscv64.deb|cb9e6d59a6cbbccdd037ac28a4dd39d697a662ee1c970873d2017e2ed524220c
libgcc-s1|15-20250404-0ubuntu1|pool/main/g/gcc-15/libgcc-s1_15-20250404-0ubuntu1_riscv64.deb|43078b7cbb04fd391aa7e9296ee7941160bf808be9eec53597ee10997878ec01
libstdc++6|15-20250404-0ubuntu1|pool/main/g/gcc-15/libstdc++6_15-20250404-0ubuntu1_riscv64.deb|fdac784e1f3af22f3a6892991b74934a4a1eaa66bceb43e14d1375084bbb97c0
libgfortran5|15-20250404-0ubuntu1|pool/main/g/gcc-15/libgfortran5_15-20250404-0ubuntu1_riscv64.deb|5f5779e50e5648a7c44c251c105096d981cba6f566e5500488f374c06b5a78d0
zlib1g|1:1.3.dfsg+really1.3.1-1ubuntu1|pool/main/z/zlib/zlib1g_1.3.dfsg+really1.3.1-1ubuntu1_riscv64.deb|9e148de68a790262bb5efac96ba7079086cee080cde15ad8ed9b9c1a83a6b024
libexpat1|2.7.1-1|pool/main/e/expat/libexpat1_2.7.1-1_riscv64.deb|7b327b21248a394cd160f7a58e12a9250ac355a386b051445b40ee9458aadcb6
libffi8|3.4.7-1|pool/main/libf/libffi/libffi8_3.4.7-1_riscv64.deb|903d5b586d53682a3681089c176ea8d6c8b23bbbdcbc42f38ddd30c260babf37
python3.13-minimal|3.13.3-1|pool/main/p/python3.13/python3.13-minimal_3.13.3-1_riscv64.deb|4f7bc4c6c608a5d11b8b5591594bcb5b2a5db3fd6fe1a9ef7dd1ebfcbf9bc319
libpython3.13-minimal|3.13.3-1|pool/main/p/python3.13/libpython3.13-minimal_3.13.3-1_riscv64.deb|f75f548383509d062c38c4cdb2ba76e40099679c58d4ce8f56510295669a29e4
libpython3.13-stdlib|3.13.3-1|pool/main/p/python3.13/libpython3.13-stdlib_3.13.3-1_riscv64.deb|81f7be9d3bc203ed5a640cfd83408b442507eca7afb337569b496d2032ac7376
libpython3.13-dev|3.13.3-1|pool/main/p/python3.13/libpython3.13-dev_3.13.3-1_riscv64.deb|6a30b5ca369da96b23f981bdb0ae22a4bc75c171e2d122c6c833909f1b380835
libblas3|3.12.1-2|pool/main/l/lapack/libblas3_3.12.1-2_riscv64.deb|98a192ca70da9e10dcdfccbd91d0bad0c734048fcf676674d13182221d8c1e86
liblapack3|3.12.1-2|pool/main/l/lapack/liblapack3_3.12.1-2_riscv64.deb|5f0a407f4cb3319b172da5e1ca68e8e2a7452e787988c8414031c26ae230418b
python3-numpy|1:2.2.3+ds-5|pool/main/n/numpy/python3-numpy_2.2.3+ds-5_riscv64.deb|4f984149f85598eba4a79a13a1d6fddb159c456e36af2700fcba2d927bff6f9d
python3-numpy-dev|1:2.2.3+ds-5|pool/main/n/numpy/python3-numpy-dev_2.2.3+ds-5_riscv64.deb|d4e762a875b69a8f92a26ce1a640022a6ade9ff46afb815f1f0cd9acd97b2773
python3-pytest|8.3.5-1|pool/universe/p/pytest/python3-pytest_8.3.5-1_all.deb|06b9868a7acda41f53a57168203dc4bfafb6168fbb5e775f05c92c552c457e3f
python3-iniconfig|1.1.1-2|pool/universe/p/python-iniconfig/python3-iniconfig_1.1.1-2_all.deb|6494eb5cbbe535ba1637d2e364b15b00e79c40cbad9dc422f8cf5d21ec4e7186
python3-pluggy|1.5.0-1|pool/universe/p/python-pluggy/python3-pluggy_1.5.0-1_all.deb|aeb82f5403f88816dc74011a375eff96fc0c1b3e6e035fb1430ecfc375852719
python3-packaging|24.2-1|pool/main/p/python-packaging/python3-packaging_24.2-1_all.deb|dbe200c8fa49f6c4e4c82fc20418e6d26f0689317bdf1edf00854da87ec53d0c
python3-hypothesis|6.127.4-1|pool/universe/p/python-hypothesis/python3-hypothesis_6.127.4-1_all.deb|780d3ed2245966e175a29206ebf008baaac243cfc2d31c3ee73245fc9252d22e
python3-attr|25.1.0-1|pool/main/p/python-attrs/python3-attr_25.1.0-1_all.deb|67802e83218770961f6786006bf4abb08bab7325ee391b98fe58705f821f8b68
python3-sortedcontainers|2.4.0-2|pool/main/s/sortedcontainers/python3-sortedcontainers_2.4.0-2_all.deb|b7db13098aa10059e8fc252d0ebdd786604c3fde75036cec12565871af6959ad
'

# source files of the same NumPy upload (file | SHA256)
SOURCES='
pool/main/n/numpy/numpy_2.2.3+ds-5.dsc|4c364099b70bfa39fd2f2f3f5cb1db1cfc683fed23bb4ac38c4e3f5b44d4c8be
pool/main/n/numpy/numpy_2.2.3+ds.orig.tar.xz|7e8b7f36d9540f9d62dde84201e2f0a430bbb09419dcd69a7a285d7015ba6505
pool/main/n/numpy/numpy_2.2.3+ds-5.debian.tar.xz|c0e7e5b2284898f8fc820360cb322fe2d06cb498839910f30b982f756c50a358
'

sha_of() { sha256sum "$1" | cut -d' ' -f1; }

# fetch <relative path> <sha256> -> verified file in $DEB_CACHE (downloaded only if missing or wrong)
fetch() {
  local rel=$1 want=$2 out=$DEB_CACHE/$(basename "$1")
  if [ -f "$out" ] && [ "$(sha_of "$out")" = "$want" ]; then return 0; fi
  nd_log "download $rel"
  curl -fsS --retry 3 -o "$out.part" "$MIRROR/$rel"
  local got; got=$(sha_of "$out.part")
  if [ "$got" != "$want" ]; then
    echo "SHA256 MISMATCH for $rel: got $got, expected $want" >&2
    return 1
  fi
  mv "$out.part" "$out"
}

mkdir -p "$DEB_CACHE" "$SYSROOT/var/lib/pfft-numpy-distro" "$WORK/src"

if [ "$CHECK_INDEX" = 1 ]; then
  idx=$DEB_CACHE/index; mkdir -p "$idx"
  curl -fsS --retry 3 -o "$idx/InRelease" "$MIRROR/dists/$SUITE/InRelease"
  gpgv --keyring /usr/share/keyrings/ubuntu-archive-keyring.gpg "$idx/InRelease" 2>"$idx/gpgv.log" \
    || { cat "$idx/gpgv.log" >&2; echo "InRelease signature check FAILED" >&2; exit 1; }
  nd_log "InRelease signature good ($(grep -m1 -o 'Good signature.*' "$idx/gpgv.log" || true))"
  for comp in main universe; do
    rel=$comp/binary-riscv64/Packages.xz
    curl -fsS --retry 3 -o "$idx/$comp-Packages.xz" "$MIRROR/dists/$SUITE/$rel"
    want=$(awk -v f="$rel" '/^SHA256:/{s=1;next} /^[A-Za-z0-9-]+:/{s=0} s && $3==f {print $1}' "$idx/InRelease")
    [ -n "$want" ] && [ "$(sha_of "$idx/$comp-Packages.xz")" = "$want" ] \
      || { echo "Packages.xz ($comp) does not match InRelease" >&2; exit 1; }
    xz -dc "$idx/$comp-Packages.xz" > "$idx/$comp-Packages"
  done
  rel=main/source/Sources.xz
  curl -fsS --retry 3 -o "$idx/Sources.xz" "$MIRROR/dists/$SUITE/$rel"
  want=$(awk -v f="$rel" '/^SHA256:/{s=1;next} /^[A-Za-z0-9-]+:/{s=0} s && $3==f {print $1}' "$idx/InRelease")
  [ -n "$want" ] && [ "$(sha_of "$idx/Sources.xz")" = "$want" ] \
    || { echo "Sources.xz does not match InRelease" >&2; exit 1; }
  xz -dc "$idx/Sources.xz" > "$idx/Sources"
  bad=0
  while IFS='|' read -r pkg ver rel sha; do
    [ -n "$pkg" ] || continue
    # one index stanza must carry this Package, Version, Filename and SHA256 together
    if ! awk -v RS= -v p="$pkg" -v v="$ver" -v f="$rel" -v s="$sha" '
        index($0, "Package: " p "\n") == 1 && index($0, "\nVersion: " v "\n") && index($0, "\nFilename: " f "\n") &&
        index($0, "\nSHA256: " s "\n") {found=1} END {exit !found}' "$idx/main-Packages" "$idx/universe-Packages"; then
      echo "NOT IN INDEX with the pinned hash: $pkg $ver" >&2; bad=1
    fi
  done <<<"$PACKAGES"
  while IFS='|' read -r rel sha; do
    [ -n "$rel" ] || continue
    grep -q "^ $sha [0-9]* $(basename "$rel")\$" "$idx/Sources" || { echo "NOT IN Sources: $rel" >&2; bad=1; }
  done <<<"$SOURCES"
  [ "$bad" = 0 ] || exit 1
  nd_log "all pinned packages and source files match the signed $SUITE index"
fi

# merged-/usr links (normally provided by base-files; the ELF interpreter is requested as /lib/ld-linux-*.so.1)
for d in bin sbin lib; do
  mkdir -p "$SYSROOT/usr/$d"
  [ -e "$SYSROOT/$d" ] || [ -L "$SYSROOT/$d" ] || ln -s "usr/$d" "$SYSROOT/$d"
done

n_new=0
while IFS='|' read -r pkg ver rel sha; do
  [ -n "$pkg" ] || continue
  fetch "$rel" "$sha"
  stamp=$SYSROOT/var/lib/pfft-numpy-distro/${pkg}_${sha:0:16}
  if [ ! -f "$stamp" ]; then
    dpkg-deb -x "$DEB_CACHE/$(basename "$rel")" "$SYSROOT"
    echo "$pkg $ver $sha $(basename "$rel")" > "$stamp"
    n_new=$((n_new + 1))
    nd_log "unpacked $pkg $ver"
  fi
done <<<"$PACKAGES"

while IFS='|' read -r rel sha; do
  [ -n "$rel" ] || continue
  fetch "$rel" "$sha"
done <<<"$SOURCES"

if [ ! -f "$NUMPY_SRC/numpy/fft/_pocketfft_umath.cpp" ]; then
  tar -C "$WORK/src" -xf "$DEB_CACHE/numpy_2.2.3+ds.orig.tar.xz" \
      numpy-2.2.3/numpy/fft numpy-2.2.3/numpy/_core/include numpy-2.2.3/LICENSE.txt
  tar -C "$WORK/src" -xf "$DEB_CACHE/numpy_2.2.3+ds-5.debian.tar.xz" debian/patches debian/rules debian/changelog
  nd_log "unpacked NumPy source (numpy/fft) into $WORK/src"
fi

# manifest of what the sysroot was built from (used by docs/numpy-distro.md)
mkdir -p "$RESULTS"
{
  echo "package,version,sha256,file"
  while IFS='|' read -r pkg ver rel sha; do
    [ -n "$pkg" ] || continue
    echo "$pkg,$ver,$sha,$(basename "$rel")"
  done <<<"$PACKAGES"
  while IFS='|' read -r rel sha; do
    [ -n "$rel" ] || continue
    echo "numpy (source),1:2.2.3+ds-5,$sha,$(basename "$rel")"
  done <<<"$SOURCES"
} > "$RESULTS/numpy_distro_packages.csv"

nd_log "sysroot ready: $SYSROOT ($n_new package(s) newly unpacked); manifest $RESULTS/numpy_distro_packages.csv"
[ -x "$PYTHON_RV" ] && [ -f "$DISTRO_EXT" ] || { echo "sysroot incomplete: $PYTHON_RV / $DISTRO_EXT missing" >&2; exit 1; }
