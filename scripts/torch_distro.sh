#!/bin/bash
# torch_distro.sh - PyTorch's own FFT tests, run on the riscv64 PyTorch that Ubuntu 25.04 ships, with its own FFT and with the extension in pytorch/,
# which registers the engine of this repository; and the estimated cycles of a few calls with both.
#
#   scripts/numpy_distro/fetch_sysroot.sh          once: Python, NumPy and their libraries
#   scripts/torch_distro.sh tests [kernels:cpu ...]   kernels: distro (its own), engine, threads (the engine with up to four threads however small the tensor);
#                                                     cpu: novec, vlen128, vlen256, vlen512, vlen1024
#   scripts/torch_distro.sh ops [kernels:cpu ...]     PyTorch's general tests of all operators, for those that use the FFT (scripts/torch_fft_ops.py):
#                                                     gradients, jit, fake tensors, out= and more; then pytorch/check.py
#   scripts/torch_distro.sh cycles [core ...]         needs the plugin rvvcost, see bench/cycles.py; cores: x60, c920v2, x100, p870
#
# Output: results/torch_distro_{tests,ops,cycles}.csv; the logs stay in build/torch_distro/logs.
# Nothing is installed: the packages are downloaded, compared with the SHA256 below (from the signed index of the distribution) and unpacked.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/numpy_distro/common.sh"
WHAT=${1:-tests}; shift || true
export WORK=$ND_ROOT/build/torch_distro CXX=${CXX:-riscv64-linux-gnu-g++-14}
ROOT=$WORK/root OWN=$DIST_PACKAGES
export ND_LD_PATH=$ND_LD_PATH:$ROOT/usr/lib/riscv64-linux-gnu:$ROOT/usr/lib DIST_PACKAGES=$WORK/python:$ROOT/usr/lib/python3/dist-packages:$OWN

# the packages that the tests use, apart from those of fetch_sysroot.sh; the headers; the source, for its tests
FILES='
pool/main/b/brotli/libbrotli1_1.1.0-2build4_riscv64.deb|02c4a275c9495e1c0b1d0487ad708d7ec1618c54fa202320f9cd4dca347a0bab
pool/main/b/bzip2/libbz2-1.0_1.0.8-6_riscv64.deb|18f9b0ca316437719def97cd0fcdf08345a21896a10d49bf5ab1ea93823449c4
pool/main/f/fuse3/libfuse3-3_3.14.0-10_riscv64.deb|510e6003dce3a19e873b248468119c69a9042ab95a079689e0cc0c44375ca82f
pool/main/g/gcc-15/libatomic1_15-20250404-0ubuntu1_riscv64.deb|b5dfa3ddad74a5d8ffc4394fb93c1de085c00b58dee17199e4590a1a4ea742cf
pool/main/g/gcc-15/libgomp1_15-20250404-0ubuntu1_riscv64.deb|0b1af9a80dd81165b3cd0d3998fe395b3b7152c21150a48aec646cc8fa6c991f
pool/main/j/jaraco.context/python3-jaraco.context_6.0.1-1_all.deb|315f7335827d6059d879ccb3f1c41bb42f607380644acae6618f6f9ba88dc045
pool/main/j/jaraco.text/python3-jaraco.text_4.0.0-1_all.deb|948086d278c565ad8549587b01156ee9f09dadff9623de121dcb5dafe3ddb6cc
pool/main/libc/libcap2/libcap2_2.73-4ubuntu1_riscv64.deb|0580b420433c3400d04c873146547f7ec62e5afd5c724c80ccb9a0d70df7b2d4
pool/main/libe/libevent/libevent-core-2.1-7t64_2.1.12-stable-10_riscv64.deb|d3e48a441e2c716b70b8ae8a3ea215db2a4521245274fd8d102230fd6b176f57
pool/main/libe/libevent/libevent-pthreads-2.1-7t64_2.1.12-stable-10_riscv64.deb|8f30776eceed3a4fe687c59890fcf338d52fe7852fe15c97e2a75a73466b950d
pool/main/libn/libnl3/libnl-3-200_3.7.0-2_riscv64.deb|651dabaafc6b336fa9f4ddbca3ddaafe05b3813a64a8d368be0a9479d0b2f1f4
pool/main/libn/libnl3/libnl-route-3-200_3.7.0-2_riscv64.deb|b935ffc3463df3b10adfc44358ab8fcec6f190717e762e47f79a6407e5c415cb
pool/main/libu/libuv1/libuv1t64_1.50.0-2ubuntu1_riscv64.deb|0be967569cc83a72fc783906c800de8dd58ee021db2a037fafcd8e1a78d70740
pool/main/libz/libzstd/libzstd1_1.5.6+dfsg-2_riscv64.deb|1a9908e4f1efea5c618312c336c43b6f213ab2de255fd2e116f97fe470a438fe
pool/main/m/more-itertools/python3-more-itertools_10.6.0-1_all.deb|0528c67191b9703bc80aab118f12df8ca5a9e22df78b6b72f5143e0a8fed8e27
pool/main/n/ncurses/libtinfo6_6.5+20250216-2_riscv64.deb|d70869971c23faf4870ed0a88b6206ace7a17d27846d88a4877d3a10f4f6f1de
pool/main/n/numactl/libnuma1_2.0.18-1build1_riscv64.deb|1b9fecda119f2be743afeff42a42ae854fe7932f5b4d2f4cef8f25f1d39afec3
pool/main/o/openssl/libssl3t64_3.4.1-1ubuntu3_riscv64.deb|7a828980f8198e5b41bf089209baa3ada66d761f03e68eba2b7d28b2205ed46c
pool/main/p/protobuf/libprotobuf32t64_3.21.12-10build2_riscv64.deb|2b301850e0182dfafcd8e7b33e6ed9e33f428a2480581b5daa320d7d7b25137e
pool/main/p/python-jaraco.functools/python3-jaraco.functools_4.1.0-1_all.deb|febcf8a025e6947eaf357e8afb452d0244c18296f82df1946b92559f104d824b
pool/main/p/python-psutil/python3-psutil_5.9.8-2build3_riscv64.deb|8f303d73c71b412638346a83998788e4e5aaca78324a860fd163f2afca71148e
pool/main/p/python-typeguard/python3-typeguard_4.4.2-1_all.deb|28ff19b5be5e02393cbfe13a6068d0b52f270b511c7a7fb69f15d417415fa1ae
pool/main/p/python-typing-extensions/python3-typing-extensions_4.12.2-2_all.deb|3e2c7f01d654ec6a77327d9dc9f3b4572250fb95985db711e8389d0c6ec54018
pool/main/r/rdma-core/ibverbs-providers_56.0-4ubuntu1_riscv64.deb|84b72e2d18dd8c19bf93ce5ba2bb43bc7877346e0e172b37c391d3fd038f6ca5
pool/main/r/rdma-core/libibverbs1_56.0-4ubuntu1_riscv64.deb|69f67e1ae6589d6dba62ac7c5b9bb0b7c53b2f65bcce079d4ed05f2497b909e7
pool/main/r/rdma-core/librdmacm1t64_56.0-4ubuntu1_riscv64.deb|c538d9fcbf55b223be401892e386e50f2dbfeaca87a8da23c351de8d81e42794
pool/main/r/readline/libreadline8t64_8.2-6_riscv64.deb|efccc125b2b034ce2d62a95051b10038f6adb087fa64f83e7091f374b83a5537
pool/main/s/setuptools/python3-setuptools_75.8.0-1_all.deb|d17243ee8a5ae9a7db44d2b51bd19b651de73c6a3719c7827ca7643d8a86fd00
pool/main/s/systemd/libudev1_257.4-1ubuntu3_riscv64.deb|193e49597ed2ea760f8b84c441b12194fcf171f10884750f70ec4eaf1385f4e0
pool/main/u/util-linux/libuuid1_2.40.2-14ubuntu1_riscv64.deb|7df83d1fb8f0b6c68f303f54f69a500e9b1c78cdde8df92aef6a7507bce50866
pool/main/v/vulkan-loader/libvulkan1_1.4.304.0-1_riscv64.deb|e331cb42ff542d4ef6babf3d00edf0f7569bb344a4bb0e0f236c80a2c2a2144a
pool/main/x/xz-utils/liblzma5_5.6.4-1ubuntu1_riscv64.deb|e6d772a548d203a71c338d6c35e8c1b6c193bbaea54a050bad21ab58e3c13801
pool/universe/c/cpp-httplib/libcpp-httplib0.18_0.18.7-1_riscv64.deb|d6d80dd0ae1aed4776b4780d23f17cd0d578f870484733641c61a73b6ae60c12
pool/universe/c/cpuinfo/libcpuinfo0_0.0~git20250203.aaac07e-1_riscv64.deb|dedc7f13df7c049561c0bbfd209a38a32e08594157169a192c7946559f04c8d9
pool/universe/f/fmtlib/libfmt10_10.1.1+ds1-4_riscv64.deb|f17b81d9362cb68f5592388d4aa6e035c45326dc2631644d729a08909dac1fda
pool/universe/g/gloo/libgloo0_0.0~git20231202.5354032-3build1_riscv64.deb|45ac773f6ce9cb43bdd1f511b20cafdabf822ebb1bcf6002a716cbdc34af8a8e
pool/universe/h/hiredis/libhiredis1.1.0_1.2.0-6ubuntu3_riscv64.deb|85f94f86bcbfdf15cff953014133b0dbff251c2f167a749675490a329322c593
pool/universe/h/hwloc/libhwloc15_2.12.0-1_riscv64.deb|fd8bca39cd38a579ed55a0fa992242abad66daf9b6c799dd9d33a3837c85d49b
pool/universe/libf/libfabric/libfabric1_1.17.0-3.1_riscv64.deb|1acabce7368450d447127f1d479a745f5b946a46cca7fa7a77fb4986f8780892
pool/universe/m/mpmath/python3-mpmath_1.3.0-1_all.deb|8f4e8b6b3fd4de0eba84daaf4826f5847f8ff2e74ffa9beafce76f8400f92b42
pool/universe/m/munge/libmunge2_0.5.16-1_riscv64.deb|c504d6b3e5bcce9a11b826c85d2e547902e14bd50d06437c8b7336ba1626b6b3
pool/universe/o/onnx/libonnx1t64_1.17.0-3build1_riscv64.deb|d58a0aa981bb764cbac860ec9a6975eac6fee5499f65a13e4f59206598bbbb6d
pool/universe/o/openmpi/libopenmpi40_5.0.7-1_riscv64.deb|ab2f1491e155a26dbe1f4a0a5a8a38131d443d4330cf2e985cb190af269bbcd9
pool/universe/p/pmix/libpmix2t64_5.0.6-5_riscv64.deb|0fc527765ade0ffb48ef944d62f5949d404bbc91e9311ebed60c5ac560b4eb55
pool/universe/p/python-expecttest/python3-expecttest_0.3.0-1_all.deb|eca4ad544d911607db6c02337bf01fb55d0b89687efe62cee42b64bf1aef3160
pool/universe/p/pytorch/libtorch2.6_2.6.0+dfsg-5build1_riscv64.deb|9987979418e69c743a216be82ce526aa6c16b4e68a54a15f415faba2cd947518
pool/universe/p/pytorch/python3-torch_2.6.0+dfsg-5build1_riscv64.deb|5536da47b63d361791bfe4f0cbd21413b5c74be772d556c60c1b85c6415830f4
pool/universe/s/sleef/libsleef3_3.7-0ubuntu2_riscv64.deb|d8e4abe57bbc7a0b0f1f4586d5b3f7cbccb3fbb5d79c71c137ca9cefe00552aa
pool/universe/s/sympy/python3-sympy_1.13.3-5_all.deb|b06fc9ca561c95c0354fbbf4902f982e68fa0185bad8f89b2fb8b99f329420a7
pool/universe/t/tensorpipe/libtensorpipe0_0.0~git20220513.bb1473a-5build2_riscv64.deb|fb96b8024329a386dc98116162b6cce134899e0838a19ec679ead861d84c7fdf
pool/universe/u/ucx/libucx0_1.18.1+ds-2_riscv64.deb|b51b42e08c14809f317da55a1f5407d4e2bc294ff155f072d26bce7f74914849
pool/universe/p/pytorch/libtorch-dev_2.6.0+dfsg-5build1_riscv64.deb|f83eaea85f7771e51dea6f3bd3edd5809935ae7a09125a6663524ce013c25f14
pool/universe/p/pytorch/pytorch_2.6.0+dfsg.orig.tar.xz|099a9601bc40d67656e75735c44abedb0fbe92d08817852ab7472eebb7e6ddff
'
mkdir -p "$DEB_CACHE" "$ROOT" "$WORK/src" "$WORK/logs" "$WORK/python" "$RESULTS"
while IFS='|' read -r rel sha; do
  [ -n "$rel" ] || continue
  f=$DEB_CACHE/$(basename "$rel")
  if ! echo "$sha  $f" | sha256sum --status -c - 2>/dev/null; then
    nd_log "download $rel"
    curl -fsS --retry 3 -o "$f.part" "$MIRROR/$rel"
    echo "$sha  $f.part" | sha256sum --status -c - || { echo "SHA256 MISMATCH for $rel" >&2; exit 1; }
    mv "$f.part" "$f"
  fi
  case $rel in
    *.deb) [ -f "$WORK/$(basename "$rel").unpacked" ] || dpkg-deb -x "$f" "$ROOT"; : > "$WORK/$(basename "$rel").unpacked";;
    *)     [ -f "$WORK/src/test/test_ops_jit.py" ] || tar -C "$WORK/src" --strip-components=1 -xJf "$f" \
             pytorch-v2.6.0/test/{test_spectral_ops,test_ops,test_ops_gradients,test_ops_fwd_gradients,test_ops_jit}.py pytorch-v2.6.0/test/torch_np/numpy_tests/fft;;
  esac
done <<<"$FILES"

# QEMU and the emulated Python as programs, for pytorch/build.sh (which asks Python for directories and calls the cross compiler) and for the cost model
cat > "$WORK/qemu" <<EOF
#!/bin/bash
exec env -i PATH=/usr/bin:/bin HOME=/nonexistent LANG=C.UTF-8 $ND_NOASLR "$QEMU_RV" -L "$SYSROOT" -E PYTHONHOME="$SYSROOT/usr" -E PYTHONPATH="$(pypath_for distro)" \\
  -E LD_LIBRARY_PATH="$ND_LD_PATH" -E PYTHONPYCACHEPREFIX="$WORK/pycache" -E PYTHONNOUSERSITE=1 -E PYTHONHASHSEED=0 -E OMP_NUM_THREADS=1 -E OPENBLAS_NUM_THREADS=1 "\$@"
EOF
printf '#!/bin/bash\nexec "%s" -cpu "%s" "%s" "$@"\n' "$WORK/qemu" "$(cpu_of novec)" "$PYTHON_RV" > "$WORK/python3"
chmod +x "$WORK/qemu" "$WORK/python3"
nd_log "build"
OPT="-O2 -march=rv64gc -Wl,--allow-shlib-undefined"
PYTHON=$WORK/python3 CXXFLAGS=$OPT "$ND_ROOT/pytorch/build.sh" "$WORK/python/engine.so" &
PYTHON=$WORK/python3 CXXFLAGS="$OPT -DFFT_PLUGIN_GRAIN=1" "$ND_ROOT/pytorch/build.sh" "$WORK/python/threads.so" &
wait -n; wait -n
echo "import os, torch; torch.ops.load_library(os.path.join(os.path.dirname(__file__), 'engine.so'))" > "$WORK/python/load_engine.py"
echo "import os, torch; torch.ops.load_library(os.path.join(os.path.dirname(__file__), 'threads.so')); torch.set_num_threads(4)" > "$WORK/python/load_threads.py"

# one <kernels:cpu> <name for the log> <arguments of pytest>
one() {
  local kernels=${1%%:*} cpu=${1##*:} name=${1/:/_}$2 load=(); shift 2
  [ "$kernels" = distro ] || load=(-p "load_$kernels")
  mkdir -p "$WORK/run/$name"; cd "$WORK/run/$name"
  run_py distro "$cpu" "${CPU_ONLY[@]}" -- -m pytest "${load[@]}" -p no:cacheprovider -q -rsfE "$@" > "$WORK/logs/$name.log" 2>&1 || true
  nd_log "$name: $(tail -1 "$WORK/logs/$name.log")"
}
running=0 CPU_ONLY=()
start() { "$@" & running=$((running + 1)); if [ "$running" -ge "$JOBS" ]; then wait -n; running=$((running - 1)); fi; }
if [ "$WHAT" = tests ]; then
  SITUATIONS=${*:-distro:novec engine:novec engine:vlen128 engine:vlen256 engine:vlen512 engine:vlen1024 threads:vlen256}
  for s in $SITUATIONS; do start one "$s" "" "$WORK/src/test/test_spectral_ops.py" "$WORK/src/test/torch_np/numpy_tests/fft"; done
  wait
  {
    echo "kernels,cpu,passed,failed,errors,skipped,xfailed,failed_tests"
    for s in $SITUATIONS; do row=$(nd_row "$WORK/logs/${s/:/_}.log"); echo "${s/:/,},$row"; done
  } > "$WORK/tests.csv"
  mv "$WORK/tests.csv" "$RESULTS/torch_distro_tests.csv"; cat "$RESULTS/torch_distro_tests.csv"
elif [ "$WHAT" = ops ]; then
  SITUATIONS=${*:-distro:novec threads:vlen256}
  FILES="test_ops test_ops_gradients test_ops_fwd_gradients test_ops_jit" CPU_ONLY=(-E PYTORCH_TESTING_DEVICE_ONLY_FOR=cpu)
  cp "$ND_ROOT/scripts/torch_fft_ops.py" "$WORK/python/"
  for s in $SITUATIONS; do for f in $FILES; do start one "$s" "_$f" -p torch_fft_ops -k "fft or stft" "$WORK/src/test/$f.py"; done; done
  wait
  {
    echo "kernels,cpu,file,passed,failed,errors,skipped,xfailed,failed_tests"
    for s in $SITUATIONS; do for f in $FILES; do row=$(nd_row "$WORK/logs/${s/:/_}_$f.log"); echo "${s/:/,},$f.py,$row"; done; done
  } > "$WORK/ops.csv"
  mv "$WORK/ops.csv" "$RESULTS/torch_distro_ops.csv"; cat "$RESULTS/torch_distro_ops.csv"
  run_py distro vlen256 -- "$ND_ROOT/pytorch/check.py" "$WORK/python/engine.so"
else
  [ $# -gt 0 ] || set -- x60 c920v2 x100 p870
  JOBS=$JOBS Q_RV=$WORK/qemu PYTHON_RV=$PYTHON_RV python3 "$ND_ROOT/scripts/torch_cycles.py" "$WORK/python/engine.so" "$RESULTS/torch_distro_cycles.csv" "$@"
fi
