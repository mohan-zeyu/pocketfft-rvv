# Tools of rounds 1 and 2

* `rvvclass.c`: QEMU plugin that counts instructions by class. `plugins/build.sh` builds it, together with the cost model that replaced it.
* `env.sh`, `qrun.sh`, `xcount.sh`: run a program at a given vector length under a plugin, and compare instruction counts of several architectures. The scripts of those rounds use them.
