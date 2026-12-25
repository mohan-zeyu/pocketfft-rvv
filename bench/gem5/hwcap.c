/* gem5's system call emulation passes no AT_HWCAP to a program, so that it would find no V.  Linked
 * with -Wl,--wrap=getauxval. */
#include <sys/auxv.h>
unsigned long __wrap_getauxval(unsigned long type);
unsigned long __wrap_getauxval(unsigned long type)
  {
  return type == AT_HWCAP ? (1UL << ('V' - 'A')) | 0x112d /* IMAFDC */ : 0;
  }
