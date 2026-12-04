.syntax unified
.cpu cortex-m4
.fpu softvfp
.thumb

.global g_pfnVectors
.global Reset_Handler

/* Vector Table */
.section .isr_vector,"a",%progbits
.type g_pfnVectors, %object
g_pfnVectors:
  .word _estack
  .word Reset_Handler
  .size g_pfnVectors, .-g_pfnVectors

/* Reset Handler */
.section .text.Reset_Handler
.type Reset_Handler, %function
Reset_Handler:
  /* Copy data section from Flash to RAM */
  movs r1, #0
  b LoopCopyDataInit

CopyDataInit:
  ldr r3, =_sidata
  ldr r3, [r3, r1]
  ldr r2, =_sdata
  str r3, [r2, r1]
  adds r1, r1, #4

LoopCopyDataInit:
  ldr r0, =_sdata
  ldr r3, =_edata
  adds r2, r0, r1
  cmp r2, r3
  bcc CopyDataInit

  /* Zero fill BSS section */
  ldr r2, =_sbss
  b LoopFillZerobss

FillZerobss:
  movs r3, #0
  str r3, [r2], #4

LoopFillZerobss:
  ldr r3, =_ebss
  cmp r2, r3
  bcc FillZerobss

  /* Call main function */
  bl main
  bx lr
.size Reset_Handler, .-Reset_Handler
