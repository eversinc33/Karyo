// A tiny accumulator VM with one private operand slot. The four opcodes are
// PUSH_ARG1, ADD, PUSH_ARG1, XOR. Zero ends the program. No calls or I/O.
.text
.globl tiny_vm
.type tiny_vm, %function
tiny_vm:
    sub sp, sp, #16
    mov w2, #0x0201
    movk w2, #0x0301, lsl #16
.Ldispatch:
    and w3, w2, #255
    lsr w2, w2, #8
    cbz w3, .Lend
    cmp w3, #1
    b.eq .Lpush
    ldr x4, [sp, #8]
    cmp w3, #2
    b.eq .Ladd
    eor x0, x0, x4
    b .Ldispatch
.Lpush:
    str x1, [sp, #8]
    b .Ldispatch
.Ladd:
    add x0, x0, x4
    b .Ldispatch
.Lend:
    add sp, sp, #16
    ret
.size tiny_vm, .-tiny_vm
