// The Suffering: Ties That Bind — host-side compatibility fixes.
//
// Offline/Xbox Live bypass: the title enumerates Xbox Live services through the XONLINE
// library singleton (0x4BD2BC) that the HLE XOnlineStartup stub leaves null, so the call
// returns XONLINE_E_NOT_INITIALIZED (0x80150005) and the game asserts. Return an empty list.
#include <cstdint>

#include "core/log.h"
#include "cpu/x86_ops.h"
#include "kernel/kernel.h"

X86_FUNC(sub_002FD676) {
    uint32_t out_count = kernel::R32(ctx.esp + 8);
    LOGR("ttb_fix: Xbox Live service list -> empty");
    if (out_count >= 0x10000u) X86_MEM32(out_count) = 0u;
    ctx.eax = 0u;
    ctx.esp += 12u;  // ret 8
}
