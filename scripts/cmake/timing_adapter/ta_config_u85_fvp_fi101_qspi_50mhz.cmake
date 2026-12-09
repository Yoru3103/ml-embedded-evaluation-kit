# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

# Corstone-320 FVP, U85-1024, Shared_Sram. Route QSPI reads to EXT and
# activation traffic to SRAM. FI101 uses different physical wiring.
include("${CMAKE_CURRENT_LIST_DIR}/ta_config_u85_sys_dram_mid.cmake")

# MBENCH reference at 50 MHz: 171 cycles to the first beat and 7.60 MB/s
# for 64-byte reads from QSPI into SRAM. FVP adds one cycle to RLATENCY.
# Two EXT ports, each capped at 16 beats of 16 bytes every 3368 cycles:
# 2 * 16 * 16 * 50e6 / 3368 = 7.601e6 bytes/s across both ports.
set(EXT_MAXR       "2")
set(EXT_RLATENCY   "170")
set(EXT_PULSE_ON   "3367")
set(EXT_PULSE_OFF  "1")
set(EXT_BWCAP      "16")
