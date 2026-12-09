# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

# FI101 at 50 MHz, VM0 scratch on SRAM0 and QSPI reads on FVP EXT0.
include("${CMAKE_CURRENT_LIST_DIR}/ta_config_u85_fvp_fi101_qrcode_50mhz.cmake")

# Fit the VM0-to-VM1 DMA sweep (64/128/256 B, read limits 1/4/8/12).
# The first read beat remains 5 cycles. BWCAP counts 16-byte beats.
set(SRAM_MAXR 12)
set(SRAM_BWCAP 14)
set(SRAM_PULSE_ON 26)
set(SRAM_PULSE_OFF 50)
