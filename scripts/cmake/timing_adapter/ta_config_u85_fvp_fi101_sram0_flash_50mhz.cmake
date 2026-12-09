# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

# FI101 at 50 MHz, both DMA endpoints on SRAM0 (VM0). The QSPI model
# still uses EXT0. Use the cross-port profile for SRAM1-to-SRAM0 DMA.
include("${CMAKE_CURRENT_LIST_DIR}/ta_config_u85_fvp_fi101_sram_flash_50mhz.cmake")

# Fit one pulse window to the 64/128/256 B copy sweeps at caps 1/4/8/12.
# WLATENCY is a fit parameter; the sweep only isolates the read latency.
set(SRAM_WLATENCY 1)
set(SRAM_BWCAP 256)
set(SRAM_PULSE_ON 298)
set(SRAM_PULSE_OFF 460)
