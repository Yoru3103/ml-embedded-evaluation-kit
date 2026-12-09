# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0

# QRCode 640 KiB Shared_Sram, U85-1024 at 50 MHz. The experiment runner
# routes only the model to EXT0 and copies the AXI_SRAM limits to AXI_EXT.
include("${CMAKE_CURRENT_LIST_DIR}/ta_config_u85_fvp_fi101_qspi_50mhz.cmake")

# 64 B DMA, common SRAM destination. Only the read latency was measured.
set(SRAM_RLATENCY 4)
set(SRAM_WLATENCY 4)
set(SRAM_BWCAP 256)
set(SRAM_PULSE_ON 1552)
set(SRAM_PULSE_OFF 1)

# Flash reads on the FI101 SRAM1 master, simulated on FVP EXT0. At 50 MHz
# the physical 64/128/256 B streams reach 7.60/8.48/8.99 MB/s at cap 12.
# BWCAP admits whole transactions, so the effective number of beats per
# period depends on the burst size. The open interval also limits a single
# outstanding read. Use the same settings for every stream and inference.
set(EXT_MAXR 12)
set(EXT_MAXW 16)
set(EXT_RLATENCY 170)
set(EXT_BWCAP 65)
set(EXT_PULSE_ON 2760)
set(EXT_PULSE_OFF 4215)
